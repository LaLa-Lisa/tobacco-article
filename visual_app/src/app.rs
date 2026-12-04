//! Корневое представление: состояние, очередь задач и переключение страниц.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use gpui::{
    Context, Div, IntoElement, ParentElement, PathPromptOptions, Render, SharedString, Stateful,
    Styled, Window, div, prelude::*, px,
};
use serde_json::Value;

use crate::bridge::{self, AppEvent, BridgeEvent};
use crate::dataset::{
    self, Browser, DatasetData, GALLERY_COLUMNS, LoadState, PreviewImage, PreviewKey, PreviewSlot,
};
use crate::pages::{dataset_page, fps_page, model_detail_page, models_page, training_page};
use crate::state::{
    Action, DeviceCatalog, DeviceState, Discovery, DiscoveryState, JobState, ModelInfo, Page,
    Phase, Settings,
};
use crate::theme;
use crate::widgets::{self, ButtonKind};

/// Запущенный процесс моста; удерживается, чтобы задачу можно было прервать.
pub struct Running {
    pub key: String,
    pub child: Arc<Mutex<std::process::Child>>,
}

/// Открытая страница модели: выбранный запуск и подготовленный кадр инференса.
pub struct ModelDetail {
    pub model_id: String,
    /// Имя выбранного запуска обучения; `None` — самый новый.
    pub run: Option<String>,
    /// Готовый аннотированный кадр последнего инференса этой модели.
    pub preview: Option<DetailPreview>,
    /// Поколение загрузки кадра: старые ответы фонового потока отбрасываются.
    pub preview_epoch: u64,
}

pub struct DetailPreview {
    pub path: String,
    pub slot: PreviewSlot,
}

pub struct VisualApp {
    pub page: Page,
    pub models: Vec<ModelInfo>,
    pub discovery: DiscoveryState,
    /// Доступные устройства обучения и замера; перечисляются отдельной командой.
    pub devices: DeviceState,
    pub selected: BTreeSet<String>,
    pub settings: Settings,
    pub settings_path: std::path::PathBuf,
    pub jobs: HashMap<String, JobState>,
    pub queue: VecDeque<String>,
    pub running: Option<Running>,
    pub python: std::path::PathBuf,
    /// Идёт фоновое перечитывание реестра после завершённой задачи.
    refresh_in_flight: bool,
    /// Пока реестр читался, завершилась ещё одна задача — нужен повторный проход.
    refresh_pending: bool,
    /// Страница «Датасет»: разобранный датасет, кэш карточек и переключатели.
    pub browser: Browser,
    /// Открытая страница просмотра модели; `None` — обычные вкладки.
    pub detail: Option<ModelDetail>,
    dataset_generation: u64,
    preview_epoch: u64,
    events: mpsc::Receiver<AppEvent>,
    sender: mpsc::Sender<AppEvent>,
}

impl VisualApp {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let (sender, events) = mpsc::channel();
        let settings_path = bridge::settings_path();
        let settings = Settings::load(&settings_path);
        let python = bridge::python_from(&settings);
        let app = Self {
            page: Page::Models,
            models: Vec::new(),
            discovery: DiscoveryState::Loading,
            devices: DeviceState::Loading,
            selected: BTreeSet::new(),
            settings,
            settings_path,
            jobs: HashMap::new(),
            queue: VecDeque::new(),
            running: None,
            python,
            refresh_in_flight: false,
            refresh_pending: false,
            browser: Browser::default(),
            detail: None,
            dataset_generation: 0,
            preview_epoch: 0,
            events,
            sender,
        };
        bridge::spawn_discovery(&app.python, app.sender.clone());
        bridge::spawn_devices(&app.python, app.sender.clone());
        app.start_poller(cx);
        app
    }

    fn start_poller(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                gpui::Timer::after(Duration::from_millis(120)).await;
                let alive = this
                    .update(cx, |this, cx| this.poll(cx))
                    .is_ok();
                if !alive {
                    break;
                }
            }
        })
        .detach();
    }

    fn poll(&mut self, cx: &mut Context<Self>) {
        let mut changed = false;
        loop {
            match self.events.try_recv() {
                Ok(event) => changed |= self.handle_event(event, cx),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
        self.sync_gallery_previews(cx);
        self.sync_inference_preview(cx);
        if self.page == Page::Dataset && self.browser.scroll_changed() {
            changed = true;
        }
        if changed {
            cx.notify();
        }
    }

    fn handle_event(&mut self, event: AppEvent, cx: &mut Context<Self>) -> bool {
        match event {
            AppEvent::Discovery(result) => {
                match result {
                    Ok(discovery) => self.apply_discovery(discovery, true, cx),
                    Err(message) => self.discovery = DiscoveryState::Failed(message),
                }
                true
            }
            AppEvent::DiscoveryRefreshed(result) => {
                self.refresh_in_flight = false;
                if let Ok(discovery) = result {
                    self.apply_discovery(discovery, false, cx);
                }
                if std::mem::take(&mut self.refresh_pending) {
                    self.refresh_models(cx);
                }
                true
            }
            AppEvent::Devices(result) => self.apply_devices(result, cx),
            AppEvent::Job { key, event } => self.handle_job_event(&key, event, cx),
            AppEvent::Dataset { token, result } => self.handle_dataset(token, result, cx),
            AppEvent::GalleryPreview {
                epoch,
                key,
                result,
            } => self.handle_gallery_preview(epoch, key, result, cx),
            AppEvent::InferencePreview {
                epoch,
                path,
                result,
            } => self.handle_inference_preview(epoch, path, result, cx),
        }
    }

    /// Применяет описание окружения. Первое чтение подставляет пути по умолчанию,
    /// повторное — только обновляет реестр, не трогая настройки пользователя.
    fn apply_discovery(&mut self, discovery: Discovery, initialize: bool, cx: &mut Context<Self>) {
        self.python = std::path::PathBuf::from(&discovery.python);
        if initialize {
            if self.settings.dataset.is_none() {
                self.settings.dataset = Some(discovery.dataset.clone());
            }
            if self.settings.viewer_dataset.is_none() {
                self.settings.viewer_dataset = Some(discovery.dataset.clone());
            }
            if self.settings.images.is_none() {
                self.settings.images = discovery
                    .images_list
                    .clone()
                    .or_else(|| Some(discovery.images_dir.clone()));
            }
            // Выбор моделей сохранён в settings.json; до первого discovery он
            // остаётся списком идентификаторов.
            self.selected = self
                .settings
                .selected_models
                .iter()
                .cloned()
                .collect::<BTreeSet<String>>();
            self.save_settings();
        }
        self.models = discovery.models.clone();
        self.prune_selection();
        self.prune_detail_run();
        self.discovery = DiscoveryState::Ready(discovery);
        if initialize && self.page == Page::Dataset {
            self.ensure_viewer_loaded(cx);
            self.sync_gallery_previews(cx);
        }
    }

    /// Убирает выбранный запуск, если реестр перечитан и такого прогона больше нет.
    fn prune_detail_run(&mut self) {
        let Some(detail) = self.detail.as_mut() else {
            return;
        };
        let Some(model) = self.models.iter().find(|model| model.id == detail.model_id) else {
            return;
        };
        let keep = detail
            .run
            .as_deref()
            .map(|name| model.run_named(name).is_some())
            .unwrap_or(true);
        if !keep {
            detail.run = None;
        }
    }

    /// Применяет список устройств. Сохранённое устройство, которого больше нет
    /// (например, отключили GPU), заменяется первым доступным — обычно `cpu`.
    fn apply_devices(
        &mut self,
        result: Result<DeviceCatalog, String>,
        cx: &mut Context<Self>,
    ) -> bool {
        match result {
            Ok(catalog) => {
                let mut changed = false;
                if let Some(first) = catalog.devices.first() {
                    for device in [
                        &mut self.settings.train_device,
                        &mut self.settings.fps_device,
                        &mut self.settings.predict_device,
                    ] {
                        if !catalog.has(device) {
                            *device = first.id.clone();
                            changed = true;
                        }
                    }
                }
                if changed {
                    self.save_settings();
                }
                self.devices = DeviceState::Ready(catalog);
            }
            Err(message) => self.devices = DeviceState::Failed(message),
        }
        cx.notify();
        true
    }

    fn handle_job_event(
        &mut self,
        key: &str,
        event: BridgeEvent,
        cx: &mut Context<Self>,
    ) -> bool {
        let mut finished_key = None;
        let mut weights_changed = false;
        if let Some(job) = self.jobs.get_mut(key) {
            match event {
                BridgeEvent::Ready => {}
                BridgeEvent::Progress {
                    fraction,
                    stage,
                    detail,
                    indeterminate,
                    eta_s,
                } => {
                    if job.phase == Phase::Queued {
                        job.phase = Phase::Running;
                        job.started = Some(Instant::now());
                    }
                    job.fraction = fraction;
                    job.stage = stage;
                    job.detail = detail;
                    job.indeterminate = indeterminate;
                    job.eta = eta_s;
                }
                BridgeEvent::Result(result) => {
                    job.phase = Phase::Done;
                    job.fraction = 1.0;
                    job.indeterminate = false;
                    job.eta = None;
                    job.stage = "Готово".into();
                    job.result = Some(result);
                    job.finished = Some(Instant::now());
                }
                BridgeEvent::Error(message) => {
                    job.phase = Phase::Failed;
                    job.indeterminate = false;
                    job.eta = None;
                    job.error = Some(message);
                    job.finished = Some(Instant::now());
                }
                BridgeEvent::Stderr(line) => {
                    job.log.push(line);
                    if job.log.len() > 12 {
                        job.log.remove(0);
                    }
                }
                BridgeEvent::Exited(code) => {
                    // Процесс завершён — состояние весов на диске окончательное,
                    // независимо от того, чем закончилась задача.
                    weights_changed = true;
                    job.eta = None;
                    if self.running.as_ref().map(|running| running.key.as_str()) == Some(key) {
                        self.running = None;
                    }
                    if job.phase.is_active() {
                        job.finished = Some(Instant::now());
                        job.indeterminate = false;
                        if code == Some(0) {
                            job.phase = Phase::Done;
                        } else {
                            job.phase = Phase::Failed;
                            if job.error.is_none() {
                                job.error = Some(match code {
                                    Some(code) => format!("Процесс завершился с кодом {code}"),
                                    None => "Процесс завершился без кода возврата".into(),
                                });
                            }
                        }
                    }
                    finished_key = Some(key.to_string());
                }
            }
        }
        if weights_changed {
            // Отметки «весов нет / веса есть / обучена» берутся из реестра,
            // поэтому после завершения задачи перечитываем его, не дожидаясь
            // перезапуска приложения.
            self.refresh_models(cx);
        }
        if finished_key.is_some() {
            self.start_next();
        }
        true
    }

    fn prune_selection(&mut self) {
        let known: BTreeSet<String> = self
            .models
            .iter()
            .filter(|model| model.trainable)
            .map(|model| model.id.clone())
            .collect();
        let before = self.selected.len();
        self.selected.retain(|id| known.contains(id));
        if self.selected.len() != before {
            self.persist_selection();
        }
    }

    /// Сохраняет выбор моделей в settings.json: он переживает перезапуск.
    fn persist_selection(&mut self) {
        let values: Vec<String> = self.selected.iter().cloned().collect();
        if values != self.settings.selected_models {
            self.settings.selected_models = values;
            self.save_settings();
        }
    }

    fn save_settings(&self) {
        self.settings.save(&self.settings_path);
    }

    // --- страница «Датасет» ---

    fn handle_dataset(
        &mut self,
        token: u64,
        result: Result<DatasetData, String>,
        cx: &mut Context<Self>,
    ) -> bool {
        if token != self.dataset_generation {
            return false;
        }
        self.drop_gallery_previews(cx);
        self.preview_epoch = self.preview_epoch.wrapping_add(1);
        match result {
            Ok(data) => {
                self.browser.set_data(data);
                self.sync_gallery_previews(cx);
            }
            Err(message) => self.browser.fail(message),
        }
        cx.notify();
        true
    }

    fn handle_gallery_preview(
        &mut self,
        epoch: u64,
        key: PreviewKey,
        result: Result<PreviewImage, String>,
        cx: &mut Context<Self>,
    ) -> bool {
        if epoch != self.preview_epoch {
            return false;
        }
        match result {
            Ok(preview) => self.browser.finish_preview(key, preview),
            Err(message) => self.browser.fail_preview(key, message),
        }
        cx.notify();
        true
    }

    fn drop_gallery_previews(&mut self, cx: &mut Context<Self>) {
        for image in self.browser.clear_previews() {
            cx.drop_image(image, None);
        }
    }

    /// Путь к аннотированному кадру последнего инференса открытой модели.
    fn inference_preview_path(&self) -> Option<String> {
        let detail = self.detail.as_ref()?;
        let job = self.job(Action::Predict, &detail.model_id)?;
        let result = job.result.as_ref()?;
        result
            .get("annotated")
            .and_then(Value::as_str)
            .filter(|path| !path.is_empty())
            .map(str::to_string)
    }

    /// Загружает аннотированный кадр, когда инференс вернул новый файл.
    fn sync_inference_preview(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.inference_preview_path() else {
            return;
        };
        let already = self
            .detail
            .as_ref()
            .and_then(|detail| detail.preview.as_ref())
            .map(|preview| preview.path == path)
            .unwrap_or(false);
        if already {
            return;
        }
        let Some(detail) = self.detail.as_mut() else {
            return;
        };
        detail.preview_epoch = detail.preview_epoch.wrapping_add(1);
        let epoch = detail.preview_epoch;
        if let Some(old) = detail.preview.take()
            && let PreviewSlot::Ready { image, .. } = old.slot
        {
            cx.drop_image(image, None);
        }
        detail.preview = Some(DetailPreview {
            path: path.clone(),
            slot: PreviewSlot::Loading,
        });
        let sender = self.sender.clone();
        let source = std::path::PathBuf::from(path.clone());
        std::thread::spawn(move || {
            let result = dataset::load_image_preview(&source, 1600);
            let _ = sender.send(AppEvent::InferencePreview {
                epoch,
                path,
                result,
            });
        });
    }

    fn handle_inference_preview(
        &mut self,
        epoch: u64,
        path: String,
        result: Result<PreviewImage, String>,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(detail) = self.detail.as_mut() else {
            return false;
        };
        if epoch != detail.preview_epoch {
            return false;
        }
        if detail
            .preview
            .as_ref()
            .map(|preview| preview.path != path)
            .unwrap_or(true)
        {
            return false;
        }
        if let Some(old) = detail.preview.take()
            && let PreviewSlot::Ready { image, .. } = old.slot
        {
            cx.drop_image(image, None);
        }
        detail.preview = Some(DetailPreview {
            path,
            slot: match result {
                Ok(preview) => PreviewSlot::Ready {
                    image: preview.image,
                    source_width: preview.source_width,
                    source_height: preview.source_height,
                },
                Err(message) => PreviewSlot::Failed(message),
            },
        });
        cx.notify();
        true
    }

    /// Перечитывает датасет по пути из настроек; работа идёт в фоновом потоке.
    pub fn load_viewer_dataset(&mut self, cx: &mut Context<Self>) {
        self.drop_gallery_previews(cx);
        self.preview_epoch = self.preview_epoch.wrapping_add(1);
        let Some(path) = self.settings.viewer_dataset_path().map(PathBuf::from) else {
            self.browser.clear();
            cx.notify();
            return;
        };
        self.dataset_generation = self.dataset_generation.wrapping_add(1);
        let token = self.dataset_generation;
        self.browser.begin_loading();
        let sender = self.sender.clone();
        std::thread::spawn(move || {
            let result = dataset::load(&path);
            let _ = sender.send(AppEvent::Dataset { token, result });
        });
        cx.notify();
    }

    /// Загружает датасет при первом открытии вкладки, но не перезагружает готовый.
    pub fn ensure_viewer_loaded(&mut self, cx: &mut Context<Self>) {
        if matches!(self.browser.state, LoadState::Empty)
            && self.settings.viewer_dataset_path().is_some()
        {
            self.load_viewer_dataset(cx);
        }
    }

    pub fn pick_viewer_dataset_file(&mut self, cx: &mut Context<Self>) {
        self.pick_viewer_dataset(false, cx);
    }

    pub fn pick_viewer_dataset_directory(&mut self, cx: &mut Context<Self>) {
        self.pick_viewer_dataset(true, cx);
    }

    fn pick_viewer_dataset(&mut self, directories: bool, cx: &mut Context<Self>) {
        let options = PathPromptOptions {
            files: !directories,
            directories,
            multiple: false,
            prompt: Some(SharedString::from(if directories {
                "Выберите каталог датасета"
            } else {
                "Выберите data.yaml или список изображений"
            })),
        };
        let receiver = cx.prompt_for_paths(options);
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(path) = paths.into_iter().next() {
                    let _ = this.update(cx, |this, cx| {
                        this.settings.viewer_dataset = Some(path.to_string_lossy().into_owned());
                        this.save_settings();
                        this.load_viewer_dataset(cx);
                    });
                }
            }
        })
        .detach();
    }

    /// Догружает карточки для видимых строк галереи и вытесняет дальние.
    fn sync_gallery_previews(&mut self, cx: &mut Context<Self>) {
        if self.page != Page::Dataset {
            return;
        }
        let Some(images) = self.browser.split().map(|split| split.images.clone()) else {
            return;
        };
        let count = images.len();
        if count == 0 {
            return;
        }
        let rows = self.browser.visible_rows();
        let start = rows.start.saturating_mul(GALLERY_COLUMNS).min(count);
        let end = rows
            .end
            .saturating_mul(GALLERY_COLUMNS)
            .min(count)
            .max(start);
        let request_start = start.saturating_sub(2);
        let request_end = (end + 2).min(count);
        let options = self.browser.options();

        let mut missing = Vec::new();
        for index in request_start..request_end {
            let key = PreviewKey {
                image: images[index].image.clone(),
                options,
            };
            if !self.browser.has_preview(&key) {
                missing.push((key, images[index].clone()));
            }
        }

        let keep_start = start.saturating_sub(4);
        let keep_end = (end + 4).min(count);
        let keep: HashSet<PathBuf> = images[keep_start..keep_end]
            .iter()
            .map(|item| item.image.clone())
            .collect();
        for image in self.browser.evict_outside(&keep) {
            cx.drop_image(image, None);
        }

        for (key, item) in missing.into_iter().take(4) {
            self.browser.mark_loading(key.clone());
            let epoch = self.preview_epoch;
            let sender = self.sender.clone();
            std::thread::spawn(move || {
                let result = dataset::render_preview(&item, options);
                let _ = sender.send(AppEvent::GalleryPreview { epoch, key, result });
            });
        }
    }

    pub fn select_dataset_split(&mut self, index: usize, cx: &mut Context<Self>) {
        let valid = index != self.browser.split
            && self
                .browser
                .data()
                .map(|data| index < data.splits.len())
                .unwrap_or(false);
        if !valid {
            return;
        }
        self.drop_gallery_previews(cx);
        self.preview_epoch = self.preview_epoch.wrapping_add(1);
        self.browser.select_split(index);
        self.sync_gallery_previews(cx);
        cx.notify();
    }

    pub fn toggle_dataset_boxes(&mut self, cx: &mut Context<Self>) {
        self.browser.show_boxes = !self.browser.show_boxes;
        self.refresh_gallery_previews(cx);
    }

    pub fn toggle_dataset_masks(&mut self, cx: &mut Context<Self>) {
        self.browser.show_masks = !self.browser.show_masks;
        self.refresh_gallery_previews(cx);
    }

    /// Скрывает или показывает один класс маски, не трогая остальные.
    pub fn toggle_mask_class(&mut self, class: u8, cx: &mut Context<Self>) {
        self.browser.toggle_mask_class(class);
        self.refresh_gallery_previews(cx);
    }

    pub fn show_all_mask_classes(&mut self, cx: &mut Context<Self>) {
        self.browser.show_all_mask_classes();
        self.refresh_gallery_previews(cx);
    }

    /// Перерисовывает карточки после смены слоёв: старые ключи недействительны.
    fn refresh_gallery_previews(&mut self, cx: &mut Context<Self>) {
        self.drop_gallery_previews(cx);
        self.preview_epoch = self.preview_epoch.wrapping_add(1);
        self.sync_gallery_previews(cx);
        cx.notify();
    }

    pub fn scroll_gallery_to(&mut self, fraction: f32, cx: &mut Context<Self>) {
        self.browser.scroll_to_fraction(fraction);
        cx.notify();
    }

    // --- действия интерфейса ---

    pub fn set_page(&mut self, page: Page, cx: &mut Context<Self>) {
        if self.detail.is_some() {
            self.close_model_detail(cx);
        }
        if self.page != page {
            self.page = page;
            if page == Page::Dataset {
                self.ensure_viewer_loaded(cx);
                self.sync_gallery_previews(cx);
            }
            cx.notify();
        }
    }

    /// Открывает страницу просмотра модели с самым новым запуском.
    pub fn open_model_detail(&mut self, model_id: &str, cx: &mut Context<Self>) {
        if !self.models.iter().any(|model| model.id == model_id) {
            return;
        }
        if self.detail.is_some() {
            self.close_model_detail(cx);
        }
        self.detail = Some(ModelDetail {
            model_id: model_id.to_string(),
            run: None,
            preview: None,
            preview_epoch: 0,
        });
        self.sync_inference_preview(cx);
        cx.notify();
    }

    pub fn close_model_detail(&mut self, cx: &mut Context<Self>) {
        if let Some(detail) = self.detail.take() {
            if let Some(preview) = detail.preview
                && let PreviewSlot::Ready { image, .. } = preview.slot
            {
                cx.drop_image(image, None);
            }
        }
        cx.notify();
    }

    pub fn select_run(&mut self, name: &str, cx: &mut Context<Self>) {
        if let Some(detail) = self.detail.as_mut() {
            detail.run = Some(name.to_string());
            cx.notify();
        }
    }

    pub fn toggle_select(&mut self, id: &str, cx: &mut Context<Self>) {
        let trainable = self
            .models
            .iter()
            .any(|model| model.id == id && model.trainable);
        if !trainable {
            return;
        }
        if !self.selected.remove(id) {
            self.selected.insert(id.to_string());
        }
        self.persist_selection();
        cx.notify();
    }

    pub fn select_all(&mut self, cx: &mut Context<Self>) {
        self.selected = self
            .models
            .iter()
            .filter(|model| model.trainable)
            .map(|model| model.id.clone())
            .collect();
        self.persist_selection();
        cx.notify();
    }

    pub fn clear_selection(&mut self, cx: &mut Context<Self>) {
        self.selected.clear();
        self.persist_selection();
        cx.notify();
    }

    pub fn bump_epochs(&mut self, delta: i32, cx: &mut Context<Self>) {
        self.settings.bump_epochs(delta);
        self.save_settings();
        cx.notify();
    }

    pub fn bump_batch(&mut self, delta: i32, cx: &mut Context<Self>) {
        self.settings.bump_batch(delta);
        self.save_settings();
        cx.notify();
    }

    pub fn bump_warmup(&mut self, delta: i32, cx: &mut Context<Self>) {
        self.settings.bump_warmup(delta);
        self.save_settings();
        cx.notify();
    }

    /// Порог уверенности инференса; действует на следующий запуск.
    pub fn bump_conf(&mut self, delta: i32, cx: &mut Context<Self>) {
        self.settings.bump_conf(delta);
        self.save_settings();
        cx.notify();
    }

    pub fn cycle_image_size(&mut self, cx: &mut Context<Self>) {
        self.settings.cycle_image_size();
        self.save_settings();
        cx.notify();
    }

    pub fn cycle_duration(&mut self, cx: &mut Context<Self>) {
        self.settings.cycle_duration();
        self.save_settings();
        cx.notify();
    }

    /// Выбирает устройство из перечисленных мостом; действует на следующую задачу.
    pub fn select_device(&mut self, action: Action, device: String, cx: &mut Context<Self>) {
        self.settings.set_device(action, device);
        self.save_settings();
        cx.notify();
    }

    /// Повторно перечисляет устройства, не перезапуская приложение.
    pub fn refresh_devices(&mut self, cx: &mut Context<Self>) {
        self.devices = DeviceState::Loading;
        bridge::spawn_devices(&self.python, self.sender.clone());
        cx.notify();
    }

    pub fn pick_dataset(&mut self, cx: &mut Context<Self>) {
        let options = PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(SharedString::from("Выберите data.yaml датасета")),
        };
        let receiver = cx.prompt_for_paths(options);
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(path) = paths.into_iter().next() {
                    let _ = this.update(cx, |this, cx| {
                        this.settings.dataset = Some(path.to_string_lossy().into_owned());
                        this.save_settings();
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    pub fn pick_images(&mut self, cx: &mut Context<Self>) {
        let options = PathPromptOptions {
            files: true,
            directories: true,
            multiple: false,
            prompt: Some(SharedString::from("Каталог, список или изображение для замера")),
        };
        let receiver = cx.prompt_for_paths(options);
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(path) = paths.into_iter().next() {
                    let _ = this.update(cx, |this, cx| {
                        this.settings.images = Some(path.to_string_lossy().into_owned());
                        this.save_settings();
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    /// Изображение для пробного инференса на странице модели.
    pub fn pick_inference_image(&mut self, cx: &mut Context<Self>) {
        let options = PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(SharedString::from("Выберите изображение для инференса")),
        };
        let receiver = cx.prompt_for_paths(options);
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = receiver.await {
                if let Some(path) = paths.into_iter().next() {
                    let _ = this.update(cx, |this, cx| {
                        this.settings.inference_image = Some(path.to_string_lossy().into_owned());
                        this.save_settings();
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    pub fn retry_discovery(&mut self, cx: &mut Context<Self>) {
        self.python = bridge::python_from(&self.settings);
        self.discovery = DiscoveryState::Loading;
        self.refresh_pending = false;
        bridge::spawn_discovery(&self.python, self.sender.clone());
        self.refresh_devices(cx);
        cx.notify();
    }

    /// Перечитывает реестр в фоне. Нужен после обучения или замера: веса на
    /// диске меняются, а `models` без этого остаётся снимком старта приложения.
    pub fn refresh_models(&mut self, cx: &mut Context<Self>) {
        if self.refresh_in_flight {
            self.refresh_pending = true;
            return;
        }
        self.refresh_in_flight = true;
        bridge::spawn_discovery_refresh(&self.python, self.sender.clone());
        cx.notify();
    }

    pub fn is_refreshing(&self) -> bool {
        self.refresh_in_flight
    }

    pub fn enqueue(&mut self, action: Action, model_id: &str, cx: &mut Context<Self>) {
        let key = format!("{}:{}", action.key(), model_id);
        if let Some(existing) = self.jobs.get(&key) {
            if existing.phase.is_active() {
                return;
            }
        }
        let mut job = JobState::new(action, model_id);
        job.reset();
        let blocked = match action {
            Action::Train => self
                .settings
                .dataset_path()
                .filter(|path| Path::new(path).is_file())
                .is_none()
                .then(|| "Не выбран датасет".to_string()),
            Action::Fps => None,
            Action::Predict => {
                let model = self.models.iter().find(|model| model.id == model_id);
                match model {
                    None => Some("Модель не найдена в реестре".to_string()),
                    Some(model) if !model.predictable => model
                        .predict_blocker
                        .clone()
                        .or_else(|| Some("инференс недоступен".to_string())),
                    Some(model) if model.task == "prompt_segment" => Some(
                        "Модели с подсказками не поддерживают инференс по одному изображению"
                            .to_string(),
                    ),
                    Some(_) => self
                        .settings
                        .inference_image_path()
                        .filter(|path| Path::new(path).is_file())
                        .is_none()
                        .then(|| "Не выбрано изображение для инференса".to_string()),
                }
            }
        };
        if let Some(message) = blocked {
            job.phase = Phase::Failed;
            job.error = Some(message);
            job.finished = Some(Instant::now());
            self.jobs.insert(key, job);
            cx.notify();
            return;
        }
        self.jobs.insert(key.clone(), job);
        self.queue.push_back(key);
        self.start_next();
        cx.notify();
    }

    pub fn stop(&mut self, action: Action, model_id: &str, cx: &mut Context<Self>) {
        let key = format!("{}:{}", action.key(), model_id);
        self.queue.retain(|queued| queued != &key);
        if let Some(job) = self.jobs.get_mut(&key) {
            if job.phase.is_active() {
                job.phase = Phase::Stopped;
                job.stage = "Остановлено".into();
                job.indeterminate = false;
                job.finished = Some(Instant::now());
            }
        }
        if let Some(running) = &self.running {
            if running.key == key {
                if let Ok(mut child) = running.child.lock() {
                    let _ = child.kill();
                }
            }
        }
        cx.notify();
    }

    fn start_next(&mut self) {
        while self.running.is_none() {
            let Some(key) = self.queue.pop_front() else {
                return;
            };
            let Some((action, model_id)) = self
                .jobs
                .get(&key)
                .filter(|job| job.phase.is_active())
                .map(|job| (job.action, job.model_id.clone()))
            else {
                continue;
            };
            let request = bridge::build_request(
                action,
                &model_id,
                &self.settings,
                self.settings.dataset_path(),
                self.settings.images_path(),
            );
            match bridge::spawn_job(&self.python, &request, key.clone(), self.sender.clone()) {
                Ok(child) => {
                    self.running = Some(Running { key: key.clone(), child });
                    if let Some(job) = self.jobs.get_mut(&key) {
                        job.phase = Phase::Running;
                        job.started = Some(Instant::now());
                        job.stage = "Запуск".into();
                        job.indeterminate = true;
                    }
                }
                Err(message) => {
                    if let Some(job) = self.jobs.get_mut(&key) {
                        job.phase = Phase::Failed;
                        job.error = Some(message);
                        job.finished = Some(Instant::now());
                        job.indeterminate = false;
                    }
                }
            }
        }
    }

    // --- выборки для отрисовки ---

    pub fn selected_models(&self) -> Vec<&ModelInfo> {
        self.models
            .iter()
            .filter(|model| self.selected.contains(&model.id))
            .collect()
    }

    pub fn job(&self, action: Action, model_id: &str) -> Option<&JobState> {
        self.jobs
            .get(&format!("{}:{}", action.key(), model_id))
    }

    pub fn is_busy(&self, action: Action, model_id: &str) -> bool {
        self.job(action, model_id)
            .map(|job| job.phase.is_active())
            .unwrap_or(false)
    }

    pub fn discovery_ref(&self) -> Option<&Discovery> {
        match &self.discovery {
            DiscoveryState::Ready(discovery) => Some(discovery),
            _ => None,
        }
    }

    // --- отрисовка каркаса ---

    fn header(&self, cx: &mut Context<Self>) -> Div {
        let tabs: Vec<Stateful<Div>> = Page::ALL.iter().map(|page| self.tab(*page, cx)).collect();
        div()
            .flex()
            .items_center()
            .justify_between()
            .h(px(64.))
            .px_6()
            .border_b_1()
            .border_color(theme::border())
            .bg(theme::panel_soft())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .w(px(28.))
                            .h(px(28.))
                            .rounded(px(8.))
                            .bg(theme::accent_soft())
                            .border_1()
                            .border_color(theme::accent())
                            .text_color(theme::accent())
                            .text_xs()
                            .child("VA"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(theme::text())
                                    .child("visual_app"),
                            )
                            .child(widgets::faint("детекторы табака · исследование")),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .children(tabs),
            )
            .child(self.header_status())
    }

    fn tab(&self, page: Page, cx: &mut Context<Self>) -> Stateful<Div> {
        let active = self.page == page;
        let base = div()
            .id(SharedString::from(format!("tab-{}", page.title())))
            .flex()
            .items_center()
            .h(px(30.))
            .px_3()
            .rounded(px(7.))
            .text_sm()
            .cursor_pointer();
        let base = if active {
            base.bg(theme::accent_soft())
                .text_color(theme::accent())
                .border_1()
                .border_color(theme::accent())
        } else {
            base.text_color(theme::muted())
                .hover(|style| style.bg(theme::panel_hi()).text_color(theme::text()))
        }
        .on_click(cx.listener(move |this, _, _, cx| this.set_page(page, cx)));
        base.child(page.title())
    }

    fn header_status(&self) -> Div {
        let (color, text) = match &self.discovery {
            DiscoveryState::Loading => (theme::warn(), "поиск окружения".to_string()),
            DiscoveryState::Ready(discovery) => (
                theme::ok(),
                format!(
                    "Python {} · torch {}",
                    discovery.python_version,
                    discovery.version("torch")
                ),
            ),
            DiscoveryState::Failed(_) => (theme::bad(), "мост недоступен".to_string()),
        };
        let mut status = div()
            .flex()
            .items_center()
            .gap_2()
            .child(widgets::dot(color))
            .child(widgets::faint(text));
        if self.refresh_in_flight {
            status = status.child(widgets::faint("обновляю реестр…"));
        }
        status.child(
            div()
                .flex()
                .items_center()
                .h(px(24.))
                .px_2()
                .rounded(px(6.))
                .bg(theme::panel())
                .border_1()
                .border_color(theme::border())
                .text_xs()
                .text_color(theme::muted())
                .child(format!("выбрано {}", self.selected.len())),
        )
    }

    fn error_banner(&self, message: &str, cx: &mut Context<Self>) -> Div {
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_4()
            .p_3()
            .mb_3()
            .rounded(px(8.))
            .bg(theme::bad_soft())
            .border_1()
            .border_color(theme::bad())
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .flex_1()
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme::bad())
                            .child("Не удалось запустить мост"),
                    )
                    .child(widgets::faint(message.to_string())),
            )
            .child(
                widgets::button("Повторить", ButtonKind::Ghost, true)
                    .id("retry-discovery")
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| this.retry_discovery(cx))),
            )
    }

    fn content(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let container = div().flex().flex_col().flex_1().min_h_0().px_6().py_5();
        if self.detail.is_some() {
            let mut container = container;
            if let DiscoveryState::Failed(message) = &self.discovery {
                container = container.child(self.error_banner(message, cx));
            }
            return container.child(model_detail_page(self, cx));
        }
        let page = match self.page {
            Page::Models => models_page(self, f32::from(window.viewport_size().width), cx),
            Page::Dataset => dataset_page(self, cx),
            Page::Training => training_page(self, cx),
            Page::Fps => fps_page(self, cx),
        };
        let mut container = container.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .mb_4()
                .child(widgets::heading(self.page.title()))
                .child(widgets::faint(self.page.subtitle())),
        );
        if let DiscoveryState::Failed(message) = &self.discovery {
            container = container.child(self.error_banner(message, cx));
        }
        container.child(page)
    }
}

impl Render for VisualApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(theme::bg())
            .text_color(theme::text())
            .child(self.header(cx))
            .child(self.content(window, cx))
    }
}

/// Значение метрики из результата обучения, если она есть в ответе моста.
pub fn metric(result: &Value, keys: &[&str]) -> Option<f64> {
    let metrics = result.get("metrics")?.as_object()?;
    for key in keys {
        if let Some(value) = metrics.get(*key).and_then(Value::as_f64) {
            return Some(value);
        }
    }
    None
}
