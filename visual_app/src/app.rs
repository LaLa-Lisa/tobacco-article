//! Корневое представление: состояние, очередь задач и переключение страниц.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use gpui::{
    ClipboardItem, Context, Div, IntoElement, ParentElement, PathPromptOptions, Render,
    SharedString, Stateful, Styled, Window, div, prelude::*, px,
};
use serde_json::Value;

use crate::bridge::{self, AppEvent, BridgeEvent};
use crate::dataset::{
    self, Browser, DatasetData, DatasetImage, GALLERY_COLUMNS, LoadState, PreviewImage, PreviewKey,
    PreviewOptions, PreviewSlot, PREVIEW_MAX_SIDE,
};
use crate::figures::{self, ChartsData, FpsSort, FpsSortColumn};
use crate::logging::{self, Level, log_debug, log_error, log_info, log_warn};
use crate::pages::{
    charts_page, dataset_page, fps_page, model_detail_page, models_page, pipeline_page,
    training_page,
};
use crate::pipeline::{self, DetectorBox, DetectorOutput, PipelineParams, PipelineSamples, StageSet};
use crate::state::{
    Action, DeviceCatalog, DeviceState, Discovery, DiscoveryState, JobState, ModelInfo, Page,
    Phase, PredictionSummary, Settings, batch_targets,
};
use crate::theme;
use crate::widgets::{self, ButtonKind};

/// Запущенный процесс моста; удерживается, чтобы задачу можно было прервать.
pub struct Running {
    pub key: String,
    /// Поколение процесса: ответы остановленного процесса не должны менять
    /// состояние новой задачи с тем же ключом.
    pub token: u64,
    pub child: Arc<Mutex<std::process::Child>>,
}

/// Открытая страница модели: выбранный запуск и кадр предпросмотра.
pub struct ModelDetail {
    pub model_id: String,
    /// Имя выбранного запуска обучения; `None` — самый новый.
    pub run: Option<String>,
    /// Кадр текущей выборки; `None` — произвольный файл из настроек.
    pub selected: Option<PathBuf>,
    /// Показанный кадр с обучающей разметкой и слоем предсказаний.
    pub frame: Option<DetailFrame>,
    /// Поколение загрузки базового кадра.
    pub frame_epoch: u64,
    /// Последний результат инференса для выбранного кадра.
    pub prediction: Option<PredictionSummary>,
    pub prediction_error: Option<String>,
    /// Для какого кадра уже запускался автоматический инференс.
    pub predict_attempted: Option<PathBuf>,
    pub auto_predict: bool,
}

pub struct DetailFrame {
    pub path: PathBuf,
    /// Слои разметки, с которыми собран базовый кадр.
    pub options: PreviewOptions,
    pub base: PreviewSlot,
}

/// Состояние страницы «Графики»: прочитанные артефакты и открытые LaTeX-блоки.
pub enum ChartsLoad {
    Empty,
    Loading,
    Ready(ChartsData),
}

impl Default for ChartsLoad {
    fn default() -> Self {
        Self::Empty
    }
}

/// Выгрузка одного графика в PNG или PGF.
pub enum FigureExport {
    Pending,
    Done(PathBuf),
    Failed(String),
}

/// Карточка страницы «Графики»: у каждой свой выбор замеров и прогонов.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChartCard {
    Fps,
    Accuracy,
}

/// Выбранные вручную замеры FPS и прогоны обучения по моделям.
#[derive(Default)]
pub struct ChartSelection {
    /// Имя модели → индекс в истории замеров (0 — самый новый).
    pub measurements: HashMap<String, usize>,
    /// Имя модели → каталог прогона обучения.
    pub runs: HashMap<String, String>,
}

pub struct ChartsState {
    pub load: ChartsLoad,
    /// Ключи карточек, где вместо графика показан LaTeX-код.
    pub open_latex: BTreeSet<String>,
    /// Что и когда скопировали: подпись «скопировано» гаснет сама.
    pub copied: Option<(String, Instant)>,
    pub figures: HashMap<String, FigureExport>,
    pub generation: u64,
    /// Сортировка таблицы FPS; переживает кнопку «Обновить».
    pub fps_sort: FpsSort,
    pub fps_selection: ChartSelection,
    pub accuracy_selection: ChartSelection,
    /// Открыта таблица выбора замеров/прогонов под карточкой.
    pub fps_picker_open: bool,
    pub accuracy_picker_open: bool,
}

impl Default for ChartsState {
    fn default() -> Self {
        Self {
            load: ChartsLoad::default(),
            open_latex: BTreeSet::new(),
            copied: None,
            figures: HashMap::new(),
            generation: 0,
            fps_sort: FpsSort::default(),
            fps_selection: ChartSelection::default(),
            accuracy_selection: ChartSelection::default(),
            fps_picker_open: false,
            accuracy_picker_open: false,
        }
    }
}

impl ChartsState {
    pub fn selection(&self, card: ChartCard) -> &ChartSelection {
        match card {
            ChartCard::Fps => &self.fps_selection,
            ChartCard::Accuracy => &self.accuracy_selection,
        }
    }

    pub fn selection_mut(&mut self, card: ChartCard) -> &mut ChartSelection {
        match card {
            ChartCard::Fps => &mut self.fps_selection,
            ChartCard::Accuracy => &mut self.accuracy_selection,
        }
    }

    pub fn picker_open(&self, card: ChartCard) -> bool {
        match card {
            ChartCard::Fps => self.fps_picker_open,
            ChartCard::Accuracy => self.accuracy_picker_open,
        }
    }

    pub fn toggle_picker(&mut self, card: ChartCard) -> bool {
        let open = match card {
            ChartCard::Fps => &mut self.fps_picker_open,
            ChartCard::Accuracy => &mut self.accuracy_picker_open,
        };
        *open = !*open;
        *open
    }
}

/// Состояние страницы «Пайплайн»: выборка, параметры этапов и готовые панели.
pub enum PipelineLoad {
    Empty,
    Loading,
    Ready(PipelineSamples),
    Failed(String),
}

impl Default for PipelineLoad {
    fn default() -> Self {
        Self::Empty
    }
}

pub struct PipelineState {
    pub load: PipelineLoad,
    pub index: usize,
    pub params: PipelineParams,
    pub stages: Option<StageSet>,
    pub stage_loading: bool,
    pub stage_error: Option<String>,
    /// Во время перетаскивания ползунка запросы схлопываются в один последний.
    pub stage_pending: bool,
    /// Поколение отрисовки: ответы старых запросов отбрасываются.
    pub generation: u64,
    /// Выбранная модель детектора табака.
    pub detector_model: Option<String>,
    pub detector_menu_open: bool,
    /// Детекции выбранной модели для текущего кадра.
    pub detections: Option<DetectorOutput>,
    pub detection_loading: bool,
    pub detection_error: Option<String>,
    pub detection_stage: String,
    pub detection_detail: String,
    pub detection_fraction: f32,
    /// Поколение инференса: старые процессы и их ответы не применяются.
    pub detection_generation: u64,
    /// Процесс инференса, который можно остановить при смене кадра.
    pub detection_child: Option<Arc<Mutex<std::process::Child>>>,
    /// Готовые детекции по (модель, кадр): повторное открытие кадра мгновенно.
    pub detection_cache: HashMap<(String, String), DetectorOutput>,
    /// Показывать чёрно-белую HSV-маску вместо наложения на кадр.
    pub hsv_mask_only: bool,
    /// Сравнивать предсказанные рамки с рамками датасета.
    pub compare_detection: bool,
    /// Сравнивать итоговую маску сорняков с эталонной семантической маской.
    pub compare_weeds: bool,
    /// Развёрнутая панель этапа; `None` — обычный ряд из пяти карточек.
    pub focus: Option<usize>,
}

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            load: PipelineLoad::Empty,
            index: 0,
            params: PipelineParams::default(),
            stages: None,
            stage_loading: false,
            stage_error: None,
            stage_pending: false,
            generation: 0,
            detector_model: None,
            detector_menu_open: false,
            detections: None,
            detection_loading: false,
            detection_error: None,
            detection_stage: String::new(),
            detection_detail: String::new(),
            detection_fraction: 0.0,
            detection_generation: 0,
            detection_child: None,
            detection_cache: HashMap::new(),
            hsv_mask_only: false,
            compare_detection: false,
            compare_weeds: false,
            focus: None,
        }
    }
}

/// Какой канал HSV меняет ползунок.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HsvChannel {
    HMin,
    HMax,
    SMin,
    VMin,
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
    /// Страница «Графики»: таблицы, LaTeX и выгрузки PNG.
    pub charts: ChartsState,
    /// Открыт список пресетов размера изображения на вкладке «Обучение».
    pub image_size_menu_open: bool,
    /// Страница «Пайплайн»: выборка, параметры и панели этапов.
    pub pipeline: PipelineState,
    dataset_generation: u64,
    preview_epoch: u64,
    /// Поколение процессов моста: каждому запуску достаётся свой номер.
    next_token: u64,
    events: mpsc::Receiver<AppEvent>,
    sender: mpsc::Sender<AppEvent>,
}

impl VisualApp {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let (sender, events) = mpsc::channel();
        let settings_path = bridge::settings_path();
        let settings = Settings::load(&settings_path);
        let python = bridge::python_from(&settings);
        let pipeline_params = settings.pipeline;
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
            charts: ChartsState::default(),
            image_size_menu_open: false,
            pipeline: PipelineState {
                params: pipeline_params,
                ..PipelineState::default()
            },
            dataset_generation: 0,
            preview_epoch: 0,
            next_token: 1,
            events,
            sender,
        };
        bridge::spawn_discovery(&app.python, app.sender.clone());
        bridge::spawn_devices(&app.python, app.sender.clone());
        log_info!(
            "app",
            "настройки: {} · интерпретатор: {} · моделей выбрано: {}",
            app.settings_path.display(),
            app.python.display(),
            app.settings.selected_models.len()
        );
        app.start_poller(cx);
        app
    }

    fn start_poller(&self, cx: &mut Context<Self>) {
        cx.spawn(async move |this, cx| {
            loop {
                // На «Пайплайне» перетаскивание ползунка пересчитывает кадр за
                // десятки миллисекунд, поэтому опрос там чаще. Остальные
                // страницы не платят за это лишними пробуждениями.
                let interval = match this.update(cx, |this, _| this.poll_interval()) {
                    Ok(interval) => interval,
                    Err(_) => break,
                };
                gpui::Timer::after(interval).await;
                let alive = this.update(cx, |this, cx| this.poll(cx)).is_ok();
                if !alive {
                    break;
                }
            }
        })
        .detach();
    }

    fn poll_interval(&self) -> Duration {
        if self.page == Page::Pipeline {
            Duration::from_millis(33)
        } else {
            Duration::from_millis(120)
        }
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
        self.sync_detail_state(cx);
        if (self.page == Page::Dataset || self.detail.is_some()) && self.browser.scroll_changed() {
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
                    Err(message) => {
                        log_error!("discovery", "мост недоступен: {message}");
                        self.discovery = DiscoveryState::Failed(message);
                    }
                }
                true
            }
            AppEvent::DiscoveryRefreshed(result) => {
                self.refresh_in_flight = false;
                match result {
                    Ok(discovery) => self.apply_discovery(discovery, false, cx),
                    Err(message) => log_warn!("discovery", "реестр не перечитан: {message}"),
                }
                if std::mem::take(&mut self.refresh_pending) {
                    self.refresh_models(cx);
                }
                true
            }
            AppEvent::Devices(result) => self.apply_devices(result, cx),
            AppEvent::Job {
                key,
                token,
                event,
            } => self.handle_job_event(&key, token, event, cx),
            AppEvent::Dataset { token, result } => self.handle_dataset(token, result, cx),
            AppEvent::GalleryPreview {
                epoch,
                key,
                result,
            } => self.handle_gallery_preview(epoch, key, result, cx),
            AppEvent::DetailFrame {
                epoch,
                path,
                options,
                result,
            } => self.handle_detail_frame(epoch, path, options, result, cx),
            AppEvent::Charts { generation, data } => {
                if generation == self.charts.generation {
                    self.charts.load = ChartsLoad::Ready(data);
                }
                true
            }
            AppEvent::PipelineSamples { generation, result } => {
                if generation != self.pipeline.generation {
                    return false;
                }
                match result {
                    Ok(samples) => {
                        self.pipeline.load = PipelineLoad::Ready(samples);
                        self.pipeline.index = 0;
                        self.pipeline.stage_loading = true;
                        self.pipeline.stage_error = None;
                        self.reset_pipeline_detections();
                        if !self.ensure_pipeline_detector(cx) {
                            self.request_pipeline_stages(cx);
                        }
                    }
                    Err(message) => {
                        log_warn!("pipeline", "выборка не прочитана: {message}");
                        self.pipeline.load = PipelineLoad::Failed(message);
                        self.pipeline.stage_loading = false;
                    }
                }
                true
            }
            AppEvent::PipelineStages { generation, result } => {
                if generation != self.pipeline.generation {
                    // Ответ устаревшего запроса: текстуры всё равно нужно освободить.
                    if let Ok(stages) = result {
                        for texture in stages.textures() {
                            cx.drop_image(texture, None);
                        }
                    }
                    return false;
                }
                self.pipeline.stage_loading = false;
                match result {
                    Ok(stages) => {
                        self.clear_pipeline_stages(cx);
                        self.pipeline.stage_error = None;
                        self.pipeline.stages = Some(stages);
                        if std::mem::take(&mut self.pipeline.stage_pending) {
                            // Пока считался предыдущий вариант, ползунок ушёл
                            // дальше: сразу считаем последние значения.
                            self.request_pipeline_stages(cx);
                        }
                    }
                    Err(message) => {
                        log_warn!("pipeline", "этапы не посчитаны: {message}");
                        self.pipeline.stage_pending = false;
                        self.clear_pipeline_stages(cx);
                        self.pipeline.stage_error = Some(message);
                    }
                }
                true
            }
            AppEvent::PipelineDetection { generation, event } => {
                self.handle_pipeline_detection(generation, event, cx)
            }
            AppEvent::Figure { key, result } => {
                match result {
                    Ok(path) => {
                        self.charts
                            .figures
                            .insert(key, FigureExport::Done(path));
                    }
                    Err(message) => {
                        log_warn!("charts", "график не сохранён: {message}");
                        self.charts
                            .figures
                            .insert(key, FigureExport::Failed(message));
                    }
                }
                true
            }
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
        log_info!(
            "discovery",
            "реестр: {} моделей, python {} · torch {}",
            discovery.models.len(),
            discovery.python_version,
            discovery.version("torch")
        );
        self.models = discovery.models.clone();
        let known: BTreeSet<String> = discovery
            .models
            .iter()
            .map(|model| model.id.clone())
            .collect();
        if self.settings.prune_model_devices(&known) {
            self.save_settings();
        }
        self.prune_selection();
        self.prune_detail_run();
        self.discovery = DiscoveryState::Ready(discovery);
        if initialize && self.page == Page::Dataset {
            self.ensure_viewer_loaded(cx);
            self.sync_gallery_previews(cx);
        }
        if self.page == Page::Pipeline {
            // Реестр мог загрузиться уже после открытия вкладки: без него
            // список детекторов был пуст.
            self.ensure_pipeline_detector(cx);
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

    /// Применяет список устройств. Там, где выбор не сделан (или сохранённое
    /// устройство больше недоступно), подставляется самое производительное:
    /// CUDA быстрее Apple MPS, MPS быстрее CPU.
    fn apply_devices(
        &mut self,
        result: Result<DeviceCatalog, String>,
        cx: &mut Context<Self>,
    ) -> bool {
        match result {
            Ok(catalog) => {
                if self.settings.resolve_devices(&catalog) {
                    self.save_settings();
                }
                log_info!(
                    "devices",
                    "доступно {} устройств",
                    catalog.devices.len()
                );
                self.devices = DeviceState::Ready(catalog);
            }
            Err(message) => {
                log_warn!("devices", "список устройств не получен: {message}");
                self.devices = DeviceState::Failed(message);
            }
        }
        if self.page == Page::Pipeline && self.pipeline.detections.is_none() {
            // После появления устройств можно запустить отложенный детектор.
            self.ensure_pipeline_detector(cx);
        }
        cx.notify();
        true
    }

    fn handle_job_event(
        &mut self,
        key: &str,
        token: u64,
        event: BridgeEvent,
        cx: &mut Context<Self>,
    ) -> bool {
        // События остановленного процесса приходят и после запуска новой задачи
        // с тем же ключом: их нельзя применять к чужому состоянию. Код возврата
        // всё равно освобождает место в очереди, даже если задача уже заменена.
        let exited = matches!(event, BridgeEvent::Exited(_));
        if exited
            && self
                .running
                .as_ref()
                .map(|running| running.token == token)
                .unwrap_or(false)
        {
            self.running = None;
        }
        match self.jobs.get(key) {
            Some(job) if job.token == token => {}
            _ => {
                if exited {
                    self.start_next();
                }
                return false;
            }
        }
        let mut finished_key = None;
        let mut weights_changed = false;
        let mut prediction_result = None;
        let mut prediction_error = None;
        let action = self.jobs.get(key).map(|job| job.action);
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
                    let stage_changed = job.stage != stage;
                    if job.phase == Phase::Queued {
                        job.phase = Phase::Running;
                        job.started = Some(Instant::now());
                    }
                    job.fraction = fraction;
                    job.stage = stage;
                    job.detail = detail;
                    job.indeterminate = indeterminate;
                    job.eta = eta_s;
                    // В журнал — только смена стадии: полоса прогресса приходит
                    // несколько раз в секунду и иначе забила бы файл.
                    if stage_changed {
                        if let Some(journal) = job.journal.as_ref() {
                            journal.line(Level::Info, &format!("{} · {}", job.stage, job.detail));
                        }
                    }
                    if logging::enabled(Level::Debug) {
                        log_debug!(
                            "jobs",
                            "{key}: {} {:.0}% {}",
                            job.stage,
                            job.fraction * 100.0,
                            job.detail
                        );
                    }
                }
                BridgeEvent::Result(result) => {
                    job.phase = Phase::Done;
                    job.fraction = 1.0;
                    job.indeterminate = false;
                    job.eta = None;
                    job.stage = "Готово".into();
                    if let Some(journal) = job.journal.as_ref() {
                        journal.line(
                            Level::Info,
                            &format!("результат: {}", brief(&result, 800)),
                        );
                        journal.finish("успех");
                    }
                    log_info!("jobs", "{key}: результат {}", brief(&result, 400));
                    if job.action == Action::Predict {
                        prediction_result = Some(result.clone());
                    }
                    job.result = Some(result);
                    job.finished = Some(Instant::now());
                }
                BridgeEvent::Error {
                    message,
                    traceback,
                    tail,
                } => {
                    job.phase = Phase::Failed;
                    job.indeterminate = false;
                    job.eta = None;
                    if job.action == Action::Predict {
                        prediction_error = Some(message.clone());
                    }
                    if let Some(journal) = job.journal.as_ref() {
                        journal.line(Level::Error, &message);
                        if !traceback.trim().is_empty() {
                            journal.block("трейсбек", traceback.trim_end());
                        }
                        if !tail.is_empty() {
                            journal.block("хвост вывода моста", &tail.join("\n"));
                        }
                        journal.finish("ошибка");
                    }
                    log_error!("jobs", "{key}: {message}");
                    job.error = Some(message);
                    job.finished = Some(Instant::now());
                }
                BridgeEvent::Stderr(line) => {
                    if let Some(journal) = job.journal.as_ref() {
                        journal.line(Level::Info, &format!("stderr: {line}"));
                    }
                    job.log.push(line);
                    if job.log.len() > 12 {
                        job.log.remove(0);
                    }
                }
                BridgeEvent::Exited(code) => {
                    let was_active = job.phase.is_active();
                    // Инференс не меняет веса, поэтому реестр перечитывается
                    // только после обучения, замера или скачивания весов —
                    // иначе каждый клик по кадру запускал бы discovery заново.
                    let downloaded = job
                        .result
                        .as_ref()
                        .and_then(|result| result.get("weights_kind"))
                        .and_then(Value::as_str)
                        == Some("downloaded");
                    weights_changed =
                        matches!(action, Some(Action::Train | Action::Fps)) || downloaded;
                    job.eta = None;
                    if self
                        .running
                        .as_ref()
                        .map(|running| running.key.as_str() == key && running.token == token)
                        .unwrap_or(false)
                    {
                        self.running = None;
                    }
                    if let Some(journal) = job.journal.as_ref() {
                        let text = match code {
                            Some(code) => format!("процесс завершился, код {code}"),
                            None => "процесс завершился без кода возврата".to_string(),
                        };
                        journal.line(Level::Info, &text);
                    }
                    if was_active {
                        job.finished = Some(Instant::now());
                        job.indeterminate = false;
                        if code == Some(0) {
                            job.phase = Phase::Done;
                            log_info!("jobs", "{key}: процесс завершился");
                        } else {
                            job.phase = Phase::Failed;
                            if job.error.is_none() {
                                job.error = Some(match code {
                                    Some(code) => format!("Процесс завершился с кодом {code}"),
                                    None => "Процесс завершился без кода возврата".into(),
                                });
                            }
                            match code {
                                Some(code) => log_warn!("jobs", "{key}: код возврата {code}"),
                                None => log_warn!("jobs", "{key}: код возврата неизвестен"),
                            }
                        }
                        if let Some(journal) = job.journal.as_ref() {
                            journal.finish(if code == Some(0) { "успех" } else { "ошибка" });
                        }
                    }
                    finished_key = Some(key.to_string());
                }
            }
        }
        if let Some(result) = prediction_result {
            self.apply_prediction(result, cx);
        }
        if let Some(message) = prediction_error {
            self.apply_prediction_error(message, cx);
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
                let split = self.browser.split();
                log_info!(
                    "dataset",
                    "датасет прочитан: {} изображений в «{}»",
                    split.map(|split| split.images.len()).unwrap_or(0),
                    split.map(|split| split.name.clone()).unwrap_or_else(|| "—".into())
                );
                self.browser.set_data(data);
                if self.detail.is_some() {
                    // После смены датасета выбранный кадр мог исчезнуть.
                    let selected = self.detail.as_ref().and_then(|detail| detail.selected.clone());
                    let present = selected
                        .as_ref()
                        .map(|path| {
                            self.browser
                                .split()
                                .map(|split| split.images.iter().any(|item| item.image == *path))
                                .unwrap_or(false)
                        })
                        .unwrap_or(false);
                    if selected.is_some() && !present {
                        if let Some(detail) = self.detail.as_mut() {
                            detail.selected = None;
                            detail.predict_attempted = None;
                        }
                        self.reset_detail_frame(cx);
                    }
                    self.ensure_detail_selection(cx);
                }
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
            if let Ok(preview) = result {
                cx.drop_image(preview.image, None);
            }
            return false;
        }
        match result {
            Ok(preview) => self.browser.finish_preview(key, preview),
            Err(message) => {
                // Ошибка превью видна на месте карточки; в лог — только в
                // режиме отладки, иначе прокрутка датасета забьёт файл.
                log_debug!("dataset", "превью не прочитано: {message}");
                self.browser.fail_preview(key, message)
            }
        }
        cx.notify();
        true
    }

    fn drop_gallery_previews(&mut self, cx: &mut Context<Self>) {
        for image in self.browser.clear_previews() {
            cx.drop_image(image, None);
        }
    }

    // --- страница просмотра модели ---

    fn drop_frame(frame: DetailFrame, cx: &mut Context<Self>) {
        if let PreviewSlot::Ready { image, .. } = frame.base {
            cx.drop_image(image, None);
        }
    }

    fn drop_preview(result: Result<PreviewImage, String>, cx: &mut Context<Self>) {
        if let Ok(preview) = result {
            cx.drop_image(preview.image, None);
        }
    }

    /// Сбрасывает выбранный кадр и всё, что к нему относится.
    fn reset_detail_frame(&mut self, cx: &mut Context<Self>) {
        let Some(detail) = self.detail.as_mut() else {
            return;
        };
        detail.frame_epoch = detail.frame_epoch.wrapping_add(1);
        detail.prediction = None;
        detail.prediction_error = None;
        if let Some(frame) = detail.frame.take() {
            Self::drop_frame(frame, cx);
        }
    }

    /// Выбирает кадр из текущей выборки: предпросмотр и автоинференс.
    pub fn select_detail_image(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self
            .detail
            .as_ref()
            .map(|detail| detail.selected.as_deref() == Some(path.as_path()))
            .unwrap_or(true)
        {
            return;
        }
        let Some(detail) = self.detail.as_mut() else {
            return;
        };
        detail.selected = Some(path.clone());
        detail.predict_attempted = None;
        self.reset_detail_frame(cx);
        self.settings.inference_image = Some(path.to_string_lossy().into_owned());
        self.save_settings();
        self.sync_detail_state(cx);
        cx.notify();
    }

    /// Выбирает первый кадр текущей выборки, если ничего не выбрано.
    pub fn ensure_detail_selection(&mut self, cx: &mut Context<Self>) {
        let Some(detail) = self.detail.as_ref() else {
            return;
        };
        if detail.selected.is_some() {
            return;
        }
        let Some(first) = self
            .browser
            .split()
            .and_then(|split| split.images.first().cloned())
        else {
            return;
        };
        self.select_detail_image(first.image, cx);
    }

    /// Текущий кадр: элемент выборки или произвольный файл.
    fn detail_target(&self) -> Option<(PathBuf, Option<DatasetImage>)> {
        let detail = self.detail.as_ref()?;
        match detail.selected.as_ref() {
            Some(path) => {
                let item = self
                    .browser
                    .split()
                    .and_then(|split| split.images.iter().find(|item| item.image == *path))
                    .cloned()?;
                Some((path.clone(), Some(item)))
            }
            None => {
                let path = PathBuf::from(self.settings.inference_image_path()?);
                path.is_file().then_some((path, None))
            }
        }
    }

    /// Синхронизирует выбранный кадр с выборкой датасета и переключателями разметки.
    fn sync_detail_state(&mut self, cx: &mut Context<Self>) {
        let Some(detail) = self.detail.as_ref() else {
            return;
        };
        // Пока датасет читается, не подставляем прошлый файл из настроек:
        // иначе на открытии страницы запускался бы лишний инференс.
        if detail.selected.is_none()
            && matches!(self.browser.state, LoadState::Loading)
            && self.settings.viewer_dataset_path().is_some()
        {
            return;
        }
        let options = self.browser.options();
        let Some((path, item)) = self.detail_target() else {
            if detail.frame.is_some() || detail.prediction.is_some() {
                self.reset_detail_frame(cx);
            }
            self.maybe_auto_predict(cx);
            return;
        };

        let current = self.detail.as_ref().and_then(|detail| detail.frame.as_ref());
        let path_changed = current
            .map(|frame| frame.path != path)
            .unwrap_or(true);
        let needs_frame = current
            .map(|frame| frame.path != path || frame.options != options)
            .unwrap_or(true);

        if needs_frame {
            if path_changed {
                self.reset_detail_frame(cx);
            }
            let Some(detail) = self.detail.as_mut() else {
                return;
            };
            detail.frame_epoch = detail.frame_epoch.wrapping_add(1);
            if let Some(old) = detail.frame.take() {
                Self::drop_frame(old, cx);
            }
            let epoch = detail.frame_epoch;
            detail.frame = Some(DetailFrame {
                path: path.clone(),
                options,
                base: PreviewSlot::Loading,
            });
            let sender = self.sender.clone();
            let event_path = path.to_string_lossy().into_owned();
            std::thread::spawn(move || {
                let result = match item.as_ref() {
                    Some(item) => dataset::render_preview(item, options),
                    None => dataset::load_image_preview(&path, PREVIEW_MAX_SIDE),
                };
                let _ = sender.send(AppEvent::DetailFrame {
                    epoch,
                    path: event_path,
                    options,
                    result,
                });
            });
        }

        self.maybe_auto_predict(cx);
    }

    fn handle_detail_frame(
        &mut self,
        epoch: u64,
        path: String,
        options: PreviewOptions,
        result: Result<PreviewImage, String>,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(detail) = self.detail.as_mut() else {
            Self::drop_preview(result, cx);
            return false;
        };
        if epoch != detail.frame_epoch {
            Self::drop_preview(result, cx);
            return false;
        }
        let Some(frame) = detail.frame.as_mut() else {
            Self::drop_preview(result, cx);
            return false;
        };
        if Path::new(&path) != frame.path || frame.options != options {
            Self::drop_preview(result, cx);
            return false;
        }
        if let PreviewSlot::Ready { image, .. } =
            std::mem::replace(&mut frame.base, PreviewSlot::Loading)
        {
            cx.drop_image(image, None);
        }
        frame.base = match result {
            Ok(preview) => PreviewSlot::Ready {
                image: preview.image,
                source_width: preview.source_width,
                source_height: preview.source_height,
            },
            Err(message) => {
                log_debug!("detail", "кадр не прочитан: {message}");
                PreviewSlot::Failed(message)
            }
        };
        cx.notify();
        true
    }

    fn apply_prediction(&mut self, value: Value, cx: &mut Context<Self>) {
        let Ok(summary) = serde_json::from_value::<PredictionSummary>(value) else {
            return;
        };
        let Some(detail) = self.detail.as_mut() else {
            return;
        };
        let Some(frame) = detail.frame.as_ref() else {
            return;
        };
        if Path::new(&summary.image) != frame.path {
            return;
        }
        detail.prediction = Some(summary);
        detail.prediction_error = None;
        cx.notify();
    }

    fn apply_prediction_error(&mut self, message: String, cx: &mut Context<Self>) {
        let Some(detail) = self.detail.as_mut() else {
            return;
        };
        let current = detail
            .frame
            .as_ref()
            .map(|frame| detail.predict_attempted.as_deref() == Some(frame.path.as_path()))
            .unwrap_or(false);
        if !current || detail.prediction.is_some() {
            return;
        }
        detail.prediction_error = Some(message);
        cx.notify();
    }

    fn maybe_auto_predict(&mut self, cx: &mut Context<Self>) {
        let Some(detail) = self.detail.as_ref() else {
            return;
        };
        if !detail.auto_predict || detail.prediction.is_some() || detail.prediction_error.is_some()
        {
            return;
        }
        let Some(frame) = detail.frame.as_ref() else {
            return;
        };
        if detail.predict_attempted.as_deref() == Some(frame.path.as_path()) {
            return;
        }
        let Some(model) = self.models.iter().find(|model| model.id == detail.model_id) else {
            return;
        };
        if !model.predictable || model.task == "prompt_segment" {
            return;
        }
        // Пока занята очередь, автоинференс не встаёт в неё: страница модели
        // подхватит кадр, когда текущая задача завершится.
        if self.is_system_busy() && !self.is_busy(Action::Predict, &detail.model_id) {
            return;
        }
        if self.is_busy(Action::Predict, &detail.model_id)
            && detail.predict_attempted.as_deref() == Some(frame.path.as_path())
        {
            // Инференс уже идёт (или ждёт очереди) именно для этого кадра.
            return;
        }
        self.request_detail_prediction(cx);
    }

    /// Запускает инференс для выбранного кадра (кнопка и авторежим).
    pub fn request_detail_prediction(&mut self, cx: &mut Context<Self>) {
        let Some(detail) = self.detail.as_ref() else {
            return;
        };
        let model_id = detail.model_id.clone();
        let Some(path) = detail
            .frame
            .as_ref()
            .map(|frame| frame.path.clone())
            .or_else(|| self.settings.inference_image_path().map(PathBuf::from))
        else {
            return;
        };
        if !path.is_file() {
            return;
        }
        if self.is_busy(Action::Predict, &model_id) {
            self.stop(Action::Predict, &model_id, cx);
        }
        if let Some(detail) = self.detail.as_mut() {
            detail.predict_attempted = Some(path.clone());
            detail.prediction_error = None;
        }
        self.settings.inference_image = Some(path.to_string_lossy().into_owned());
        self.save_settings();
        self.enqueue(Action::Predict, &model_id, cx);
    }

    pub fn toggle_detail_auto_predict(&mut self, cx: &mut Context<Self>) {
        let Some(detail) = self.detail.as_mut() else {
            return;
        };
        detail.auto_predict = !detail.auto_predict;
        detail.predict_attempted = None;
        cx.notify();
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
        if self.page != Page::Dataset && self.detail.is_none() {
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
        if self.detail.is_some() {
            if let Some(detail) = self.detail.as_mut() {
                detail.selected = None;
                detail.predict_attempted = None;
            }
            self.reset_detail_frame(cx);
            self.ensure_detail_selection(cx);
        }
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

    // --- страница «Графики» ---

    /// Читает артефакты при первом открытии вкладки; повторно — по кнопке.
    pub fn ensure_charts_loaded(&mut self, cx: &mut Context<Self>) {
        if matches!(self.charts.load, ChartsLoad::Empty) {
            self.reload_charts(cx);
        }
    }

    pub fn reload_charts(&mut self, cx: &mut Context<Self>) {
        self.charts.generation = self.charts.generation.wrapping_add(1);
        let generation = self.charts.generation;
        self.charts.load = ChartsLoad::Loading;
        let sender = self.sender.clone();
        let root = bridge::repo_root();
        std::thread::spawn(move || {
            let data = ChartsData::load(&root);
            let _ = sender.send(AppEvent::Charts { generation, data });
        });
        cx.notify();
    }

    /// Показывает LaTeX вместо таблицы или графика и обратно.
    pub fn toggle_latex(&mut self, key: &str, cx: &mut Context<Self>) {
        if !self.charts.open_latex.remove(key) {
            self.charts.open_latex.insert(key.to_string());
        }
        cx.notify();
    }

    pub fn is_latex_open(&self, key: &str) -> bool {
        self.charts.open_latex.contains(key)
    }

    /// Клик по заголовку таблицы FPS: тот же столбец меняет направление,
    /// новый — начинает с направления по умолчанию для своего типа.
    pub fn toggle_fps_sort(&mut self, column: FpsSortColumn, cx: &mut Context<Self>) {
        self.charts.fps_sort = self.charts.fps_sort.toggle(column);
        cx.notify();
    }

    /// Открывает или закрывает таблицу выбора замеров/прогонов под карточкой.
    pub fn toggle_chart_picker(&mut self, card: ChartCard, cx: &mut Context<Self>) {
        self.charts.toggle_picker(card);
        cx.notify();
    }

    /// Выбирает конкретный замер FPS для модели на одной из карточек.
    pub fn select_chart_measurement(
        &mut self,
        card: ChartCard,
        model: String,
        index: usize,
        cx: &mut Context<Self>,
    ) {
        self.charts
            .selection_mut(card)
            .measurements
            .insert(model, index);
        cx.notify();
    }

    /// Выбирает конкретный прогон обучения для модели на графике.
    pub fn select_chart_run(
        &mut self,
        card: ChartCard,
        model: String,
        run: String,
        cx: &mut Context<Self>,
    ) {
        self.charts.selection_mut(card).runs.insert(model, run);
        cx.notify();
    }

    /// Возвращает карточку к последним замерам и прогонам.
    pub fn reset_chart_selection(&mut self, card: ChartCard, cx: &mut Context<Self>) {
        let selection = self.charts.selection_mut(card);
        selection.measurements.clear();
        selection.runs.clear();
        cx.notify();
    }

    pub fn copy_latex(&mut self, key: &str, text: String, cx: &mut Context<Self>) {
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.charts.copied = Some((key.to_string(), Instant::now()));
        cx.notify();
        let weak = cx.weak_entity();
        let key = key.to_string();
        cx.spawn(async move |_, cx| {
            gpui::Timer::after(Duration::from_millis(1600)).await;
            let _ = weak.update(cx, |this, cx| {
                let still = this
                    .charts
                    .copied
                    .as_ref()
                    .map(|(value, _)| value == &key)
                    .unwrap_or(false);
                if still {
                    this.charts.copied = None;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    /// Открывает диалог сохранения и запускает рендер PNG в фоне.
    pub fn save_chart(&mut self, figure: figures::Figure, cx: &mut Context<Self>) {
        let directory = figures::publication_dir(&bridge::repo_root());
        let _ = std::fs::create_dir_all(&directory);
        let receiver = cx.prompt_for_new_path(&directory, Some(figure.file));
        let python = self.python.clone();
        let sender = self.sender.clone();
        let key = figure.key.to_string();
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(mut path))) = receiver.await else {
                return;
            };
            // Диалог может вернуть каталог или имя без расширения: мост пишет
            // только PNG, поэтому путь доводится до файла `*.png`.
            if path.is_dir() {
                path = path.join(figure.file);
            }
            let has_png = path
                .extension()
                .map(|extension| extension.eq_ignore_ascii_case("png"))
                .unwrap_or(false);
            if !has_png {
                path.set_extension("png");
            }
            let spec = figure.spec(&path.to_string_lossy());
            let _ = this.update(cx, |this, cx| {
                this.charts
                    .figures
                    .insert(key.clone(), FigureExport::Pending);
                cx.notify();
            });
            let python = python.clone();
            let sender = sender.clone();
            let key = key.clone();
            std::thread::spawn(move || {
                let result = bridge::run_figure(&python, &spec);
                let _ = sender.send(AppEvent::Figure { key, result });
            });
        })
        .detach();
    }

    /// Открывает диалог сохранения и записывает pgfplots-блок в `.pgf`.
    ///
    /// Python-мост не нужен: код уже собран из тех же чисел, что LaTeX и PNG.
    pub fn save_chart_pgf(&mut self, figure: figures::Figure, cx: &mut Context<Self>) {
        let directory = figures::publication_dir(&bridge::repo_root());
        let _ = std::fs::create_dir_all(&directory);
        let key = format!("pgf:{}", figure.key);
        let file_name = figure.pgf_file();
        let code = figure.pgf();
        let receiver = cx.prompt_for_new_path(&directory, Some(file_name.as_str()));
        let sender = self.sender.clone();
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(mut path))) = receiver.await else {
                return;
            };
            if path.is_dir() {
                path = path.join(&file_name);
            }
            let has_pgf = path
                .extension()
                .map(|extension| extension.eq_ignore_ascii_case("pgf"))
                .unwrap_or(false);
            if !has_pgf {
                path.set_extension("pgf");
            }
            let target = path.clone();
            let _ = this.update(cx, |this, cx| {
                this.charts
                    .figures
                    .insert(key.clone(), FigureExport::Pending);
                cx.notify();
            });
            let key = key.clone();
            let sender = sender.clone();
            std::thread::spawn(move || {
                let result = std::fs::write(&target, code)
                    .map(|()| target)
                    .map_err(|error| format!("не удалось записать PGF: {error}"));
                let _ = sender.send(AppEvent::Figure { key, result });
            });
        })
        .detach();
    }

    // --- страница «Пайплайн» ---

    /// Модели, которые можно выбрать детектором табака: обученные на текущем
    /// датасете, поддерживающие инференс и возвращающие рамки. Instance-
    /// сегментаторы подходят на равных: их полигоны становятся защитной
    /// областью, а если маска не пришла — используется рамка.
    pub fn pipeline_detector_models(&self) -> Vec<&ModelInfo> {
        self.models
            .iter()
            .filter(|model| model.is_pipeline_detector())
            .collect()
    }

    /// Загружает выборку при первом открытии вкладки и перечитывает её, если
    /// путь просмотра датасета успели сменить на вкладке «Датасет».
    pub fn ensure_pipeline_loaded(&mut self, cx: &mut Context<Self>) {
        let current = self
            .settings
            .viewer_dataset_path()
            .or_else(|| self.settings.dataset_path())
            .map(str::to_string);
        let same = match (&self.pipeline.load, current.as_deref()) {
            (PipelineLoad::Ready(samples), Some(path)) => samples.path == path,
            _ => false,
        };
        if !same {
            self.load_pipeline_samples(cx);
        } else if !self.ensure_pipeline_detector(cx) && self.pipeline.stages.is_none() {
            self.request_pipeline_stages(cx);
        }
    }

    pub fn load_pipeline_samples(&mut self, cx: &mut Context<Self>) {
        self.clear_pipeline_stages(cx);
        self.reset_pipeline_detections();
        self.pipeline.stage_pending = false;
        self.pipeline.stage_error = None;
        self.pipeline.generation = self.pipeline.generation.wrapping_add(1);
        let generation = self.pipeline.generation;
        let path = self
            .settings
            .viewer_dataset_path()
            .or_else(|| self.settings.dataset_path())
            .map(str::to_string);
        let Some(path) = path else {
            self.pipeline.load =
                PipelineLoad::Failed("Датасет не выбран: укажите его на вкладке «Датасет»".into());
            self.pipeline.stage_loading = false;
            cx.notify();
            return;
        };
        self.pipeline.load = PipelineLoad::Loading;
        let sender = self.sender.clone();
        std::thread::spawn(move || {
            let result = pipeline::load_samples(Path::new(&path));
            let _ = sender.send(AppEvent::PipelineSamples { generation, result });
        });
        cx.notify();
    }

    /// Выбирает детектор по настройкам или первый обученный и запускает
    /// инференс, если для текущего кадра детекций ещё нет.
    ///
    /// Возвращает `true`, если запущен или уже идёт процесс инференса.
    fn ensure_pipeline_detector(&mut self, cx: &mut Context<Self>) -> bool {
        if !matches!(self.pipeline.load, PipelineLoad::Ready(_)) {
            return false;
        }
        let available: Vec<String> = self
            .pipeline_detector_models()
            .iter()
            .map(|model| model.id.clone())
            .collect();
        if available.is_empty() {
            if self.pipeline.detector_model.is_some() {
                self.pipeline.detector_model = None;
                self.reset_pipeline_detections();
            }
            cx.notify();
            return false;
        }
        let current = self
            .pipeline
            .detector_model
            .clone()
            .filter(|id| available.contains(id));
        let chosen = current
            .or_else(|| {
                self.settings
                    .pipeline_model
                    .clone()
                    .filter(|id| available.contains(id))
            })
            .or_else(|| available.first().cloned());
        if self.pipeline.detector_model != chosen {
            self.pipeline.detector_model = chosen;
            // Детекции старой модели больше не относятся к выбранной.
            if self.pipeline.detections.is_some() || self.pipeline.detection_loading {
                self.reset_pipeline_detections();
            }
        }
        if self.pipeline.detection_loading {
            return true;
        }
        if self.pipeline.detections.is_none() {
            self.request_pipeline_detection(cx);
            return true;
        }
        false
    }

    /// Останавливает текущий инференс и запрещает применять его ответы.
    fn stop_pipeline_detection(&mut self) {
        if let Some(child) = self.pipeline.detection_child.take()
            && let Ok(mut child) = child.lock()
        {
            let _ = child.kill();
        }
        self.pipeline.detection_generation = self.pipeline.detection_generation.wrapping_add(1);
    }

    /// Сбрасывает детекции и процесс при смене кадра или модели.
    fn reset_pipeline_detections(&mut self) {
        self.stop_pipeline_detection();
        self.pipeline.detections = None;
        self.pipeline.detection_loading = false;
        self.pipeline.detection_error = None;
        self.pipeline.detection_stage.clear();
        self.pipeline.detection_detail.clear();
        self.pipeline.detection_fraction = 0.0;
    }

    /// Запускает детектор для текущего кадра. Готовый ответ кэшируется по
    /// (модель, кадр), поэтому возврат к уже проверенному кадру мгновенный.
    pub fn request_pipeline_detection(&mut self, cx: &mut Context<Self>) {
        let Some(model_id) = self.pipeline.detector_model.clone() else {
            return;
        };
        let image = {
            let PipelineLoad::Ready(samples) = &self.pipeline.load else {
                return;
            };
            if samples.count() == 0 {
                return;
            }
            let index = self.pipeline.index.min(samples.count() - 1);
            self.pipeline.index = index;
            let Some(sample) = samples.sample(index) else {
                return;
            };
            sample.item.image.to_string_lossy().into_owned()
        };
        self.stop_pipeline_detection();
        let generation = self.pipeline.detection_generation;
        self.pipeline.detection_loading = true;
        self.pipeline.detection_error = None;
        self.pipeline.detection_stage = "Детектор".into();
        self.pipeline.detection_detail = "запуск модели…".into();
        self.pipeline.detection_fraction = 0.0;

        let key = (model_id.clone(), image.clone());
        if let Some(cached) = self.pipeline.detection_cache.get(&key).cloned() {
            self.pipeline.detections = Some(cached);
            self.pipeline.detection_loading = false;
            self.pipeline.detection_stage = "Готово".into();
            self.pipeline.detection_detail = "детекции из кэша".into();
            self.request_pipeline_stages(cx);
            return;
        }

        let device = self
            .settings
            .predict_device_for(Some(&model_id))
            .to_string();
        // Устройства перечисляются отдельным запросом и могут ещё не прийти;
        // CPU — безопасный запасной вариант вместо пустого идентификатора.
        let device = if device.is_empty() {
            "cpu".to_string()
        } else {
            device
        };
        let request = bridge::prediction_request(&model_id, &image, &device);
        let python = self.python.clone();
        let sender = self.sender.clone();
        match bridge::spawn_prediction(&python, &request, generation, sender) {
            Ok(child) => self.pipeline.detection_child = Some(child),
            Err(message) => {
                log_warn!("pipeline", "инференс кадра не запущен: {message}");
                self.pipeline.detection_loading = false;
                self.pipeline.detection_error = Some(message);
            }
        }
        // Кадр и HSV-панели не ждут модель: рамки появятся, когда придёт ответ.
        self.request_pipeline_stages(cx);
    }

    /// Принудительно пересчитывает детекции текущего кадра.
    pub fn rerun_pipeline_detection(&mut self, cx: &mut Context<Self>) {
        self.pipeline.detection_cache.clear();
        self.reset_pipeline_detections();
        if !self.ensure_pipeline_detector(cx) {
            self.request_pipeline_stages(cx);
        }
        cx.notify();
    }

    fn handle_pipeline_detection(
        &mut self,
        generation: u64,
        event: BridgeEvent,
        cx: &mut Context<Self>,
    ) -> bool {
        if generation != self.pipeline.detection_generation {
            return false;
        }
        match event {
            BridgeEvent::Ready => {}
            BridgeEvent::Progress {
                fraction,
                stage,
                detail,
                ..
            } => {
                self.pipeline.detection_loading = true;
                self.pipeline.detection_fraction = fraction;
                self.pipeline.detection_stage = stage;
                self.pipeline.detection_detail = detail;
                cx.notify();
            }
            BridgeEvent::Result(value) => self.apply_pipeline_detections(value, cx),
            BridgeEvent::Error {
                message,
                traceback,
                ..
            } => {
                log_error!("pipeline", "инференс кадра: {message}");
                if !traceback.trim().is_empty() {
                    // Трейсбек нужен целиком: без него ошибка MPS не читается.
                    log_error!("pipeline", "трейсбек:\n{}", traceback.trim_end());
                }
                self.pipeline.detection_loading = false;
                self.pipeline.detection_error = Some(message);
                self.pipeline.detection_stage = "Ошибка".into();
                self.pipeline.detection_detail.clear();
                cx.notify();
            }
            BridgeEvent::Stderr(_) => {}
            BridgeEvent::Exited(code) => {
                if self.pipeline.detection_loading {
                    log_warn!("pipeline", "инференс завершился без результата: {code:?}");
                    self.pipeline.detection_loading = false;
                    if self.pipeline.detection_error.is_none() {
                        self.pipeline.detection_error = Some(match code {
                            Some(0) => "Детектор завершился без результата".into(),
                            Some(code) => format!("Детектор завершился с кодом {code}"),
                            None => "Детектор завершился без кода возврата".into(),
                        });
                    }
                    cx.notify();
                }
            }
        }
        true
    }

    fn apply_pipeline_detections(&mut self, value: Value, cx: &mut Context<Self>) {
        let summary: PredictionSummary = match serde_json::from_value(value) {
            Ok(summary) => summary,
            Err(error) => {
                log_warn!("pipeline", "ответ детектора не разобран: {error}");
                self.pipeline.detection_loading = false;
                self.pipeline.detection_error =
                    Some(format!("Не удалось разобрать детекции: {error}"));
                cx.notify();
                return;
            }
        };
        let output = DetectorOutput {
            model_id: summary.model_id.clone(),
            width: summary.image_width,
            height: summary.image_height,
            boxes: summary
                .detections
                .iter()
                .map(|item| DetectorBox {
                    class_id: item.class_id,
                    label: item.label.clone(),
                    score: item.score as f32,
                    xyxy: [
                        item.xyxy[0] as f32,
                        item.xyxy[1] as f32,
                        item.xyxy[2] as f32,
                        item.xyxy[3] as f32,
                    ],
                    mask: item
                        .mask
                        .iter()
                        .map(|[x, y]| [*x as f32, *y as f32])
                        .collect(),
                })
                .collect(),
            device: summary.device.clone(),
            weights_kind: summary.weights_kind.clone(),
            elapsed_s: summary.elapsed_s as f32,
        };
        if !output.model_id.is_empty() && !summary.image.is_empty() {
            self.pipeline
                .detection_cache
                .insert((output.model_id.clone(), summary.image.clone()), output.clone());
        }
        self.pipeline.detections = Some(output);
        self.pipeline.detection_loading = false;
        self.pipeline.detection_error = None;
        self.pipeline.detection_stage = "Готово".into();
        self.pipeline.detection_detail = format!(
            "{} детекций · {:.1} с",
            summary.count, summary.elapsed_s
        );
        self.request_pipeline_stages(cx);
    }

    /// Пересчитывает панели этапов в фоне; старые ответы отбрасываются.
    pub fn request_pipeline_stages(&mut self, cx: &mut Context<Self>) {
        let max_side = if self.pipeline.focus.is_some() {
            pipeline::FOCUS_MAX_SIDE
        } else {
            pipeline::STAGE_MAX_SIDE
        };
        let options = pipeline::StageOptions {
            hsv_mask_only: self.pipeline.hsv_mask_only,
            compare_detection: self.pipeline.compare_detection,
            compare_weeds: self.pipeline.compare_weeds,
        };
        let (sample, params, detections, source) = {
            let PipelineLoad::Ready(samples) = &self.pipeline.load else {
                return;
            };
            if samples.count() == 0 {
                return;
            }
            let index = self.pipeline.index.min(samples.count() - 1);
            self.pipeline.index = index;
            let Some(sample) = samples.sample(index) else {
                return;
            };
            // Кадр уже декодирован и переведён в HSV: ползунки не читают файл заново.
            let source = self
                .pipeline
                .stages
                .as_ref()
                .filter(|set| set.source.path == sample.item.image)
                .map(|set| set.source.clone());
            (
                sample,
                self.pipeline.params.sanitized(),
                self.pipeline.detections.clone(),
                source,
            )
        };
        self.pipeline.generation = self.pipeline.generation.wrapping_add(1);
        let generation = self.pipeline.generation;
        self.pipeline.stage_loading = true;
        self.pipeline.stage_pending = false;
        self.pipeline.stage_error = None;
        let sender = self.sender.clone();
        std::thread::spawn(move || {
            let result = pipeline::render(
                &sample,
                params,
                detections.as_ref(),
                options,
                max_side,
                source.as_ref(),
            );
            let _ = sender.send(AppEvent::PipelineStages { generation, result });
        });
        cx.notify();
    }

    /// Обновляет картинки без ожидания отпускания ползунка. Пока один
    /// пересчёт выполняется, остальные движения только запоминаются: так
    /// перетаскивание не создаёт очередь фоновых потоков.
    fn request_pipeline_restage(&mut self, cx: &mut Context<Self>) {
        cx.notify();
        if self.pipeline.stage_loading {
            self.pipeline.stage_pending = true;
            return;
        }
        self.request_pipeline_stages(cx);
    }

    /// Освобождает текстуры прошлого набора панелей.
    pub fn clear_pipeline_stages(&mut self, cx: &mut Context<Self>) {
        if let Some(stages) = self.pipeline.stages.take() {
            for texture in stages.textures() {
                cx.drop_image(texture, None);
            }
        }
    }

    pub fn step_pipeline_sample(&mut self, delta: i32, cx: &mut Context<Self>) {
        let count = match &self.pipeline.load {
            PipelineLoad::Ready(samples) => samples.count(),
            _ => 0,
        };
        if count == 0 {
            return;
        }
        let next = (self.pipeline.index as i64 + delta as i64).rem_euclid(count as i64) as usize;
        if next == self.pipeline.index {
            return;
        }
        self.pipeline.index = next;
        self.reset_pipeline_detections();
        if !self.ensure_pipeline_detector(cx) {
            self.request_pipeline_stages(cx);
        }
    }

    pub fn toggle_pipeline_model_menu(&mut self, cx: &mut Context<Self>) {
        self.pipeline.detector_menu_open = !self.pipeline.detector_menu_open;
        cx.notify();
    }

    pub fn select_pipeline_model(&mut self, model_id: &str, cx: &mut Context<Self>) {
        if !self
            .pipeline_detector_models()
            .iter()
            .any(|model| model.id == model_id)
        {
            return;
        }
        self.pipeline.detector_menu_open = false;
        if self.pipeline.detector_model.as_deref() == Some(model_id) {
            cx.notify();
            return;
        }
        self.pipeline.detector_model = Some(model_id.to_string());
        self.settings.pipeline_model = Some(model_id.to_string());
        self.save_settings();
        self.reset_pipeline_detections();
        if !self.ensure_pipeline_detector(cx) {
            self.request_pipeline_stages(cx);
        }
        cx.notify();
    }

    /// Разворачивает этап на всю ширину; повторный клик возвращает ряд.
    pub fn toggle_pipeline_focus(&mut self, index: usize, cx: &mut Context<Self>) {
        if index >= 5 {
            return;
        }
        let focus = if self.pipeline.focus == Some(index) {
            None
        } else {
            Some(index)
        };
        self.set_pipeline_focus(focus, cx);
    }

    /// Переключает развёрнутую панель. При смене самого режима (ряд ↔ фокус)
    /// нужен другой размер превью; переход между этапами внутри фокуса
    /// переиспользует уже посчитанные текстуры.
    pub fn set_pipeline_focus(&mut self, focus: Option<usize>, cx: &mut Context<Self>) {
        let focus = focus.map(|index| index.min(4));
        if self.pipeline.focus == focus {
            return;
        }
        let resolution_changed = self.pipeline.focus.is_some() != focus.is_some();
        self.pipeline.focus = focus;
        if resolution_changed {
            self.request_pipeline_stages(cx);
        }
        cx.notify();
    }

    pub fn step_pipeline_focus(&mut self, delta: i32, cx: &mut Context<Self>) {
        let Some(current) = self.pipeline.focus else {
            return;
        };
        let next = (current as i32 + delta).rem_euclid(5) as usize;
        self.set_pipeline_focus(Some(next), cx);
    }

    pub fn set_pipeline_confidence(&mut self, fraction: f32, cx: &mut Context<Self>) {
        // Порог показывается с двумя знаками: более мелкие движения не меняют
        // ни подпись, ни набор рамок, поэтому не запускают новый пересчёт.
        let next = (fraction.clamp(0.01, 0.99) * 100.0).round() / 100.0;
        if (next - self.pipeline.params.conf).abs() < 1e-4 {
            cx.notify();
            return;
        }
        self.pipeline.params.conf = next;
        self.request_pipeline_restage(cx);
    }

    pub fn set_pipeline_padding(&mut self, fraction: f32, cx: &mut Context<Self>) {
        let next = (fraction.clamp(0.0, 1.0) * 64.0).round() as u32;
        if next == self.pipeline.params.padding {
            cx.notify();
            return;
        }
        self.pipeline.params.padding = next;
        self.request_pipeline_restage(cx);
    }

    pub fn set_pipeline_min_area(&mut self, fraction: f32, cx: &mut Context<Self>) {
        let next = (fraction.clamp(0.0, 1.0) * 1000.0).round() as u32;
        if next == self.pipeline.params.min_area {
            cx.notify();
            return;
        }
        self.pipeline.params.min_area = next;
        self.request_pipeline_restage(cx);
    }

    pub fn toggle_pipeline_compare_detection(&mut self, cx: &mut Context<Self>) {
        self.pipeline.compare_detection = !self.pipeline.compare_detection;
        self.request_pipeline_restage(cx);
    }

    pub fn toggle_pipeline_compare_weeds(&mut self, cx: &mut Context<Self>) {
        self.pipeline.compare_weeds = !self.pipeline.compare_weeds;
        self.request_pipeline_restage(cx);
    }

    pub fn set_pipeline_hsv_view(&mut self, mask_only: bool, cx: &mut Context<Self>) {
        if self.pipeline.hsv_mask_only == mask_only {
            return;
        }
        self.pipeline.hsv_mask_only = mask_only;
        self.request_pipeline_restage(cx);
    }

    /// Ползунок HSV пересчитывает картинки сразу, не дожидаясь отпускания.
    pub fn set_pipeline_hsv(
        &mut self,
        channel: HsvChannel,
        fraction: f32,
        cx: &mut Context<Self>,
    ) {
        let fraction = fraction.clamp(0.0, 1.0);
        let changed = {
            let params = &mut self.pipeline.params;
            let before = (params.h_min, params.h_max, params.s_min, params.v_min);
            match channel {
                HsvChannel::HMin => params.h_min = (fraction * 179.0).round() as u8,
                HsvChannel::HMax => params.h_max = (fraction * 179.0).round() as u8,
                HsvChannel::SMin => params.s_min = (fraction * 255.0).round() as u8,
                HsvChannel::VMin => params.v_min = (fraction * 255.0).round() as u8,
            }
            if params.h_min > params.h_max {
                match channel {
                    HsvChannel::HMin => params.h_max = params.h_min,
                    HsvChannel::HMax => params.h_min = params.h_max,
                    _ => {}
                }
            }
            before != (params.h_min, params.h_max, params.s_min, params.v_min)
        };
        if changed {
            self.request_pipeline_restage(cx);
        } else {
            cx.notify();
        }
    }

    /// Сохраняет параметры и запоминает выбор. Картинки уже пересчитаны
    /// сеттерами ползунков; отдельный запуск здесь только дублировал бы работу.
    pub fn commit_pipeline(&mut self, cx: &mut Context<Self>) {
        self.pipeline.params = self.pipeline.params.sanitized();
        self.settings.pipeline = self.pipeline.params;
        self.save_settings();
        cx.notify();
    }

    pub fn toggle_pipeline_contours(&mut self, cx: &mut Context<Self>) {
        self.pipeline.params.filter_contours = !self.pipeline.params.filter_contours;
        self.commit_pipeline(cx);
        self.request_pipeline_restage(cx);
    }

    // --- действия интерфейса ---

    pub fn set_page(&mut self, page: Page, cx: &mut Context<Self>) {
        if self.detail.is_some() {
            self.close_model_detail(cx);
        }
        if self.page != page {
            self.page = page;
            match page {
                Page::Dataset => {
                    self.ensure_viewer_loaded(cx);
                    self.sync_gallery_previews(cx);
                }
                Page::Pipeline => self.ensure_pipeline_loaded(cx),
                Page::Charts => self.ensure_charts_loaded(cx),
                _ => {}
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
            selected: None,
            frame: None,
            frame_epoch: 0,
            prediction: None,
            prediction_error: None,
            predict_attempted: None,
            auto_predict: true,
        });
        self.ensure_viewer_loaded(cx);
        self.browser.reset_visible();
        self.browser.scroll_to_top();
        self.ensure_detail_selection(cx);
        cx.notify();
    }

    pub fn close_model_detail(&mut self, cx: &mut Context<Self>) {
        let was_predicting = self
            .detail
            .as_ref()
            .map(|detail| detail.model_id.clone())
            .filter(|model_id| self.is_busy(Action::Predict, model_id));
        if let Some(model_id) = was_predicting {
            self.stop(Action::Predict, &model_id, cx);
        }
        if let Some(mut detail) = self.detail.take()
            && let Some(frame) = detail.frame.take()
        {
            Self::drop_frame(frame, cx);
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

    /// Порог уверенности инференса из ползунка; фильтрует готовые детекции.
    pub fn set_conf(&mut self, percent: u32, cx: &mut Context<Self>) {
        self.settings.set_conf(percent);
        cx.notify();
    }

    /// Сохраняет порог после отпускания ползунка, а не на каждом шаге.
    pub fn persist_settings(&mut self) {
        self.save_settings();
    }

    pub fn toggle_image_size_menu(&mut self, cx: &mut Context<Self>) {
        self.image_size_menu_open = !self.image_size_menu_open;
        cx.notify();
    }

    pub fn select_image_size(&mut self, size: u32, cx: &mut Context<Self>) {
        self.image_size_menu_open = false;
        self.settings.set_image_size(size);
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

    /// Запоминает устройство инференса для одной модели: у каждой модели свой
    /// выбор, который переживает перезапуск приложения.
    pub fn select_model_device(&mut self, model_id: &str, device: String, cx: &mut Context<Self>) {
        self.settings.set_model_device(model_id, device);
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

    /// Произвольный файл вместо кадра датасета на странице модели.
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
                        if let Some(detail) = this.detail.as_mut() {
                            detail.selected = None;
                            detail.predict_attempted = None;
                        }
                        this.reset_detail_frame(cx);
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

    /// Число задач действия, которые ждут в очереди или выполняются.
    pub fn active_count(&self, action: Action) -> usize {
        self.jobs
            .values()
            .filter(|job| job.action == action && job.phase.is_active())
            .count()
    }

    /// Сколько задач стоит в очереди — по всем действиям.
    pub fn queued_count(&self) -> usize {
        self.queue.len()
    }

    /// Место задачи в очереди; первая — следующая после выполняющейся.
    pub fn queue_position(&self, action: Action, model_id: &str) -> Option<usize> {
        let key = format!("{}:{}", action.key(), model_id);
        self.queue
            .iter()
            .position(|queued| *queued == key)
            .map(|index| index + 1)
    }

    /// Идёт ли сейчас задача. Пока она идёт, остальные строки блокируются:
    /// обучения и замеры FPS должны выполняться по одному.
    pub fn is_system_busy(&self) -> bool {
        self.running_job().is_some()
    }

    /// Процесс текущей задачи, если он ещё выполняется. Остановленная задача
    /// не блокирует строки: процесс уже убит и остаётся только дождаться
    /// события завершения, прежде чем запускать следующую из очереди.
    fn running_job(&self) -> Option<&JobState> {
        let running = self.running.as_ref()?;
        self.jobs.get(&running.key).filter(|job| job.phase.is_active())
    }

    /// Подпись выполняющейся задачи: «обучение · yolov8n».
    pub fn active_label(&self) -> Option<String> {
        let job = self.running_job()?;
        Some(format!("{} · {}", job.action.title(), job.model_id))
    }

    /// Состояние очереди одной строкой для панели и заголовка.
    pub fn queue_summary(&self) -> String {
        let queued = self.queued_count();
        match (self.active_label(), queued) {
            (Some(label), 0) => format!("выполняется {label}"),
            (Some(label), queued) => format!("выполняется {label} · ждут {queued}"),
            (None, 0) => "свободна: задачи выполняются по одной".into(),
            (None, queued) => format!("ждут запуска: {queued}"),
        }
    }

    /// Ставит в очередь все выбранные модели (или только без результата).
    pub fn start_batch(&mut self, action: Action, only_pending: bool, cx: &mut Context<Self>) {
        let targets = batch_targets(&self.models, &self.selected, action, only_pending);
        for model_id in targets {
            self.enqueue(action, &model_id, cx);
        }
        cx.notify();
    }

    /// Останавливает выполняющуюся задачу действия и снимает его задачи из очереди.
    pub fn stop_queue(&mut self, action: Action, cx: &mut Context<Self>) {
        let keys: Vec<String> = self
            .jobs
            .iter()
            .filter(|(_, job)| job.action == action && job.phase.is_active())
            .map(|(key, _)| key.clone())
            .collect();
        for key in keys {
            self.stop_key(&key);
        }
        cx.notify();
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
            log_warn!("jobs", "{key}: не запущено — {message}");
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
        self.stop_key(&key);
        cx.notify();
    }

    fn stop_key(&mut self, key: &str) {
        self.queue.retain(|queued| queued != key);
        if let Some(job) = self.jobs.get_mut(key) {
            if job.phase.is_active() {
                job.phase = Phase::Stopped;
                job.stage = "Остановлено".into();
                job.indeterminate = false;
                job.finished = Some(Instant::now());
                if let Some(journal) = job.journal.as_ref() {
                    journal.line(Level::Warn, "остановлено пользователем");
                    journal.finish("остановлено");
                }
                log_warn!("jobs", "{key}: остановлено пользователем");
            }
        }
        if let Some(running) = &self.running {
            if running.key == key {
                if let Ok(mut child) = running.child.lock() {
                    let _ = child.kill();
                }
            }
        }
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
            let mut request = bridge::build_request(
                action,
                &model_id,
                &self.settings,
                self.settings.dataset_path(),
                self.settings.images_path(),
            );
            let token = self.next_token;
            self.next_token = self.next_token.wrapping_add(1);
            if self.next_token == 0 {
                // Ноль зарезервирован за задачей в очереди.
                self.next_token = 1;
            }
            if let Some(job) = self.jobs.get_mut(&key) {
                job.token = token;
            }
            // Журнал открывается до запуска процесса: если мост не стартует,
            // причина отказа должна остаться на диске.
            let journal = logging::JobLog::start(action.key(), &model_id);
            bridge::attach_log(&mut request, journal.bridge_path());
            journal.block("запрос", &brief(&request, 2000));
            if let Some(job) = self.jobs.get_mut(&key) {
                job.journal = Some(journal.clone());
            }
            log_info!(
                "jobs",
                "{key}: запуск (токен {token}), журнал {}",
                journal.path().display()
            );
            match bridge::spawn_job(
                &self.python,
                &request,
                key.clone(),
                token,
                self.sender.clone(),
            ) {
                Ok(child) => {
                    self.running = Some(Running {
                        key: key.clone(),
                        token,
                        child,
                    });
                    if let Some(job) = self.jobs.get_mut(&key) {
                        job.phase = Phase::Running;
                        job.started = Some(Instant::now());
                        job.stage = "Запуск".into();
                        job.indeterminate = true;
                    }
                }
                Err(message) => {
                    log_error!("jobs", "{key}: {message}");
                    journal.line(Level::Error, &message);
                    journal.finish("не удалось запустить процесс");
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
                    .flex_shrink()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .w(px(28.))
                            .h(px(28.))
                            .flex_shrink_0()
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
                            .min_w_0()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(theme::text())
                                    .child("visual_app"),
                            )
                            .child(
                                widgets::faint("детекторы табака · исследование").truncate(),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .flex_shrink_0()
                    .children(tabs),
            )
            .child(self.header_status(cx))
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

    fn header_status(&self, cx: &mut Context<Self>) -> Div {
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
            .flex_shrink()
            .min_w_0()
            .child(widgets::dot(color))
            .child(widgets::faint(text).truncate());
        if self.refresh_in_flight {
            status = status.child(widgets::faint("обновляю реестр…"));
        }
        if let Some(label) = self.active_label() {
            status = status.child(widgets::chip(
                format!("идёт {label}"),
                theme::accent(),
                theme::accent_soft(),
            ));
        } else if self.queued_count() > 0 {
            status = status.child(widgets::chip(
                format!("в очереди {}", self.queued_count()),
                theme::warn(),
                theme::warn_soft(),
            ));
        }
        status
            .child(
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
            // Каталог логов открывается из шапки: он нужен и тогда, когда
            // задача «просто зависла» и ошибки в интерфейсе нет.
            .child(
                widgets::button("Логи", ButtonKind::Ghost, true)
                    .id("open-logs")
                    .on_click(cx.listener(|_, _, _, _| logging::reveal(&logging::root()))),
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
            Page::Pipeline => pipeline_page(self, cx),
            Page::Charts => charts_page(self, cx),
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

/// Короткое представление JSON: журнал не должен расти от одного ответа.
fn brief(value: &Value, limit: usize) -> String {
    let raw = serde_json::to_string(value).unwrap_or_default();
    if raw.chars().count() <= limit {
        raw
    } else {
        let short: String = raw.chars().take(limit).collect();
        format!("{short}…")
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
