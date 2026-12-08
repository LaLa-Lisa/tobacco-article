//! Состояние приложения: модели из реестра, настройки прогонов и задачи.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::logging::log_warn;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Page {
    Models,
    Dataset,
    Pipeline,
    Charts,
    Training,
    Fps,
}

impl Page {
    pub const ALL: [Page; 6] = [
        Page::Models,
        Page::Dataset,
        Page::Pipeline,
        Page::Charts,
        Page::Training,
        Page::Fps,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Page::Models => "Модели",
            Page::Dataset => "Датасет",
            Page::Pipeline => "Пайплайн",
            Page::Charts => "Графики",
            Page::Training => "Обучение",
            Page::Fps => "Замер FPS",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Page::Models => "Доступные модели из реестра MODELS_REGESTRY",
            Page::Dataset => "Просмотр изображений датасета, боксов и масок",
            Page::Pipeline => "Детекция табака → защитная область → HSV → маска сорняков",
            Page::Charts => "Сортируемая таблица FPS и график «скорость — точность»",
            Page::Training => "Очередь обучения выбранных моделей",
            Page::Fps => "Измерение FPS и задержки выбранных моделей",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Action {
    Train,
    Fps,
    /// Пробный инференс на выбранном изображении (страница просмотра модели).
    Predict,
}

impl Action {
    pub fn key(self) -> &'static str {
        match self {
            Action::Train => "train",
            Action::Fps => "fps",
            Action::Predict => "predict",
        }
    }

    pub fn start_label(self) -> &'static str {
        match self {
            Action::Train => "Обучить",
            Action::Fps => "Замерить FPS",
            Action::Predict => "Запустить инференс",
        }
    }

    pub fn retry_label(self) -> &'static str {
        match self {
            Action::Train => "Обучить заново",
            Action::Fps => "Повторить замер",
            Action::Predict => "Повторить инференс",
        }
    }

    /// Название задачи для состояния очереди: «идёт замер FPS · yolo26n».
    pub fn title(self) -> &'static str {
        match self {
            Action::Train => "обучение",
            Action::Fps => "замер FPS",
            Action::Predict => "инференс",
        }
    }

    /// Кнопка пакетного запуска: все выбранные модели, по одной.
    pub fn batch_label(self) -> &'static str {
        match self {
            Action::Train => "Обучить все",
            Action::Fps => "Замерить все",
            Action::Predict => "Проверить все",
        }
    }

    /// Кнопка пакетного запуска: только модели без результата.
    pub fn pending_label(self) -> &'static str {
        match self {
            Action::Train => "Обучить необученные",
            Action::Fps => "Замерить не измеренные",
            Action::Predict => "Проверить необработанные",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub task: String,
    #[serde(default)]
    pub checkpoint: Option<String>,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub trainable: bool,
    #[serde(default)]
    pub predictable: bool,
    #[serde(default)]
    pub trained: bool,
    #[serde(default)]
    pub trained_path: Option<String>,
    #[serde(default)]
    pub pretrained: bool,
    #[serde(default)]
    pub train_blocker: Option<String>,
    #[serde(default)]
    pub predict_blocker: Option<String>,
    /// Одна метрика последнего успешного обучения (mAP50-95, mAP или маска).
    #[serde(default)]
    pub metric: Option<ModelMetric>,
    /// Последний замер FPS, сохранённый мостом на вкладке «Замер FPS».
    #[serde(default)]
    pub fps: Option<ModelFps>,
    /// Запуски обучения из `experiments/reproductions`, новые первыми.
    #[serde(default)]
    pub runs: Vec<RunSummary>,
}

/// Один запуск обучения: каталог, статус, параметры и кривые по эпохам.
#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct RunSummary {
    pub name: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub modified: String,
    #[serde(default)]
    pub directory: String,
    #[serde(default)]
    pub metric: Option<ModelMetric>,
    /// Отображаемые метрики запуска: «mAP50-95» → 0.206.
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    #[serde(default)]
    pub config: RunConfig,
    #[serde(default)]
    pub epoch_labels: Vec<f64>,
    /// Кривые обучения из results.csv/metrics.csv.
    #[serde(default)]
    pub history: Vec<RunSeries>,
}

impl RunSummary {
    pub fn short_name(&self) -> String {
        // Имя каталога — «модель-время-хеш»; хвост достаточно различим.
        let parts: Vec<&str> = self.name.split('-').collect();
        if parts.len() > 2 {
            parts[parts.len() - 2..].join("-")
        } else {
            self.name.clone()
        }
    }

    pub fn config_label(&self) -> String {
        let mut parts = Vec::new();
        if let Some(epochs) = self.config.epochs {
            parts.push(format!("{epochs} эпох"));
        }
        if let Some(size) = self.config.image_size {
            parts.push(format!("{size} px"));
        }
        if let Some(batch) = self.config.batch {
            parts.push(format!("батч {batch}"));
        }
        if !self.config.device.is_empty() {
            parts.push(self.config.device.clone());
        }
        if self.modified.is_empty() {
            parts.join(" · ")
        } else {
            let date = self.modified.replace('T', " ");
            parts.push(date.trim_end_matches("+00:00").to_string());
            parts.join(" · ")
        }
    }

    /// Кривые метрик качества для графика: mAP-серии, лучшие первыми.
    pub fn metric_series(&self) -> Vec<&RunSeries> {
        let mut series: Vec<&RunSeries> = self
            .history
            .iter()
            .filter(|series| series.is_metric() && series.is_drawable())
            .collect();
        series.sort_by_key(|series| series.metric_rank());
        series.truncate(4);
        series
    }

    /// Кривые потерь для графика: train/val box_loss в приоритете.
    pub fn loss_series(&self) -> Vec<&RunSeries> {
        let mut series: Vec<&RunSeries> = self
            .history
            .iter()
            .filter(|series| series.is_loss() && series.is_drawable())
            .collect();
        series.sort_by_key(|series| series.loss_rank());
        series.truncate(4);
        series
    }
}

/// Параметры прогона, общие для разных провайдеров.
#[derive(Clone, Debug, Deserialize, Default)]
#[allow(dead_code)]
pub struct RunConfig {
    #[serde(default)]
    pub epochs: Option<u32>,
    #[serde(default)]
    pub image_size: Option<u32>,
    #[serde(default)]
    pub batch: Option<u32>,
    #[serde(default)]
    pub device: String,
}

/// Одна кривая обучения из CSV провайдера.
#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct RunSeries {
    pub label: String,
    #[serde(default)]
    pub values: Vec<f64>,
}

impl RunSeries {
    fn low(&self) -> String {
        self.label.to_lowercase()
    }

    pub fn is_metric(&self) -> bool {
        let low = self.low();
        low.contains("map") && !low.contains("ema")
    }

    pub fn is_loss(&self) -> bool {
        self.low().contains("loss")
    }

    pub fn is_drawable(&self) -> bool {
        self.values.iter().any(|value| value.is_finite())
    }

    fn metric_rank(&self) -> u8 {
        let low = self.low();
        if low.contains("50-95") {
            0
        } else if low.contains("map50") {
            1
        } else {
            2
        }
    }

    fn loss_rank(&self) -> u8 {
        let low = self.low();
        if low.contains("box") {
            0
        } else if low.contains("loss") {
            1
        } else {
            2
        }
    }
}

/// Метрика обучения из манифеста каталога запуска.
#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct ModelMetric {
    pub label: String,
    pub value: f64,
    #[serde(default)]
    pub run: String,
}

impl ModelMetric {
    /// Подпись для карточки модели: «mAP50-95 0.157».
    pub fn label(&self) -> String {
        format!("{} {:.3}", self.label, self.value)
    }
}

/// Один замер скорости: последний замер и точки истории имеют один вид.
#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct ModelFps {
    pub fps: f64,
    #[serde(default)]
    pub device: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub weights_kind: String,
    #[serde(default)]
    pub measured_at: String,
    #[serde(default)]
    pub median_ms: Option<f64>,
    #[serde(default)]
    pub p95_ms: Option<f64>,
    #[serde(default)]
    pub mean_ms: Option<f64>,
    #[serde(default)]
    pub image_count: Option<u32>,
    /// Все сохранённые замеры этой модели, новые последними.
    #[serde(default)]
    pub history: Vec<ModelFps>,
}

impl ModelFps {
    /// Подпись для карточки модели: «147.3 FPS · cuda:0».
    pub fn label(&self) -> String {
        if self.device.is_empty() {
            format!("{:.1} FPS", self.fps)
        } else {
            format!("{:.1} FPS · {}", self.fps, self.device)
        }
    }
}

/// Ответ моста на инференс: кадр, детекции и сведения о запуске.
#[derive(Clone, Debug, Deserialize, Default)]
#[allow(dead_code)]
pub struct PredictionSummary {
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub image: String,
    #[serde(default)]
    pub image_width: u32,
    #[serde(default)]
    pub image_height: u32,
    #[serde(default)]
    pub count: usize,
    #[serde(default)]
    pub detections: Vec<PredictionBox>,
    /// Минимальный порог, при котором модель считала детекции.
    #[serde(default)]
    pub conf: f64,
    #[serde(default)]
    pub device: String,
    #[serde(default)]
    pub weights_kind: String,
    #[serde(default)]
    pub elapsed_s: f64,
}

#[derive(Clone, Debug, Deserialize, Default)]
#[allow(dead_code)]
pub struct PredictionBox {
    #[serde(default)]
    pub class_id: i64,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub score: f64,
    /// Координаты xyxy в пикселях исходного изображения (в JSON поле `box`).
    #[serde(rename = "box", default)]
    pub xyxy: [f64; 4],
    /// Внешний контур маски в пикселях исходного изображения; пусто для детекции.
    #[serde(default)]
    pub mask: Vec<[f64; 2]>,
}

impl ModelInfo {
    pub fn backend_label(&self) -> String {
        self.backend.clone().unwrap_or_else(|| "disabled".into())
    }

    pub fn task_label(&self) -> String {
        match self.task.as_str() {
            "detect" => "детекция".to_string(),
            "segment" => "сегментация".to_string(),
            "prompt_segment" => "SAM".to_string(),
            "semantic" => "семантика".to_string(),
            other => other.to_string(),
        }
    }

    pub fn weights_label(&self) -> &'static str {
        if self.trained {
            "обучена"
        } else if self.pretrained {
            "веса есть"
        } else {
            "весов нет"
        }
    }

    pub fn blocker(&self) -> Option<&str> {
        self.train_blocker
            .as_deref()
            .or(self.predict_blocker.as_deref())
            .filter(|reason| !reason.is_empty())
    }

    /// Может ли модель давать защитную область на странице «Пайплайн»:
    /// обучена, поддерживает инференс и возвращает рамки. Это обычные
    /// детекторы и instance-сегментаторы; их полигоны маски становятся
    /// защитой. Семантические модели и модели с подсказками не подходят.
    pub fn is_pipeline_detector(&self) -> bool {
        matches!(self.task.as_str(), "detect" | "segment") && self.predictable && self.trained
    }

    pub fn run_named(&self, name: &str) -> Option<&RunSummary> {
        self.runs.iter().find(|run| run.name == name)
    }

    /// Точки истории замеров; для файла без истории — единственный замер.
    pub fn fps_history(&self) -> Vec<&ModelFps> {
        match &self.fps {
            Some(fps) if !fps.history.is_empty() => fps.history.iter().collect(),
            Some(fps) => vec![fps],
            None => Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct Discovery {
    pub root: String,
    #[serde(default)]
    pub bridge: String,
    pub python: String,
    #[serde(default)]
    pub python_version: String,
    #[serde(default)]
    pub packages: BTreeMap<String, Option<String>>,
    pub dataset: String,
    #[serde(default)]
    pub dataset_exists: bool,
    #[serde(default)]
    pub images_list: Option<String>,
    #[serde(default)]
    pub images_dir: String,
    #[serde(default)]
    pub weights_dir: String,
    #[serde(default)]
    pub trained_dir: String,
    #[serde(default)]
    pub runs_dir: String,
    #[serde(default)]
    pub models: Vec<ModelInfo>,
}

impl Discovery {
    pub fn version(&self, package: &str) -> String {
        self.packages
            .get(package)
            .and_then(|value| value.clone())
            .unwrap_or_else(|| "—".into())
    }
}

/// Устройство вычислений, перечисленное мостом (`cpu`, `cuda:0`, ...).
#[derive(Clone, Debug, Deserialize)]
pub struct DeviceInfo {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub kind: String,
}

impl DeviceInfo {
    /// Подпись для выбора: идентификатор и, для CUDA, имя карты.
    pub fn label(&self) -> String {
        if self.kind == "cuda" && !self.name.is_empty() {
            format!("{} · {}", self.id, self.name)
        } else {
            self.id.clone()
        }
    }

    /// Порядок мощности: CUDA быстрее Apple MPS, MPS быстрее CPU.
    pub fn rank(&self) -> u8 {
        let rank = device_rank(&self.kind);
        if rank > 0 {
            return rank;
        }
        // Мост может не прислать `kind`; тогда ориентируемся на идентификатор.
        let id = self.id.to_ascii_lowercase();
        if id.starts_with("cuda") {
            40
        } else if id.starts_with("mps") || id.starts_with("metal") {
            30
        } else {
            0
        }
    }
}

/// Сила ускорителя: CPU < Apple MPS < CUDA. Неизвестный ускоритель выше CPU.
fn device_rank(kind: &str) -> u8 {
    match kind.trim().to_ascii_lowercase().as_str() {
        "cuda" => 40,
        "mps" | "metal" => 30,
        "" | "cpu" => 0,
        _ => 10,
    }
}

/// Список устройств и сведения об окружении вычислений.
#[derive(Clone, Debug, Deserialize, Default)]
pub struct DeviceCatalog {
    #[serde(default)]
    pub devices: Vec<DeviceInfo>,
    #[serde(default)]
    pub cuda: bool,
    /// Причина, по которой CUDA не перечислена (например, нет torch).
    #[serde(default)]
    pub error: Option<String>,
}

impl DeviceCatalog {
    pub fn has(&self, id: &str) -> bool {
        self.devices.iter().any(|device| device.id == id)
    }

    /// Самое производительное устройство из доступных. При равной мощности
    /// остаётся первое в списке моста (`cuda:0` раньше `cuda:1`).
    pub fn best(&self) -> Option<&DeviceInfo> {
        let mut best: Option<&DeviceInfo> = None;
        for device in &self.devices {
            match best {
                Some(current) if device.rank() <= current.rank() => {}
                _ => best = Some(device),
            }
        }
        best
    }
}

/// Состояние обнаружения устройств.
pub enum DeviceState {
    Loading,
    Ready(DeviceCatalog),
    Failed(String),
}

/// Состояние обнаружения окружения.
pub enum DiscoveryState {
    Loading,
    Ready(Discovery),
    Failed(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub python: Option<String>,
    pub dataset: Option<String>,
    pub viewer_dataset: Option<String>,
    pub images: Option<String>,
    /// Изображение для пробного инференса на странице просмотра модели.
    pub inference_image: Option<String>,
    pub epochs: u32,
    pub image_size: u32,
    pub batch: u32,
    /// Пустая строка — выбор не сделан: подставляется самое производительное
    /// доступное устройство (см. `resolve_devices`).
    pub train_device: String,
    pub fps_device: String,
    pub predict_device: String,
    /// Устройство инференса для конкретной модели; переопределяет `predict_device`.
    pub predict_devices: BTreeMap<String, String>,
    pub fps_duration: u32,
    pub fps_warmup: u32,
    /// Порог уверенности инференса в процентах (1–100).
    pub predict_conf: u32,
    /// Отмеченные модели; выбор переживает перезапуск приложения.
    pub selected_models: Vec<String>,
    /// Детектор табака на странице «Пайплайн».
    pub pipeline_model: Option<String>,
    /// Пороги и очистка конвейера маски сорняков (страница «Пайплайн»).
    pub pipeline: crate::pipeline::PipelineParams,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            python: None,
            dataset: None,
            viewer_dataset: None,
            images: None,
            inference_image: None,
            epochs: 5,
            image_size: 640,
            batch: 1,
            train_device: String::new(),
            fps_device: String::new(),
            predict_device: String::new(),
            predict_devices: BTreeMap::new(),
            fps_duration: 10,
            fps_warmup: 10,
            predict_conf: 25,
            selected_models: Vec::new(),
            pipeline_model: None,
            pipeline: crate::pipeline::PipelineParams::default(),
        }
    }
}

/// Пресеты размера изображения. Все кратны 32 (детекторы), а 384/576/768/960 —
/// ещё и 24, поэтому подходят и RF-DETR-сегментации (ей нужен размер, кратный 12/24).
pub const IMAGE_SIZE_PRESETS: [u32; 8] = [320, 384, 512, 576, 640, 768, 960, 1280];

impl Settings {
    pub fn load(path: &Path) -> Self {
        // Отсутствие файла — обычный первый запуск, а вот испорченный файл
        // означает потерю выбора устройств и путей, поэтому он попадает в лог.
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        match Self::parse(&raw) {
            Some(settings) => settings,
            None => {
                log_warn!(
                    "settings",
                    "{} не разобран, взяты значения по умолчанию",
                    path.display()
                );
                Self::default()
            }
        }
    }

    /// Разбирает JSON настроек, допуская BOM в начале файла: его добавляет
    /// часть редакторов. Без этого весь файл считался бы испорченным и
    /// настройки (включая выбор устройства) молча сбрасывались бы.
    fn parse(raw: &str) -> Option<Self> {
        serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()
    }

    pub fn save(&self, path: &Path) {
        let Ok(raw) = serde_json::to_string_pretty(self) else {
            return;
        };
        if let Err(error) = std::fs::write(path, raw) {
            log_warn!(
                "settings",
                "не удалось сохранить {}: {error}",
                path.display()
            );
        }
    }

    pub fn dataset_path(&self) -> Option<&str> {
        self.dataset.as_deref().filter(|value| !value.is_empty())
    }

    pub fn viewer_dataset_path(&self) -> Option<&str> {
        self.viewer_dataset
            .as_deref()
            .filter(|value| !value.is_empty())
    }

    pub fn images_path(&self) -> Option<&str> {
        self.images.as_deref().filter(|value| !value.is_empty())
    }

    /// Путь к изображению для пробного инференса.
    pub fn inference_image_path(&self) -> Option<&str> {
        self.inference_image
            .as_deref()
            .filter(|value| !value.is_empty())
    }

    pub fn bump_epochs(&mut self, delta: i32) {
        self.epochs = clamp_step(self.epochs, delta, 1, 500, 1);
    }

    pub fn bump_batch(&mut self, delta: i32) {
        self.batch = clamp_step(self.batch, delta, 1, 64, 1);
    }

    pub fn bump_warmup(&mut self, delta: i32) {
        self.fps_warmup = clamp_step(self.fps_warmup, delta, 1, 500, 5);
    }

    /// Порог уверенности инференса в процентах (1–100): ползунок в интерфейсе.
    pub fn set_conf(&mut self, percent: u32) {
        self.predict_conf = percent.clamp(1, 100);
    }

    pub fn set_image_size(&mut self, size: u32) {
        self.image_size = size;
    }

    pub fn cycle_duration(&mut self) {
        const VALUES: [u32; 4] = [5, 10, 30, 60];
        let index = VALUES.iter().position(|value| *value == self.fps_duration).unwrap_or(1);
        self.fps_duration = VALUES[(index + 1) % VALUES.len()];
    }

    pub fn set_device(&mut self, action: Action, device: String) {
        match action {
            Action::Train => self.train_device = device,
            Action::Fps => self.fps_device = device,
            Action::Predict => self.predict_device = device,
        }
    }

    /// Текущий выбор устройства для задачи; пусто — ещё не выбран.
    pub fn device(&self, action: Action) -> &str {
        match action {
            Action::Train => &self.train_device,
            Action::Fps => &self.fps_device,
            Action::Predict => &self.predict_device,
        }
    }

    /// Устройство инференса: переопределение модели, затем общий выбор.
    pub fn predict_device_for(&self, model_id: Option<&str>) -> &str {
        model_id
            .and_then(|id| self.predict_devices.get(id))
            .map(String::as_str)
            .filter(|device| !device.is_empty())
            .unwrap_or(&self.predict_device)
    }

    /// Запоминает устройство инференса конкретной модели.
    pub fn set_model_device(&mut self, model_id: &str, device: String) {
        self.predict_devices.insert(model_id.to_string(), device);
    }

    /// Подставляет самое производительное устройство там, где выбор не сделан
    /// или сохранённое устройство пропало (например, отключили GPU). Выбор
    /// пользователя не перезаписывается, если устройство по-прежнему доступно,
    /// а при неполном списке (torch не загрузился) — и вовсе не трогается:
    /// иначе временный сбой стёр бы сохранённое устройство.
    pub fn resolve_devices(&mut self, catalog: &DeviceCatalog) -> bool {
        let Some(best) = catalog.best().map(|device| device.id.clone()) else {
            return false;
        };
        let incomplete = catalog.error.is_some();
        let mut changed = false;
        for slot in [
            &mut self.train_device,
            &mut self.fps_device,
            &mut self.predict_device,
        ] {
            if !slot.is_empty() && (incomplete || catalog.has(slot)) {
                continue;
            }
            if *slot != best {
                *slot = best.clone();
                changed = true;
            }
        }
        for device in self.predict_devices.values_mut() {
            if !device.is_empty() && (incomplete || catalog.has(device)) {
                continue;
            }
            if *device != best {
                *device = best.clone();
                changed = true;
            }
        }
        changed
    }

    /// Убирает переопределения устройств для моделей, которых больше нет в реестре.
    pub fn prune_model_devices(&mut self, known: &BTreeSet<String>) -> bool {
        let before = self.predict_devices.len();
        self.predict_devices
            .retain(|model_id, _| known.contains(model_id));
        self.predict_devices.len() != before
    }
}

fn clamp_step(value: u32, delta: i32, minimum: u32, maximum: u32, step: u32) -> u32 {
    let step = step as i64;
    let change = delta as i64 * step;
    let updated = (value as i64 + change).clamp(minimum as i64, maximum as i64);
    updated as u32
}

/// Модели для пакетного запуска в порядке реестра: очередь выполнит их по одной.
/// `only_pending` оставляет только модели без результата (необученные или
/// ещё не измеренные).
pub fn batch_targets(
    models: &[ModelInfo],
    selected: &BTreeSet<String>,
    action: Action,
    only_pending: bool,
) -> Vec<String> {
    models
        .iter()
        .filter(|model| selected.contains(&model.id) && model.trainable)
        .filter(|model| match action {
            Action::Train => !only_pending || !model.trained,
            Action::Fps => model.predictable && (!only_pending || model.fps.is_none()),
            Action::Predict => false,
        })
        .map(|model| model.id.clone())
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Idle,
    Queued,
    Running,
    Done,
    Failed,
    Stopped,
}

impl Phase {
    pub fn is_active(self) -> bool {
        matches!(self, Phase::Queued | Phase::Running)
    }
}

/// Состояние одной задачи (обучение или замер) для конкретной модели.
pub struct JobState {
    pub action: Action,
    pub model_id: String,
    /// Поколение процесса моста; ноль, пока задача в очереди.
    pub token: u64,
    pub phase: Phase,
    pub fraction: f32,
    pub stage: String,
    pub detail: String,
    pub indeterminate: bool,
    /// Оценка оставшегося времени от моста, если данных уже достаточно.
    pub eta: Option<f32>,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
    pub log: Vec<String>,
    /// Журнал задачи на диске: события, stderr моста и трейсбек ошибки.
    /// Открывается при запуске процесса и остаётся до следующей попытки.
    pub journal: Option<std::sync::Arc<crate::logging::JobLog>>,
    pub started: Option<Instant>,
    pub finished: Option<Instant>,
}

impl JobState {
    pub fn new(action: Action, model_id: impl Into<String>) -> Self {
        Self {
            action,
            model_id: model_id.into(),
            token: 0,
            phase: Phase::Idle,
            fraction: 0.0,
            stage: String::new(),
            detail: String::new(),
            indeterminate: false,
            eta: None,
            result: None,
            error: None,
            log: Vec::new(),
            journal: None,
            started: None,
            finished: None,
        }
    }

    pub fn reset(&mut self) {
        self.phase = Phase::Queued;
        self.fraction = 0.0;
        self.stage = "В очереди".into();
        self.detail.clear();
        self.indeterminate = true;
        self.eta = None;
        self.result = None;
        self.error = None;
        self.log.clear();
        self.journal = None;
        self.started = None;
        self.finished = None;
    }

    /// Файл журнала задачи, если процесс уже запускался.
    pub fn journal_path(&self) -> Option<&Path> {
        self.journal.as_ref().map(|journal| journal.path())
    }

    pub fn elapsed(&self) -> Option<Duration> {
        match (self.started, self.finished) {
            (Some(start), Some(end)) => end.checked_duration_since(start),
            (Some(start), None) => Some(start.elapsed()),
            _ => None,
        }
    }

    pub fn elapsed_label(&self) -> String {
        match self.elapsed() {
            Some(duration) => format_duration(duration),
            None => String::new(),
        }
    }

    pub fn percent_label(&self) -> String {
        format!("{:.0}%", self.fraction.clamp(0.0, 1.0) * 100.0)
    }

    /// Оценка остатка в формате длительности; пока данных мало, её нет.
    pub fn eta_label(&self) -> Option<String> {
        let eta = self.eta?;
        if !eta.is_finite() || eta <= 1.0 || !self.phase.is_active() {
            return None;
        }
        Some(format_duration(Duration::from_secs_f32(
            eta.clamp(0.0, 7.0 * 24.0 * 3600.0),
        )))
    }

    pub fn status_label(&self) -> String {
        match self.phase {
            Phase::Idle => "не запускалась".into(),
            Phase::Queued => "в очереди".into(),
            Phase::Running => self.stage.clone(),
            Phase::Done => "готово".into(),
            Phase::Failed => "ошибка".into(),
            Phase::Stopped => "остановлено".into(),
        }
    }
}

pub fn format_duration(duration: Duration) -> String {
    let total = duration.as_secs();
    if total >= 3600 {
        format!("{}:{:02}:{:02}", total / 3600, (total % 3600) / 60, total % 60)
    } else if total >= 60 {
        format!("{}:{:02}", total / 60, total % 60)
    } else {
        format!("{total} с")
    }
}

/// Короткая подпись пути: последние два компонента.
///
/// Путь может прийти из `settings.json`, записанного на другой ОС, поэтому
/// разделители обеих систем нормализуются до `MAIN_SEPARATOR`: на Unix `PathBuf`
/// не считает `\` разделителем и вернул бы путь целиком.
pub fn short_path(value: &str) -> String {
    let normalized = if cfg!(windows) {
        value.replace('/', "\\")
    } else {
        value.replace('\\', "/")
    };
    let path = Path::new(&normalized);
    let components: Vec<String> = path
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect();
    if components.len() <= 2 {
        return value.to_string();
    }
    let tail = &components[components.len() - 2..];
    let mut label = String::from("…");
    for part in tail {
        let _ = write!(label, "{}{part}", std::path::MAIN_SEPARATOR);
    }
    label
}

pub fn file_exists(path: &str) -> bool {
    Path::new(path).is_file()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epochs_step_and_stop_at_bounds() {
        let mut settings = Settings::default();
        settings.bump_epochs(-1);
        assert_eq!(settings.epochs, 4);
        settings.bump_epochs(-10);
        assert_eq!(settings.epochs, 1, "нижняя граница не должна нарушаться");
        settings.epochs = 499;
        settings.bump_epochs(5);
        assert_eq!(settings.epochs, 500, "верхняя граница не должна нарушаться");
    }

    #[test]
    fn batch_and_warmup_use_their_own_ranges() {
        let mut settings = Settings::default();
        settings.bump_batch(-1);
        assert_eq!(settings.batch, 1);
        settings.fps_warmup = 10;
        settings.bump_warmup(-1);
        assert_eq!(settings.fps_warmup, 5);
        settings.bump_warmup(-1);
        assert_eq!(settings.fps_warmup, 1);
    }

    #[test]
    fn image_size_presets_cover_detectors_and_rfdetr_segmentation() {
        assert!(IMAGE_SIZE_PRESETS.iter().all(|size| size % 32 == 0));
        for size in [384, 576, 768, 960] {
            assert!(IMAGE_SIZE_PRESETS.contains(&size));
            assert_eq!(size % 24, 0);
        }
        let mut settings = Settings::default();
        assert_eq!(settings.image_size, 640);
        settings.set_image_size(384);
        assert_eq!(settings.image_size, 384);
    }

    #[test]
    fn duration_cycles_through_presets() {
        let mut settings = Settings::default();
        assert_eq!(settings.fps_duration, 10);
        settings.cycle_duration();
        assert_eq!(settings.fps_duration, 30);
        settings.cycle_duration();
        assert_eq!(settings.fps_duration, 60);
        settings.cycle_duration();
        assert_eq!(settings.fps_duration, 5);
    }

    #[test]
    fn device_choice_is_per_action() {
        let mut settings = Settings::default();
        assert_eq!(settings.train_device, "", "пусто — выбор по умолчанию");
        assert_eq!(settings.fps_device, "");
        settings.set_device(Action::Train, "cuda:0".into());
        assert_eq!(settings.train_device, "cuda:0");
        assert_eq!(settings.fps_device, "", "замер не меняет обучение");
    }

    #[test]
    fn the_most_powerful_device_is_preferred() {
        let catalog: DeviceCatalog = serde_json::from_str(
            r#"{
                "devices": [
                    {"id": "cpu", "name": "CPU", "kind": "cpu"},
                    {"id": "mps", "name": "Apple MPS", "kind": "mps"},
                    {"id": "cuda:0", "name": "First GPU", "kind": "cuda"},
                    {"id": "cuda:1", "name": "Second GPU", "kind": "cuda"}
                ],
                "cuda": true
            }"#,
        )
        .unwrap();
        assert_eq!(catalog.best().map(|device| device.id.as_str()), Some("cuda:0"));

        let cpu_only: DeviceCatalog = serde_json::from_str(
            r#"{"devices": [{"id": "cpu", "name": "CPU", "kind": "cpu"}], "cuda": false}"#,
        )
        .unwrap();
        assert_eq!(cpu_only.best().map(|device| device.id.as_str()), Some("cpu"));
        assert!(DeviceCatalog::default().best().is_none());
    }

    #[test]
    fn empty_choices_get_the_best_device_but_saved_choices_survive() {
        let catalog: DeviceCatalog = serde_json::from_str(
            r#"{"devices": [
                    {"id": "cpu", "name": "CPU", "kind": "cpu"},
                    {"id": "cuda:0", "name": "RTX", "kind": "cuda"}
                ], "cuda": true}"#,
        )
        .unwrap();

        let mut settings = Settings::default();
        assert!(settings.resolve_devices(&catalog), "пустой выбор заполняется");
        assert_eq!(settings.train_device, "cuda:0");
        assert_eq!(settings.fps_device, "cuda:0");
        assert_eq!(settings.predict_device, "cuda:0");

        settings.set_device(Action::Train, "cpu".into());
        assert!(
            !settings.resolve_devices(&catalog),
            "явный выбор не перезаписывается"
        );
        assert_eq!(settings.train_device, "cpu");

        settings.set_device(Action::Fps, "cuda:5".into());
        assert!(settings.resolve_devices(&catalog), "пропавшее устройство меняется");
        assert_eq!(settings.fps_device, "cuda:0");
    }

    #[test]
    fn an_incomplete_device_catalog_keeps_the_saved_choice() {
        let mut settings = Settings::default();
        settings.train_device = "cuda:0".into();
        let catalog: DeviceCatalog = serde_json::from_str(
            r#"{"devices": [{"id": "cpu", "name": "CPU", "kind": "cpu"}],
                "cuda": false, "error": "ImportError: no torch"}"#,
        )
        .unwrap();
        assert!(settings.resolve_devices(&catalog));
        assert_eq!(
            settings.train_device, "cuda:0",
            "временный сбой не должен стирать выбор"
        );
        assert_eq!(settings.fps_device, "cpu", "пустой выбор заполняется");
        assert!(!settings.resolve_devices(&catalog), "повтор ничего не меняет");
    }

    #[test]
    fn model_specific_inference_device_overrides_the_common_one() {
        let mut settings = Settings::default();
        settings.predict_device = "cuda:0".into();
        assert_eq!(settings.predict_device_for(Some("yolov8n")), "cuda:0");
        assert_eq!(settings.predict_device_for(None), "cuda:0");

        settings.set_model_device("yolov8n", "cpu".into());
        assert_eq!(settings.predict_device_for(Some("yolov8n")), "cpu");
        assert_eq!(
            settings.predict_device_for(Some("yolo26n")),
            "cuda:0",
            "другая модель сохраняет общий выбор"
        );

        // Пропавшее устройство модели заменяется самым мощным доступным.
        let catalog: DeviceCatalog = serde_json::from_str(
            r#"{"devices": [
                    {"id": "cpu", "name": "CPU", "kind": "cpu"},
                    {"id": "cuda:0", "name": "RTX", "kind": "cuda"}
                ], "cuda": true}"#,
        )
        .unwrap();
        settings.set_model_device("yolo26n", "cuda:9".into());
        assert!(settings.resolve_devices(&catalog));
        assert_eq!(settings.predict_device_for(Some("yolo26n")), "cuda:0");
        assert_eq!(
            settings.predict_device_for(Some("yolov8n")),
            "cpu",
            "сохранённый CPU не меняется"
        );
    }

    #[test]
    fn old_settings_keep_their_saved_device() {
        let restored: Settings =
            serde_json::from_str(r#"{"train_device": "cpu", "predict_device": "cuda:0"}"#)
                .unwrap();
        assert_eq!(restored.train_device, "cpu");
        assert_eq!(restored.predict_device, "cuda:0");
        assert!(restored.predict_devices.is_empty());
    }

    #[test]
    fn batch_targets_follow_the_registry_and_pending_filter() {
        let models: Vec<ModelInfo> = serde_json::from_str(
            r#"[
                {"id": "a", "task": "detect", "trainable": true, "predictable": true, "trained": true},
                {"id": "b", "task": "detect", "trainable": true, "predictable": true, "trained": false},
                {"id": "c", "task": "detect", "trainable": false, "predictable": true, "trained": false},
                {"id": "d", "task": "detect", "trainable": true, "predictable": true, "trained": false,
                 "fps": {"fps": 42.0}}
            ]"#,
        )
        .unwrap();
        let selected: BTreeSet<String> = ["a", "b", "c", "d"]
            .into_iter()
            .map(str::to_string)
            .collect();

        assert_eq!(
            batch_targets(&models, &selected, Action::Train, false),
            vec!["a", "b", "d"]
        );
        assert_eq!(
            batch_targets(&models, &selected, Action::Train, true),
            vec!["b", "d"],
            "уже обученная модель пропускается"
        );
        assert_eq!(
            batch_targets(&models, &selected, Action::Fps, true),
            vec!["a", "b"],
            "измеренная модель пропускается"
        );
        assert!(batch_targets(&models, &BTreeSet::new(), Action::Fps, false).is_empty());
        assert!(batch_targets(&models, &selected, Action::Predict, false).is_empty());
    }

    #[test]
    fn device_catalog_parses_and_labels_entries() {
        let raw = r#"{
            "devices": [
                {"id": "cpu", "name": "CPU", "kind": "cpu"},
                {"id": "cuda:0", "name": "NVIDIA RTX", "kind": "cuda"}
            ],
            "cuda": true,
            "error": null
        }"#;
        let catalog: DeviceCatalog = serde_json::from_str(raw).unwrap();
        assert_eq!(catalog.devices.len(), 2);
        assert!(catalog.cuda);
        assert!(catalog.has("cuda:0"));
        assert!(!catalog.has("cuda:1"));
        assert_eq!(catalog.devices[0].label(), "cpu");
        assert_eq!(catalog.devices[1].label(), "cuda:0 · NVIDIA RTX");

        let bare: DeviceCatalog = serde_json::from_str("{}").unwrap();
        assert!(bare.devices.is_empty());
        assert!(!bare.has("cpu"));
    }

    #[test]
    fn short_path_keeps_only_the_tail() {
        let separator = std::path::MAIN_SEPARATOR;
        let label = short_path(&format!(
            "C:{separator}project{separator}data{separator}tobacco{separator}data.yaml"
        ));
        assert!(
            label.ends_with(&format!("tobacco{separator}data.yaml")),
            "{label}"
        );
        assert!(label.starts_with('…'), "{label}");
    }

    #[test]
    fn short_path_accepts_separators_from_another_os() {
        let separator = std::path::MAIN_SEPARATOR;
        let label = short_path("C:\\project\\data\\tobacco\\data.yaml");
        assert!(
            label.ends_with(&format!("tobacco{separator}data.yaml")),
            "{label}"
        );
        assert!(label.starts_with('…'), "{label}");
    }

    #[test]
    fn durations_are_formatted_by_magnitude() {
        assert_eq!(format_duration(Duration::from_secs(5)), "5 с");
        assert_eq!(format_duration(Duration::from_secs(75)), "1:15");
        assert_eq!(format_duration(Duration::from_secs(3725)), "1:02:05");
    }

    #[test]
    fn weights_label_follows_the_refreshed_flags() {
        let model = |raw: &str| serde_json::from_str::<ModelInfo>(raw).unwrap();
        assert_eq!(
            model(r#"{"id": "m", "task": "detect"}"#).weights_label(),
            "весов нет"
        );
        assert_eq!(
            model(r#"{"id": "m", "task": "detect", "pretrained": true}"#).weights_label(),
            "веса есть"
        );
        assert_eq!(
            model(r#"{"id": "m", "task": "detect", "pretrained": true, "trained": true}"#)
                .weights_label(),
            "обучена"
        );
    }

    #[test]
    fn settings_survive_a_json_round_trip() {
        let mut settings = Settings {
            epochs: 12,
            image_size: 960,
            fps_device: "cuda:0".into(),
            viewer_dataset: Some("data/viewer/data.yaml".into()),
            ..Settings::default()
        };
        settings.set_model_device("yolov8n", "cpu".into());
        let raw = serde_json::to_string(&settings).unwrap();
        let restored: Settings = serde_json::from_str(&raw).unwrap();
        assert_eq!(restored.epochs, 12);
        assert_eq!(restored.image_size, 960);
        assert_eq!(restored.fps_device, "cuda:0");
        assert_eq!(
            restored.predict_device_for(Some("yolov8n")),
            "cpu",
            "устройство модели переживает перезапуск"
        );
        assert_eq!(
            restored.viewer_dataset_path(),
            Some("data/viewer/data.yaml")
        );
    }

    #[test]
    fn partial_json_keeps_defaults() {
        let restored: Settings = serde_json::from_str("{\"epochs\": 3}").unwrap();
        assert_eq!(restored.epochs, 3);
        assert_eq!(restored.image_size, 640);
        assert_eq!(restored.batch, 1);
        assert_eq!(
            restored.pipeline,
            crate::pipeline::PipelineParams::default(),
            "старый settings.json без pipeline получает пороги по умолчанию"
        );
    }

    #[test]
    fn pipeline_parameters_survive_a_json_round_trip() {
        let settings = Settings {
            pipeline: crate::pipeline::PipelineParams {
                conf: 0.4,
                h_min: 40,
                h_max: 80,
                s_min: 50,
                v_min: 60,
                padding: 3,
                min_area: 120,
                filter_contours: false,
            },
            ..Settings::default()
        };
        let raw = serde_json::to_string(&settings).unwrap();
        let restored: Settings = serde_json::from_str(&raw).unwrap();
        assert_eq!(restored.pipeline.conf, 0.4);
        assert_eq!(restored.pipeline.h_min, 40);
        assert_eq!(restored.pipeline.h_max, 80);
        assert_eq!(restored.pipeline.s_min, 50);
        assert_eq!(restored.pipeline.v_min, 60);
        assert_eq!(restored.pipeline.padding, 3);
        assert_eq!(restored.pipeline.min_area, 120);
        assert!(!restored.pipeline.filter_contours);
    }

    #[test]
    fn a_byte_order_mark_does_not_reset_settings() {
        let restored = Settings::parse("\u{feff}{\"epochs\": 3, \"train_device\": \"cpu\"}")
            .expect("BOM не должен ломать разбор");
        assert_eq!(restored.epochs, 3);
        assert_eq!(restored.train_device, "cpu");
        assert!(Settings::parse("not json").is_none());
    }

    #[test]
    fn model_card_labels_show_metric_and_fps() {
        let raw = r#"{
            "id": "yolov8s",
            "task": "detect",
            "trained": true,
            "metric": {"label": "mAP50-95", "value": 0.15769, "run": "yolov8s-1"},
            "fps": {"fps": 196.61, "device": "cuda:0", "mode": "direct"}
        }"#;
        let model: ModelInfo = serde_json::from_str(raw).unwrap();
        assert_eq!(
            model.metric.as_ref().map(ModelMetric::label).as_deref(),
            Some("mAP50-95 0.158")
        );
        assert_eq!(
            model.fps.as_ref().map(ModelFps::label).as_deref(),
            Some("196.6 FPS · cuda:0")
        );

        let bare: ModelInfo = serde_json::from_str(r#"{"id": "m", "task": "detect"}"#).unwrap();
        assert!(bare.metric.is_none());
        assert!(bare.fps.is_none());
    }

    #[test]
    fn pipeline_detectors_include_trained_segmentation_models() {
        let model = |raw: &str| -> ModelInfo { serde_json::from_str(raw).unwrap() };
        assert!(model(
            r#"{"id":"yolov8n","task":"detect","trained":true,"predictable":true}"#
        )
        .is_pipeline_detector());
        assert!(model(
            r#"{"id":"yolov8n-seg","task":"segment","trained":true,"predictable":true}"#
        )
        .is_pipeline_detector());
        assert!(
            !model(r#"{"id":"yolov8n-seg","task":"segment","trained":false,"predictable":true}"#)
                .is_pipeline_detector(),
            "необученная сегментация не даёт защиту по датасету"
        );
        assert!(
            !model(r#"{"id":"rtmdet-ins","task":"segment","trained":true,"predictable":false}"#)
                .is_pipeline_detector(),
            "без инференса модель не источник детекций"
        );
        assert!(
            !model(r#"{"id":"yolo26n-sem","task":"semantic","trained":true,"predictable":true}"#)
                .is_pipeline_detector(),
            "семантическая карта классов не заменяет рамки"
        );
        assert!(
            !model(r#"{"id":"sam","task":"prompt_segment","trained":true,"predictable":true}"#)
                .is_pipeline_detector(),
            "моделям с подсказками нужны точки или текст"
        );
        assert!(
            !model(r#"{"id":"yolov8n","task":"detect","trained":true,"predictable":false}"#)
                .is_pipeline_detector()
        );
    }

    #[test]
    fn fps_without_device_is_still_labelled() {
        let raw = r#"{"id": "m", "task": "detect", "fps": {"fps": 12.0}}"#;
        let model: ModelInfo = serde_json::from_str(raw).unwrap();
        assert_eq!(
            model.fps.as_ref().map(ModelFps::label).as_deref(),
            Some("12.0 FPS")
        );
    }

    #[test]
    fn eta_label_needs_an_active_job_and_a_positive_estimate() {
        let mut job = JobState::new(Action::Train, "yolov8s");
        job.phase = Phase::Running;
        job.eta = Some(75.0);
        assert_eq!(job.eta_label().as_deref(), Some("1:15"));
        job.eta = Some(0.4);
        assert_eq!(job.eta_label(), None);
        job.eta = Some(f32::INFINITY);
        assert_eq!(job.eta_label(), None);
        job.eta = Some(75.0);
        job.phase = Phase::Done;
        assert_eq!(job.eta_label(), None);
    }

    #[test]
    fn selected_models_survive_a_json_round_trip() {
        let settings = Settings {
            selected_models: vec!["yolo26n".into(), "yolov8s".into()],
            predict_conf: 40,
            inference_image: Some("data/frame.jpg".into()),
            ..Settings::default()
        };
        let raw = serde_json::to_string(&settings).unwrap();
        let restored: Settings = serde_json::from_str(&raw).unwrap();
        assert_eq!(restored.selected_models, vec!["yolo26n", "yolov8s"]);
        assert_eq!(restored.predict_conf, 40);
        assert_eq!(restored.inference_image_path(), Some("data/frame.jpg"));
    }

    #[test]
    fn old_settings_without_selection_use_defaults() {
        let restored: Settings = serde_json::from_str(r#"{"epochs": 3}"#).unwrap();
        assert!(restored.selected_models.is_empty());
        assert_eq!(restored.predict_device, "", "пусто — подставится лучшее");
        assert_eq!(restored.predict_conf, 25);
        assert_eq!(restored.inference_image_path(), None);
    }

    #[test]
    fn confidence_slider_is_clamped_to_percent_bounds() {
        let mut settings = Settings::default();
        settings.set_conf(0);
        assert_eq!(settings.predict_conf, 1);
        settings.set_conf(37);
        assert_eq!(settings.predict_conf, 37);
        settings.set_conf(250);
        assert_eq!(settings.predict_conf, 100);
    }

    #[test]
    fn run_history_separates_metrics_and_losses() {
        let raw = r#"{
            "id": "yolov8n",
            "task": "detect",
            "runs": [{
                "name": "yolov8n-20261204T090428Z-fde0d6f7",
                "status": "complete",
                "epoch_labels": [1, 2, 3],
                "metrics": {"mAP50-95": 0.206, "precision": 0.549},
                "config": {"epochs": 8, "image_size": 640, "batch": 1, "device": "cuda:0"},
                "history": [
                    {"label": "mAP50", "values": [0.1, 0.2, 0.25]},
                    {"label": "mAP50-95", "values": [0.05, 0.12, 0.2]},
                    {"label": "train · box loss", "values": [2.0, 1.5, 1.2]},
                    {"label": "val · box loss", "values": [1.8, 1.4, 1.1]},
                    {"label": "lr", "values": [0.01, 0.01, 0.01]}
                ]
            }]
        }"#;
        let model: ModelInfo = serde_json::from_str(raw).unwrap();
        assert_eq!(model.runs.len(), 1);
        let run = &model.runs[0];
        assert_eq!(run.short_name(), "20261204T090428Z-fde0d6f7");
        assert!(run.config_label().contains("8 эпох"));
        let metrics: Vec<&str> = run
            .metric_series()
            .iter()
            .map(|series| series.label.as_str())
            .collect();
        assert_eq!(metrics, vec!["mAP50-95", "mAP50"]);
        let losses: Vec<&str> = run
            .loss_series()
            .iter()
            .map(|series| series.label.as_str())
            .collect();
        assert_eq!(losses.len(), 2);
        assert!(losses.iter().all(|label| label.contains("box loss")));
    }

    #[test]
    fn fps_history_falls_back_to_the_latest_measurement() {
        let raw = r#"{
            "id": "yolov8n",
            "task": "detect",
            "fps": {
                "fps": 120.0,
                "device": "cpu",
                "history": [
                    {"fps": 100.0, "device": "cpu"},
                    {"fps": 120.0, "device": "cuda:0", "median_ms": 8.0}
                ]
            }
        }"#;
        let model: ModelInfo = serde_json::from_str(raw).unwrap();
        let history = model.fps_history();
        assert_eq!(history.len(), 2);
        assert_eq!(history[1].device, "cuda:0");
        assert_eq!(history[1].median_ms, Some(8.0));

        let legacy: ModelInfo =
            serde_json::from_str(r#"{"id": "m", "task": "detect", "fps": {"fps": 12.0}}"#).unwrap();
        assert_eq!(legacy.fps_history().len(), 1);
        assert_eq!(legacy.fps_history()[0].fps, 12.0);
    }

    #[test]
    fn prediction_summary_parses_bridge_result() {
        let raw = r#"{
            "model_id": "yolov8n",
            "image": "C:\\data\\frame.jpg",
            "image_width": 1280,
            "image_height": 720,
            "count": 1,
            "conf": 0.01,
            "device": "cuda:0",
            "weights_kind": "pretrained",
            "elapsed_s": 0.042,
            "detections": [{
                "class_id": 0,
                "label": "tobacco",
                "score": 0.87,
                "box": [10.0, 20.0, 110.0, 220.0],
                "mask": [[10.0, 20.0], [110.0, 20.0], [110.0, 220.0]]
            }]
        }"#;
        let summary: PredictionSummary = serde_json::from_str(raw).unwrap();
        assert_eq!(summary.count, 1);
        assert_eq!(summary.detections.len(), 1);
        assert_eq!(summary.detections[0].label, "tobacco");
        assert_eq!(summary.detections[0].xyxy, [10.0, 20.0, 110.0, 220.0]);
        assert_eq!(summary.detections[0].mask.len(), 3);
        assert_eq!(summary.image_width, 1280);
    }
}

