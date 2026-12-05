//! Состояние приложения: модели из реестра, настройки прогонов и задачи.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Page {
    Models,
    Dataset,
    Training,
    Fps,
}

impl Page {
    pub const ALL: [Page; 4] = [Page::Models, Page::Dataset, Page::Training, Page::Fps];

    pub fn title(self) -> &'static str {
        match self {
            Page::Models => "Модели",
            Page::Dataset => "Датасет",
            Page::Training => "Обучение",
            Page::Fps => "Замер FPS",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            Page::Models => "Доступные детекторы из реестра MODELS_REGESTRY",
            Page::Dataset => "Просмотр изображений датасета, боксов и масок",
            Page::Training => "Очередь обучения выбранных моделей",
            Page::Fps => "Измерение FPS и задержки выбранных моделей",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Action {
    Train,
    Fps,
}

impl Action {
    pub fn key(self) -> &'static str {
        match self {
            Action::Train => "train",
            Action::Fps => "fps",
        }
    }

    pub fn start_label(self) -> &'static str {
        match self {
            Action::Train => "Обучить",
            Action::Fps => "Замерить FPS",
        }
    }

    pub fn retry_label(self) -> &'static str {
        match self {
            Action::Train => "Обучить заново",
            Action::Fps => "Повторить замер",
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

/// Последний замер скорости для модели.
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

impl ModelInfo {
    pub fn backend_label(&self) -> String {
        self.backend.clone().unwrap_or_else(|| "disabled".into())
    }

    pub fn task_label(&self) -> String {
        match self.task.as_str() {
            "detect" => "детекция".to_string(),
            "segment" => "сегментация".to_string(),
            "prompt_segment" => "SAM".to_string(),
            "semantic" => "semantic".to_string(),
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
    pub epochs: u32,
    pub image_size: u32,
    pub batch: u32,
    pub train_device: String,
    pub fps_device: String,
    pub fps_duration: u32,
    pub fps_warmup: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            python: None,
            dataset: None,
            viewer_dataset: None,
            images: None,
            epochs: 5,
            image_size: 640,
            batch: 1,
            train_device: "cpu".into(),
            fps_device: "cpu".into(),
            fps_duration: 10,
            fps_warmup: 10,
        }
    }
}

impl Settings {
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) {
        if let Ok(raw) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(path, raw);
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

    pub fn bump_epochs(&mut self, delta: i32) {
        self.epochs = clamp_step(self.epochs, delta, 1, 500, 1);
    }

    pub fn bump_batch(&mut self, delta: i32) {
        self.batch = clamp_step(self.batch, delta, 1, 64, 1);
    }

    pub fn bump_warmup(&mut self, delta: i32) {
        self.fps_warmup = clamp_step(self.fps_warmup, delta, 1, 500, 5);
    }

    pub fn cycle_image_size(&mut self) {
        const SIZES: [u32; 4] = [320, 640, 960, 1280];
        let index = SIZES.iter().position(|size| *size == self.image_size).unwrap_or(1);
        self.image_size = SIZES[(index + 1) % SIZES.len()];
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
        }
    }
}

fn clamp_step(value: u32, delta: i32, minimum: u32, maximum: u32, step: u32) -> u32 {
    let step = step as i64;
    let change = delta as i64 * step;
    let updated = (value as i64 + change).clamp(minimum as i64, maximum as i64);
    updated as u32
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
    pub started: Option<Instant>,
    pub finished: Option<Instant>,
}

impl JobState {
    pub fn new(action: Action, model_id: impl Into<String>) -> Self {
        Self {
            action,
            model_id: model_id.into(),
            phase: Phase::Idle,
            fraction: 0.0,
            stage: String::new(),
            detail: String::new(),
            indeterminate: false,
            eta: None,
            result: None,
            error: None,
            log: Vec::new(),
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
        self.started = None;
        self.finished = None;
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
    fn image_size_cycles_through_presets() {
        let mut settings = Settings::default();
        assert_eq!(settings.image_size, 640);
        settings.cycle_image_size();
        assert_eq!(settings.image_size, 960);
        settings.cycle_image_size();
        assert_eq!(settings.image_size, 1280);
        settings.cycle_image_size();
        assert_eq!(settings.image_size, 320);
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
        assert_eq!(settings.train_device, "cpu");
        assert_eq!(settings.fps_device, "cpu");
        settings.set_device(Action::Train, "cuda:0".into());
        assert_eq!(settings.train_device, "cuda:0");
        assert_eq!(settings.fps_device, "cpu", "замер не меняет обучение");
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
        let settings = Settings {
            epochs: 12,
            image_size: 960,
            fps_device: "cuda:0".into(),
            viewer_dataset: Some("data/viewer/data.yaml".into()),
            ..Settings::default()
        };
        let raw = serde_json::to_string(&settings).unwrap();
        let restored: Settings = serde_json::from_str(&raw).unwrap();
        assert_eq!(restored.epochs, 12);
        assert_eq!(restored.image_size, 960);
        assert_eq!(restored.fps_device, "cuda:0");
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
}

