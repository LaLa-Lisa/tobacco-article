//! Запуск Python-моста и разбор его событий.
//!
//! Мост пишет одну JSONL-строку на событие в stdout, поэтому обмен с ним
//! не требует опроса файлов и одинаково работает для обучения и замера FPS.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

use serde_json::Value;

use crate::dataset::{DatasetData, PreviewImage, PreviewKey};
use crate::logging::{log_debug, log_warn};
use crate::state::{Action, DeviceCatalog, Discovery, ModelInfo, Settings, file_exists};

/// Порог, при котором мост считает детекции. Интерфейс фильтрует их ползунком,
/// поэтому модель не перезапускается при изменении порога.
pub const PREDICT_MIN_CONF: f64 = 0.01;

#[derive(Debug)]
pub enum BridgeEvent {
    Ready,
    Progress {
        fraction: f32,
        stage: String,
        detail: String,
        indeterminate: bool,
        /// Оценка остатка в секундах; появляется, когда мост накопил данные.
        eta_s: Option<f32>,
    },
    Result(Value),
    /// Ошибка задачи: текст для интерфейса и диагностика для файла журнала.
    /// Мост присылает трейсбек и хвост вывода библиотек, но интерфейсу они не
    /// помещаются — их место в `logs/jobs`.
    Error {
        message: String,
        traceback: String,
        tail: Vec<String>,
    },
    Stderr(String),
    Exited(Option<i32>),
}

#[derive(Debug)]
pub enum AppEvent {
    Discovery(Result<Discovery, String>),
    /// Список устройств вычислений: отдельная команда моста, потому что для
    /// перечисления CUDA нужен torch, а обнаружение реестра его не импортирует.
    Devices(Result<DeviceCatalog, String>),
    /// Повторное чтение реестра без экрана загрузки: отмечает веса, появившиеся
    /// после обучения или скачивания.
    DiscoveryRefreshed(Result<Discovery, String>),
    /// Событие процесса задачи; `token` отбрасывает опоздавшие ответы
    /// остановленного процесса, который успел перезапуститься.
    Job {
        key: String,
        token: u64,
        event: BridgeEvent,
    },
    /// Результат чтения датасета для страницы «Датасет».
    Dataset {
        token: u64,
        result: Result<DatasetData, String>,
    },
    /// Готовая карточка галереи или ошибка её отрисовки.
    GalleryPreview {
        epoch: u64,
        key: PreviewKey,
        result: Result<PreviewImage, String>,
    },
    /// Базовый кадр страницы модели: изображение с обучающей разметкой.
    DetailFrame {
        epoch: u64,
        path: String,
        options: crate::dataset::PreviewOptions,
        result: Result<PreviewImage, String>,
    },
    /// Прочитанные таблицы и графики статьи.
    Charts {
        generation: u64,
        data: crate::figures::ChartsData,
    },
    /// Выборка страницы «Пайплайн»; `val` или первая непустая.
    PipelineSamples {
        generation: u64,
        result: Result<crate::pipeline::PipelineSamples, String>,
    },
    /// Панели этапов конвейера для выбранного кадра и порогов.
    PipelineStages {
        generation: u64,
        result: Result<crate::pipeline::StageSet, String>,
    },
    /// Ход инференса выбранной модели на странице «Пайплайн».
    PipelineDetection {
        generation: u64,
        event: BridgeEvent,
    },
    /// График сохранён в PNG/PGF или выгрузка не удалась.
    Figure {
        key: String,
        result: Result<PathBuf, String>,
    },
}

pub fn app_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

pub fn repo_root() -> PathBuf {
    app_dir()
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(app_dir)
}

pub fn bridge_script() -> PathBuf {
    app_dir().join("bridge").join("main.py")
}

pub fn settings_path() -> PathBuf {
    app_dir().join("settings.json")
}

/// Интерпретатор по умолчанию: окружение ноутбуков, затем python из PATH.
pub fn default_python() -> PathBuf {
    if let Ok(value) = std::env::var("VISUAL_APP_PYTHON") {
        if !value.trim().is_empty() {
            return PathBuf::from(value);
        }
    }
    let venv = repo_root().join(".venv-notebooks");
    let candidates = [
        venv.join("Scripts").join("python.exe"),
        venv.join("bin").join("python"),
        venv.join("bin").join("python3"),
    ];
    for candidate in candidates {
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
}

pub fn python_from(settings: &Settings) -> PathBuf {
    match settings
        .python
        .as_deref()
        .filter(|value| !value.trim().is_empty())
    {
        Some(value) => PathBuf::from(value),
        None => default_python(),
    }
}

fn command(python: &Path) -> Command {
    let mut command = Command::new(python);
    command
        .current_dir(repo_root())
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1");
    command
}

/// Запрос одной задачи; поля повторяют то, что ожидает bridge/jobs.py.
pub fn build_request(
    action: Action,
    model_id: &str,
    settings: &Settings,
    dataset: Option<&str>,
    images: Option<&str>,
) -> Value {
    let config = match action {
        Action::Train => serde_json::json!({
            "dataset": dataset,
            "epochs": settings.epochs,
            "image_size": settings.image_size,
            "batch": settings.batch,
            "device": settings.train_device,
        }),
        Action::Fps => serde_json::json!({
            "images": images,
            "duration_s": settings.fps_duration,
            "warmup_frames": settings.fps_warmup,
            "device": settings.fps_device,
        }),
        Action::Predict => serde_json::json!({
            "image": settings.inference_image_path(),
            "conf": PREDICT_MIN_CONF,
            "device": settings.predict_device_for(Some(model_id)),
        }),
    };
    serde_json::json!({
        "action": action.key(),
        "model_id": model_id,
        "config": config,
    })
}

/// Запрос детекции одного кадра для страницы «Пайплайн»: порог фиксирован
/// минимальным, чтобы ползунок уверенности только фильтровал готовые рамки.
pub fn prediction_request(model_id: &str, image: &str, device: &str) -> Value {
    serde_json::json!({
        "action": Action::Predict.key(),
        "model_id": model_id,
        "config": {
            "image": image,
            "conf": PREDICT_MIN_CONF,
            "device": device,
        },
    })
}

/// Сообщает мосту, куда писать захваченный вывод библиотек. Мост открывает
/// этот файл сам, поэтому хвост переживает падение интерпретатора до отправки
/// события об ошибке.
pub fn attach_log(request: &mut Value, path: &Path) {
    request["log"] = Value::String(path.to_string_lossy().into_owned());
}

pub fn parse_event(line: &str) -> Option<BridgeEvent> {
    let value: Value = serde_json::from_str(line).ok()?;
    let kind = value.get("event")?.as_str()?;
    match kind {
        "ready" => Some(BridgeEvent::Ready),
        "progress" => Some(BridgeEvent::Progress {
            fraction: value
                .get("fraction")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32,
            stage: value
                .get("stage")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            detail: value
                .get("detail")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            indeterminate: value
                .get("indeterminate")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            eta_s: value
                .get("eta_s")
                .and_then(Value::as_f64)
                .map(|seconds| seconds as f32)
                .filter(|seconds| seconds.is_finite() && *seconds > 0.0),
        }),
        "result" => Some(BridgeEvent::Result(
            value.get("result").cloned().unwrap_or(Value::Null),
        )),
        "error" => {
            let message = value
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("задача завершилась ошибкой")
                .to_string();
            let traceback = value
                .get("traceback")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let tail = value
                .get("log")
                .and_then(Value::as_array)
                .map(|lines| {
                    lines
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            Some(BridgeEvent::Error {
                message,
                traceback,
                tail,
            })
        }
        _ => None,
    }
}

/// Запуск задачи; поток-читатель заканчивает работу событием `Exited`.
pub fn spawn_job(
    python: &Path,
    request: &Value,
    key: String,
    token: u64,
    sender: mpsc::Sender<AppEvent>,
) -> Result<Arc<Mutex<Child>>, String> {
    let payload = serde_json::to_vec(request)
        .map_err(|error| format!("Не удалось сериализовать запрос: {error}"))?;
    log_debug!(
        "bridge",
        "запуск {} {} run: {} байт запроса",
        python.display(),
        bridge_script().display(),
        payload.len()
    );
    let mut child = command(python)
        .arg("-u")
        .arg(bridge_script())
        .arg("run")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            format!(
                "Не удалось запустить Python «{}»: {error}. Укажите интерпретатор в настройках \
                 или переменной VISUAL_APP_PYTHON.",
                python.display()
            )
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&payload)
            .map_err(|error| format!("Не удалось передать запрос мосту: {error}"))?;
    }
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let handle = Arc::new(Mutex::new(child));

    if let Some(stdout) = stdout {
        let sender = sender.clone();
        let key = key.clone();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if line.trim().is_empty() {
                    continue;
                }
                match parse_event(&line) {
                    Some(event) => {
                        let _ = sender.send(AppEvent::Job {
                            key: key.clone(),
                            token,
                            event,
                        });
                    }
                    // Не-JSON строка означает, что мост не успел увести вывод
                    // библиотеки в свою трубу (падение до `EventChannel`).
                    // В интерфейсе такие строки не видны, поэтому — в лог.
                    None => log_warn!(
                        "bridge",
                        "не JSON-событие в stdout задачи {key}: {}",
                        line.chars().take(300).collect::<String>()
                    ),
                }
            }
        });
    }

    if let Some(stderr) = stderr {
        let sender = sender.clone();
        let key = key.clone();
        thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if line.trim().is_empty() {
                    continue;
                }
                let _ = sender.send(AppEvent::Job {
                    key: key.clone(),
                    token,
                    event: BridgeEvent::Stderr(line),
                });
            }
        });
    }

    // Чтение stdout завершается по EOF, поэтому код возврата приходит последним
    // и не может обогнать события панели прогресса. Ожидание опрашивается
    // короткими попытками: если поток держал бы мьютекс внутри `wait`, кнопка
    // «Остановить» не смогла бы дождаться блокировки и убить процесс.
    let waiter = handle.clone();
    thread::spawn(move || {
        let code = loop {
            let status = match waiter.lock() {
                Ok(mut child) => match child.try_wait() {
                    Ok(Some(status)) => Some(status.code()),
                    Ok(None) => None,
                    Err(_) => Some(None),
                },
                Err(_) => Some(None),
            };
            match status {
                Some(code) => break code,
                None => thread::sleep(std::time::Duration::from_millis(40)),
            }
        };
        let _ = sender.send(AppEvent::Job {
            key,
            token,
            event: BridgeEvent::Exited(code),
        });
    });

    Ok(handle)
}

/// Запуск инференса для страницы «Пайплайн».
///
/// Отличие от `spawn_job` — собственный канал событий с номером поколения:
/// смена кадра или модели убивает прежний процесс, а его опоздавшие ответы
/// не должны перерисовать чужой кадр.
pub fn spawn_prediction(
    python: &Path,
    request: &Value,
    generation: u64,
    sender: mpsc::Sender<AppEvent>,
) -> Result<Arc<Mutex<Child>>, String> {
    let payload = serde_json::to_vec(request)
        .map_err(|error| format!("Не удалось сериализовать запрос: {error}"))?;
    let mut child = command(python)
        .arg("-u")
        .arg(bridge_script())
        .arg("run")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            format!(
                "Не удалось запустить Python «{}»: {error}. Укажите интерпретатор в настройках \
                 или переменной VISUAL_APP_PYTHON.",
                python.display()
            )
        })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&payload)
            .map_err(|error| format!("Не удалось передать запрос мосту: {error}"))?;
    }
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let handle = Arc::new(Mutex::new(child));

    if let Some(stdout) = stdout {
        let sender = sender.clone();
        let waiter = handle.clone();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if line.trim().is_empty() {
                    continue;
                }
                match parse_event(&line) {
                    Some(event) => {
                        let _ = sender.send(AppEvent::PipelineDetection { generation, event });
                    }
                    None => log_warn!(
                        "bridge",
                        "не JSON-событие в stdout инференса: {}",
                        line.chars().take(300).collect::<String>()
                    ),
                }
            }
            // Код возврата отправляется после EOF stdout: иначе `Exited` мог бы
            // обогнать последние события и оставить страницу в загрузке.
            wait_for_exit(waiter, sender, generation);
        });
    } else {
        wait_for_exit(handle.clone(), sender.clone(), generation);
    }

    if let Some(stderr) = stderr {
        let sender = sender.clone();
        thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                if line.trim().is_empty() {
                    continue;
                }
                let _ = sender.send(AppEvent::PipelineDetection {
                    generation,
                    event: BridgeEvent::Stderr(line),
                });
            }
        });
    }

    Ok(handle)
}

/// Дожидается завершения процесса и сообщает код возврата.
fn wait_for_exit(
    waiter: Arc<Mutex<Child>>,
    sender: mpsc::Sender<AppEvent>,
    generation: u64,
) {
    thread::spawn(move || {
        let code = loop {
            let status = match waiter.lock() {
                Ok(mut child) => match child.try_wait() {
                    Ok(Some(status)) => Some(status.code()),
                    Ok(None) => None,
                    Err(_) => Some(None),
                },
                Err(_) => Some(None),
            };
            match status {
                Some(code) => break code,
                None => thread::sleep(std::time::Duration::from_millis(40)),
            }
        };
        let _ = sender.send(AppEvent::PipelineDetection {
            generation,
            event: BridgeEvent::Exited(code),
        });
    });
}

/// Обнаружение окружения выполняется в фоне: импорт библиотек может быть долгим.
pub fn spawn_discovery(python: &Path, sender: mpsc::Sender<AppEvent>) {
    spawn_discovery_into(python, sender, false);
}

/// Повторное обнаружение после успешной задачи: обновляет отметки весов, не
/// переводя страницу в состояние «идёт поиск окружения».
pub fn spawn_discovery_refresh(python: &Path, sender: mpsc::Sender<AppEvent>) {
    spawn_discovery_into(python, sender, true);
}

fn spawn_discovery_into(python: &Path, sender: mpsc::Sender<AppEvent>, refresh: bool) {
    let python = python.to_path_buf();
    thread::spawn(move || {
        let result = run_discovery(&python);
        let event = if refresh {
            AppEvent::DiscoveryRefreshed(result)
        } else {
            AppEvent::Discovery(result)
        };
        let _ = sender.send(event);
    });
}

fn run_discovery(python: &Path) -> Result<Discovery, String> {
    let output = command(python)
        .arg("-u")
        .arg(bridge_script())
        .arg("discovery")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|error| {
            format!(
                "Не удалось запустить Python «{}»: {error}. Укажите интерпретатор в настройках \
                 или переменной VISUAL_APP_PYTHON.",
                python.display()
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String = stderr.lines().rev().take(8).collect::<Vec<_>>().join("\n");
        return Err(format!(
            "Мост завершился с кодом {:?}.\n{}",
            output.status.code(),
            tail.trim()
        ));
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str::<Discovery>(&raw)
        .map_err(|error| format!("Не удалось разобрать описание реестра: {error}"))
}

/// Перечисление устройств в фоне: импорт torch может занимать секунды.
pub fn spawn_devices(python: &Path, sender: mpsc::Sender<AppEvent>) {
    let python = python.to_path_buf();
    thread::spawn(move || {
        let result = run_devices(&python);
        let _ = sender.send(AppEvent::Devices(result));
    });
}

fn run_devices(python: &Path) -> Result<DeviceCatalog, String> {
    let output = command(python)
        .arg("-u")
        .arg(bridge_script())
        .arg("devices")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|error| format!("Не удалось запустить Python «{}»: {error}", python.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String = stderr.lines().rev().take(8).collect::<Vec<_>>().join("\n");
        return Err(format!(
            "Не удалось получить список устройств (код {:?}).\n{}",
            output.status.code(),
            tail.trim()
        ));
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    parse_device_catalog(&raw)
}

/// Рендер одного графика в PNG: `bridge/main.py figure` получает JSON со
/// спекой и путём сохранения, а возвращает путь и размер файла.
pub fn run_figure(python: &Path, spec: &Value) -> Result<PathBuf, String> {
    let payload = serde_json::to_vec(spec)
        .map_err(|error| format!("Не удалось сериализовать график: {error}"))?;
    let mut child = command(python)
        .arg("-u")
        .arg(bridge_script())
        .arg("figure")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            format!(
                "Не удалось запустить Python «{}»: {error}. Укажите интерпретатор в настройках \
                 или переменной VISUAL_APP_PYTHON.",
                python.display()
            )
        })?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&payload)
            .map_err(|error| format!("Не удалось передать график мосту: {error}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|error| format!("Не удалось дождаться рендера графика: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let message = stderr
            .lines()
            .rev()
            .find_map(|line| {
                serde_json::from_str::<Value>(line.trim())
                    .ok()
                    .and_then(|value| value.get("error")?.as_str().map(str::to_string))
            })
            .or_else(|| {
                stderr
                    .lines()
                    .rev()
                    .find(|line| !line.trim().is_empty())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "мост завершил рендер с ошибкой".into());
        return Err(message);
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    let value: Value = serde_json::from_str(raw.trim())
        .map_err(|error| format!("Не удалось разобрать ответ рендера: {error}"))?;
    let path = value
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| "мост не вернул путь к PNG".to_string())?;
    Ok(PathBuf::from(path))
}

pub fn parse_device_catalog(raw: &str) -> Result<DeviceCatalog, String> {
    serde_json::from_str::<DeviceCatalog>(raw)
        .map_err(|error| format!("Не удалось разобрать список устройств: {error}"))
}

/// Предупреждения о готовности окружения для выбранной страницы.
pub fn environment_warnings(discovery: &Discovery, settings: &Settings) -> Vec<String> {
    let mut warnings = Vec::new();
    match settings.dataset_path() {
        Some(path) if file_exists(path) => {}
        Some(path) => warnings.push(format!("Датасет не найден: {}", crate::state::short_path(path))),
        None => warnings.push(format!(
            "Датасет не выбран (по умолчанию: {})",
            crate::state::short_path(&discovery.dataset)
        )),
    }
    if settings.epochs == 0 {
        warnings.push("Число эпох должно быть положительным".into());
    }
    if settings.image_size % 24 != 0 {
        let segment: Vec<&str> = discovery
            .models
            .iter()
            .filter(|model| {
                model.trainable
                    && model.backend.as_deref() == Some("rfdetr")
                    && model.task == "segment"
                    && settings.selected_models.iter().any(|id| id == &model.id)
            })
            .map(|model| model.id.as_str())
            .collect();
        if !segment.is_empty() {
            warnings.push(format!(
                "Размер {} px не кратен 24: RF-DETR-сегментации ({}) нужны 384/576/768/960 px",
                settings.image_size,
                segment.join(", ")
            ));
        }
    }
    warnings
}

pub fn fps_warnings(settings: &Settings) -> Vec<String> {
    let mut warnings = Vec::new();
    match settings.images_path() {
        Some(path) if Path::new(path).exists() => {}
        Some(path) => warnings.push(format!(
            "Источник изображений не найден: {}",
            crate::state::short_path(path)
        )),
        None => warnings.push("Не выбран источник изображений".into()),
    }
    warnings
}

/// Сколько моделей можно обучать по данным реестра.
#[allow(dead_code)]
pub fn trainable_count(models: &[ModelInfo]) -> usize {
    models.iter().filter(|model| model.trainable).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn progress_event_is_parsed() {
        let line = r#"{"event": "progress", "fraction": 0.42, "stage": "Training", "detail": "эпоха 2 из 5", "indeterminate": false, "elapsed_s": 12.5, "eta_s": 44.5}"#;
        match parse_event(line) {
            Some(BridgeEvent::Progress {
                fraction,
                stage,
                detail,
                indeterminate,
                eta_s,
            }) => {
                assert!((fraction - 0.42).abs() < 1e-6);
                assert_eq!(stage, "Training");
                assert_eq!(detail, "эпоха 2 из 5");
                assert!(!indeterminate);
                assert!((eta_s.unwrap() - 44.5).abs() < 1e-6);
            }
            other => panic!("неожиданное событие: {other:?}"),
        }
    }

    #[test]
    fn progress_defaults_are_safe() {
        match parse_event(r#"{"event": "progress"}"#) {
            Some(BridgeEvent::Progress {
                fraction,
                stage,
                indeterminate,
                eta_s,
                ..
            }) => {
                assert_eq!(fraction, 0.0);
                assert!(stage.is_empty());
                assert!(!indeterminate);
                assert!(eta_s.is_none());
            }
            other => panic!("неожиданное событие: {other:?}"),
        }
    }

    #[test]
    fn implausible_eta_is_dropped() {
        for raw in ["0", "-5", "null", "\"42\""] {
            let line = format!(r#"{{"event": "progress", "eta_s": {raw}}}"#);
            match parse_event(&line) {
                Some(BridgeEvent::Progress { eta_s, .. }) => assert!(eta_s.is_none(), "{raw}"),
                other => panic!("неожиданное событие: {other:?}"),
            }
        }
    }

    #[test]
    fn result_and_error_events_are_parsed() {
        match parse_event(r#"{"event": "result", "ok": true, "result": {"fps": 48.8}}"#) {
            Some(BridgeEvent::Result(value)) => {
                assert_eq!(value.get("fps").and_then(Value::as_f64), Some(48.8));
            }
            other => panic!("неожиданное событие: {other:?}"),
        }
        match parse_event(r#"{"event": "error", "message": "PermissionError: denied"}"#) {
            Some(BridgeEvent::Error { message, traceback, tail }) => {
                assert!(message.contains("PermissionError"));
                // Старое событие без диагностики не должно ломать разбор.
                assert!(traceback.is_empty());
                assert!(tail.is_empty());
            }
            other => panic!("неожиданное событие: {other:?}"),
        }
    }

    #[test]
    fn error_event_keeps_traceback_and_tail_for_the_job_log() {
        let line = json!({
            "event": "error",
            "message": "RuntimeError: MPS backend out of memory",
            "traceback": "Traceback (most recent call last):\n  File \"jobs.py\", line 300",
            "log": ["Ultralytics 8.3.0", "MPS out of memory"],
        })
        .to_string();
        match parse_event(&line) {
            Some(BridgeEvent::Error {
                message,
                traceback,
                tail,
            }) => {
                assert_eq!(message, "RuntimeError: MPS backend out of memory");
                assert!(traceback.contains("jobs.py"));
                assert_eq!(tail, vec!["Ultralytics 8.3.0", "MPS out of memory"]);
            }
            other => panic!("неожиданное событие: {other:?}"),
        }
    }

    #[test]
    fn job_log_path_is_attached_to_the_request() {
        let mut request = build_request(
            Action::Fps,
            "yolov8n",
            &Settings::default(),
            None,
            Some("/frames"),
        );
        attach_log(&mut request, Path::new("/tmp/logs/jobs/job.bridge.log"));
        assert_eq!(
            request.get("log").and_then(Value::as_str),
            Some("/tmp/logs/jobs/job.bridge.log")
        );
    }

    #[test]
    fn foreign_lines_are_ignored() {
        assert!(parse_event("").is_none());
        assert!(parse_event("Traceback (most recent call last):").is_none());
        assert!(parse_event(r#"{"event": "unknown"}"#).is_none());
        assert!(parse_event(r#"{"no_event": true}"#).is_none());
    }

    #[test]
    fn train_request_uses_common_settings() {
        let settings = Settings {
            epochs: 7,
            image_size: 960,
            batch: 3,
            train_device: "cuda:0".into(),
            ..Settings::default()
        };
        let request = build_request(Action::Train, "yolo26n", &settings, Some("data.yaml"), None);
        assert_eq!(request["action"], json!("train"));
        assert_eq!(request["model_id"], json!("yolo26n"));
        assert_eq!(request["config"]["epochs"], json!(7));
        assert_eq!(request["config"]["image_size"], json!(960));
        assert_eq!(request["config"]["batch"], json!(3));
        assert_eq!(request["config"]["device"], json!("cuda:0"));
        assert_eq!(request["config"]["dataset"], json!("data.yaml"));
    }

    #[test]
    fn fps_request_uses_measurement_settings() {
        let settings = Settings {
            fps_duration: 30,
            fps_warmup: 20,
            fps_device: "cpu".into(),
            ..Settings::default()
        };
        let request = build_request(Action::Fps, "yolov8n", &settings, None, Some("val.txt"));
        assert_eq!(request["action"], json!("fps"));
        assert_eq!(request["config"]["duration_s"], json!(30));
        assert_eq!(request["config"]["warmup_frames"], json!(20));
        assert_eq!(request["config"]["images"], json!("val.txt"));
        assert_eq!(request["config"]["device"], json!("cpu"));
    }

    #[test]
    fn predict_request_uses_the_minimum_threshold() {
        let settings = Settings {
            inference_image: Some("frame.jpg".into()),
            predict_device: "cuda:0".into(),
            predict_conf: 35,
            ..Settings::default()
        };
        let request = build_request(Action::Predict, "yolov8n", &settings, None, None);
        assert_eq!(request["action"], json!("predict"));
        assert_eq!(request["model_id"], json!("yolov8n"));
        assert_eq!(request["config"]["image"], json!("frame.jpg"));
        assert_eq!(request["config"]["conf"], json!(PREDICT_MIN_CONF));
        assert_eq!(request["config"]["device"], json!("cuda:0"));
    }

    #[test]
    fn predict_request_respects_the_model_device() {
        let mut settings = Settings {
            inference_image: Some("frame.jpg".into()),
            predict_device: "cpu".into(),
            ..Settings::default()
        };
        settings.set_model_device("yolov8n", "cuda:0".into());
        let own = build_request(Action::Predict, "yolov8n", &settings, None, None);
        assert_eq!(own["config"]["device"], json!("cuda:0"));
        let other = build_request(Action::Predict, "yolo26n", &settings, None, None);
        assert_eq!(
            other["config"]["device"],
            json!("cpu"),
            "другая модель наследует общий выбор"
        );
    }

    #[test]
    fn pipeline_prediction_request_uses_the_minimum_threshold() {
        let request = prediction_request("yolov8n", "frame.jpg", "mps");
        assert_eq!(request["action"], json!("predict"));
        assert_eq!(request["model_id"], json!("yolov8n"));
        assert_eq!(request["config"]["image"], json!("frame.jpg"));
        assert_eq!(request["config"]["conf"], json!(PREDICT_MIN_CONF));
        assert_eq!(request["config"]["device"], json!("mps"));
    }

    #[test]
    fn device_catalog_is_parsed_from_bridge_output() {
        let catalog = parse_device_catalog(
            r#"{"devices": [{"id": "cpu", "name": "CPU", "kind": "cpu"}],
                "cuda": false, "error": "torch not installed"}"#,
        )
        .expect("каталог устройств");
        assert_eq!(catalog.devices.len(), 1);
        assert_eq!(catalog.devices[0].id, "cpu");
        assert!(!catalog.cuda);
        assert_eq!(catalog.error.as_deref(), Some("torch not installed"));

        assert!(parse_device_catalog("not json").is_err());
    }

    #[test]
    fn environment_paths_are_absolute_by_default() {
        let script = bridge_script();
        assert!(script.is_absolute());
        assert!(script.ends_with("main.py"));
        assert!(repo_root().is_absolute());
    }

    #[test]
    fn rfdetr_segment_warns_about_image_size_divisibility() {
        let discovery: Discovery = serde_json::from_value(json!({
            "root": "/tmp",
            "python": "python",
            "dataset": "/tmp/data.yaml",
            "models": [
                {"id": "rf-detr-seg-s", "backend": "rfdetr", "task": "segment", "trainable": true},
                {"id": "yolov8n", "backend": "ultralytics", "task": "detect", "trainable": true}
            ]
        }))
        .expect("discovery");
        let mut settings = Settings::default();
        settings.selected_models = vec!["rf-detr-seg-s".into()];
        settings.image_size = 640;
        let warnings = environment_warnings(&discovery, &settings);
        assert!(
            warnings.iter().any(|warning| warning.contains("не кратен 24")),
            "ожидалось предупреждение о размере: {warnings:?}"
        );

        settings.image_size = 384;
        let warnings = environment_warnings(&discovery, &settings);
        assert!(!warnings.iter().any(|warning| warning.contains("не кратен 24")));

        settings.image_size = 640;
        settings.selected_models = vec!["yolov8n".into()];
        let warnings = environment_warnings(&discovery, &settings);
        assert!(!warnings.iter().any(|warning| warning.contains("не кратен 24")));
    }

}

