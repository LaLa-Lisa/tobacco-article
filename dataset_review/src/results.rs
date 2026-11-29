//! Result keys, cached overlays, and the SAM 3 Python worker client.
//!
//! The UI displays an overlay PNG that corresponds to one image and one method
//! signature. Overlays are cached under `state/masks` and are never loaded from
//! the network. SAM 3 runs in a separate Python process so the GPU and the
//! model checkpoint stay out of the Rust binary.

use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use futures::channel::oneshot;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::dataset::{DetectionMethod, MethodKind};

pub const DEFAULT_CONFIDENCE: f64 = 0.7;

/// Directory with cached result overlays.
pub fn default_masks_dir() -> PathBuf {
    if let Some(value) = setting("--masks", "DATASET_REVIEW_MASKS") {
        return PathBuf::from(value);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("state")
        .join("masks")
}

/// Python interpreter that has `torch`, `sam3` and `Pillow` installed.
pub fn default_python() -> PathBuf {
    if let Some(value) = setting("--python", "DATASET_REVIEW_PYTHON") {
        return PathBuf::from(value);
    }
    let candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.venv/Scripts/python.exe");
    if candidate.is_file() {
        return candidate;
    }
    PathBuf::from("python")
}

pub fn default_checkpoint() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../weights/original/sam3.pt")
}

pub fn worker_script() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("python/sam3_worker.py")
}

pub fn worker_log_path(masks_dir: &Path) -> PathBuf {
    masks_dir
        .parent()
        .unwrap_or(masks_dir)
        .join("sam3_worker.log")
}

pub fn overlay_path(masks_dir: &Path, key: &str) -> PathBuf {
    masks_dir.join(format!("{key}.png"))
}

pub fn metadata_path(masks_dir: &Path, key: &str) -> PathBuf {
    masks_dir.join(format!("{key}.json"))
}

/// Last path component plus size and modification time, used to invalidate
/// cached results when the checkpoint changes.
pub fn file_stamp(path: &Path) -> String {
    let metadata = fs::metadata(path).ok();
    let length = metadata
        .as_ref()
        .map(|metadata| metadata.len())
        .unwrap_or(0);
    let modified = metadata
        .and_then(|metadata| metadata.modified().ok())
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    format!("{}|{length}|{modified}", path.display())
}

/// Canonical description of everything that changes a method's output.
pub fn method_signature(
    method: &DetectionMethod,
    confidence: f64,
    checkpoint_stamp: &str,
) -> String {
    let mut parts = vec![format!("kind={}", method.kind.id())];
    match method.kind {
        MethodKind::Prompt => parts.push(format!(
            "prompt={}",
            method.prompt.as_deref().unwrap_or("").trim()
        )),
        MethodKind::ReferenceBox => {
            for sample in method
                .samples
                .iter()
                .filter(|sample| sample.box_xywh.is_some())
            {
                let Some(box_xywh) = sample.box_xywh else {
                    continue;
                };
                let box_text = format!(
                    "{:.6},{:.6},{:.6},{:.6}",
                    box_xywh[0], box_xywh[1], box_xywh[2], box_xywh[3]
                );
                parts.push(format!(
                    "sample={}:{}x{}:{}",
                    sample.image, sample.image_size[0], sample.image_size[1], box_text
                ));
            }
        }
    }
    parts.push(format!("confidence={confidence:.4}"));
    parts.push(format!("checkpoint={checkpoint_stamp}"));
    parts.join("|")
}

/// Stable cache key for one image and one method signature.
pub fn result_key(signature: &str, image_name: &str) -> String {
    let payload = format!("{signature}\n{image_name}");
    format!("{:016x}", fnv1a(payload.as_bytes()))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

fn setting(flag: &str, environment: &str) -> Option<String> {
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        if argument == flag {
            return arguments.next();
        }
        if let Some(value) = argument.strip_prefix(&format!("{flag}=")) {
            return Some(value.to_string());
        }
    }
    std::env::var(environment)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

/// Metadata stored next to an overlay so counts survive a restart.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ResultMetadata {
    #[serde(default)]
    pub instances: Option<usize>,
    #[serde(default)]
    pub score: Option<f64>,
}

pub fn read_metadata(masks_dir: &Path, key: &str) -> Option<ResultMetadata> {
    let raw = fs::read_to_string(metadata_path(masks_dir, key)).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn write_metadata(
    masks_dir: &Path,
    key: &str,
    metadata: &ResultMetadata,
) -> Result<(), String> {
    fs::create_dir_all(masks_dir)
        .map_err(|error| format!("Не удалось создать {}: {error}", masks_dir.display()))?;
    let bytes = serde_json::to_vec_pretty(metadata)
        .map_err(|error| format!("Не удалось сериализовать метаданные результата: {error}"))?;
    fs::write(metadata_path(masks_dir, key), bytes)
        .map_err(|error| format!("Не удалось записать метаданные результата: {error}"))
}

/// Sibling `semantic_masks` directory for the migrated dataset.
pub fn semantic_mask_path(dataset_dir: &Path, image_name: &str) -> Option<PathBuf> {
    let parent = dataset_dir.parent()?;
    let directory = parent.join("semantic_masks");
    let path = directory.join(image_name);
    path.is_file().then_some(path)
}

/// Paint the dataset's three-class mask over a photograph.
///
/// Class 1 is tobacco, class 2 is weed; the background stays untouched.
pub fn write_original_overlay(
    image_path: &Path,
    mask_path: &Path,
    output_path: &Path,
) -> Result<(), String> {
    let image = image::open(image_path)
        .map_err(|error| format!("Не удалось открыть {}: {error}", image_path.display()))?
        .to_rgb8();
    let mask = image::open(mask_path)
        .map_err(|error| format!("Не удалось открыть {}: {error}", mask_path.display()))?
        .to_luma8();
    if image.dimensions() != mask.dimensions() {
        return Err(format!(
            "Размер исходной маски {} не совпадает с фотографией {}",
            mask_path.display(),
            image_path.display()
        ));
    }

    let mut overlay = image::RgbaImage::new(image.width(), image.height());
    for (x, y, pixel) in image.enumerate_pixels() {
        let class = mask.get_pixel(x, y)[0];
        let (color, alpha) = match class {
            1 => ([61.0, 220.0, 132.0], 0.38),
            2 => ([96.0, 140.0, 255.0], 0.22),
            _ => ([0.0, 0.0, 0.0], 0.0),
        };
        let rgb = if alpha > 0.0 {
            blend(pixel.0, color, alpha)
        } else {
            pixel.0
        };
        overlay.put_pixel(x, y, image::Rgba([rgb[0], rgb[1], rgb[2], 255]));
    }

    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Не удалось создать {}: {error}", parent.display()))?;
    }
    overlay
        .save(output_path)
        .map_err(|error| format!("Не удалось записать {}: {error}", output_path.display()))
}

fn blend(pixel: [u8; 3], color: [f32; 3], alpha: f32) -> [u8; 3] {
    let mut output = [0_u8; 3];
    for channel in 0..3 {
        output[channel] = (f32::from(pixel[channel]) * (1.0 - alpha) + color[channel] * alpha)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
    output
}

struct WorkerRequest {
    payload: Value,
    reply: oneshot::Sender<WorkerResponse>,
}

/// One response from the Python worker. `instance` and `score` are optional
/// because failures and error paths do not produce a mask.
#[derive(Clone, Debug)]
pub struct WorkerResponse {
    pub ok: bool,
    pub output: Option<PathBuf>,
    pub instances: Option<usize>,
    pub score: Option<f64>,
    pub error: Option<String>,
}

/// Handle to the single long-lived SAM 3 worker thread and Python process.
pub struct Sam3Worker {
    requests: Sender<WorkerRequest>,
    alive: Arc<AtomicBool>,
}

impl Sam3Worker {
    pub fn start(python: PathBuf, script: PathBuf, log_path: PathBuf) -> Result<Self, String> {
        if !script.is_file() {
            return Err(format!(
                "Не найден скрипт SAM 3 worker: {}",
                script.display()
            ));
        }
        let (requests, receiver) = mpsc::channel();
        let alive = Arc::new(AtomicBool::new(true));
        let thread_alive = alive.clone();
        let thread_log_path = log_path.clone();
        thread::Builder::new()
            .name("sam3-worker".to_string())
            .spawn(move || {
                run_worker(python, script, thread_log_path, receiver);
                thread_alive.store(false, Ordering::SeqCst);
            })
            .map_err(|error| format!("Не удалось запустить поток SAM 3: {error}"))?;
        Ok(Self { requests, alive })
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    pub fn request(&self, payload: Value) -> oneshot::Receiver<WorkerResponse> {
        let (reply, receiver) = oneshot::channel();
        let _ = self.requests.send(WorkerRequest { payload, reply });
        receiver
    }
}

fn run_worker(
    python: PathBuf,
    script: PathBuf,
    log_path: PathBuf,
    requests: Receiver<WorkerRequest>,
) {
    let stderr = match fs::File::create(&log_path) {
        Ok(file) => Stdio::from(file),
        Err(_) => Stdio::null(),
    };
    let mut command = Command::new(&python);
    command
        .arg("-u")
        .arg(&script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(stderr);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            let message = format!("Не удалось запустить Python {}: {error}", python.display());
            for request in requests {
                let _ = request.reply.send(worker_failure(&message, &log_path));
            }
            return;
        }
    };

    let Some(stdin) = child.stdin.take() else {
        let message = "Python worker не отдал stdin";
        for request in requests {
            let _ = request.reply.send(worker_failure(message, &log_path));
        }
        let _ = child.kill();
        return;
    };
    let Some(stdout) = child.stdout.take() else {
        let message = "Python worker не отдал stdout";
        for request in requests {
            let _ = request.reply.send(worker_failure(message, &log_path));
        }
        let _ = child.kill();
        return;
    };
    let mut writer = BufWriter::new(stdin);
    let mut reader = BufReader::new(stdout);

    for request in requests {
        let line = match serde_json::to_string(&request.payload) {
            Ok(line) => line,
            Err(error) => {
                let _ = request.reply.send(worker_failure(
                    &format!("Не удалось сериализовать запрос SAM 3: {error}"),
                    &log_path,
                ));
                continue;
            }
        };
        if writeln!(writer, "{line}")
            .and_then(|_| writer.flush())
            .is_err()
        {
            let _ = request.reply.send(worker_failure(
                "SAM 3 worker закрыл входной поток",
                &log_path,
            ));
            break;
        }

        let response = loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => {
                    break worker_failure(
                        "SAM 3 worker завершился, не вернув результат",
                        &log_path,
                    );
                }
                Ok(_) => {}
                Err(error) => {
                    break worker_failure(
                        &format!("Не удалось прочитать ответ SAM 3: {error}"),
                        &log_path,
                    );
                }
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            // Status events do not carry an id; only protocol responses do.
            if value.get("id").is_none() {
                continue;
            }
            break worker_response(value);
        };
        let _ = request.reply.send(response);
    }

    let _ = child.kill();
    let _ = child.wait();
}

fn worker_response(value: Value) -> WorkerResponse {
    WorkerResponse {
        ok: value.get("ok").and_then(Value::as_bool).unwrap_or(false),
        output: value
            .get("output")
            .and_then(Value::as_str)
            .map(PathBuf::from),
        instances: value
            .get("instances")
            .and_then(Value::as_u64)
            .map(|count| count as usize),
        score: value.get("score").and_then(Value::as_f64),
        error: value
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_owned),
    }
}

fn worker_failure(message: &str, log_path: &Path) -> WorkerResponse {
    let tail = log_tail(log_path);
    let error = if tail.is_empty() {
        format!("{message}. Лог: {}", log_path.display())
    } else {
        format!("{message}. Лог: {}\n{tail}", log_path.display())
    };
    WorkerResponse {
        ok: false,
        output: None,
        instances: None,
        score: None,
        error: Some(error),
    }
}

fn log_tail(path: &Path) -> String {
    let Ok(raw) = fs::read_to_string(path) else {
        return String::new();
    };
    let lines: Vec<&str> = raw.lines().rev().take(6).collect();
    lines
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::ReferenceSample;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "dataset_review_results_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn prompt_method(prompt: &str) -> DetectionMethod {
        DetectionMethod {
            id: "text".to_string(),
            name: prompt.to_string(),
            kind: MethodKind::Prompt,
            prompt: Some(prompt.to_string()),
            samples: Vec::new(),
        }
    }

    #[test]
    fn result_keys_are_stable_and_signature_sensitive() {
        let prompt = prompt_method("tobacco plant");
        let first = method_signature(&prompt, 0.7, "checkpoint|1|2");
        let second = method_signature(&prompt, 0.7, "checkpoint|1|2");
        assert_eq!(first, second);
        assert_eq!(
            result_key(&first, "image_000001.png"),
            result_key(&second, "image_000001.png")
        );

        let other = method_signature(&prompt_method("leaf"), 0.7, "checkpoint|1|2");
        assert_ne!(first, other);
        assert_ne!(
            result_key(&first, "image_000001.png"),
            result_key(&other, "image_000001.png")
        );
        assert_ne!(
            result_key(&first, "image_000001.png"),
            result_key(&first, "image_000002.png")
        );
    }

    #[test]
    fn reference_signature_tracks_boxes() {
        let mut method = DetectionMethod {
            id: "reference_box".to_string(),
            name: "Reference box".to_string(),
            kind: MethodKind::ReferenceBox,
            prompt: None,
            samples: vec![ReferenceSample {
                image: "image_000001.png".to_string(),
                image_size: [480, 352],
                box_xywh: Some([0.2, 0.3, 0.4, 0.5]),
            }],
        };
        let first = method_signature(&method, 0.7, "checkpoint|1|2");
        method.samples.push(ReferenceSample {
            image: "image_000002.png".to_string(),
            image_size: [480, 352],
            box_xywh: None,
        });
        assert_eq!(
            method_signature(&method, 0.7, "checkpoint|1|2"),
            first,
            "an unboxed sample does not change the result"
        );
        method.samples[0].box_xywh = Some([0.2, 0.3, 0.4, 0.6]);
        let second = method_signature(&method, 0.7, "checkpoint|1|2");
        assert_ne!(first, second);
    }

    #[test]
    fn original_overlay_tints_tobacco_and_weed() {
        let dir = temp_dir("overlay");
        let image_path = dir.join("image.png");
        let mask_path = dir.join("mask.png");
        let output_path = dir.join("overlay.png");

        let image = image::RgbImage::from_pixel(2, 1, image::Rgb([100, 100, 100]));
        image.save(&image_path).unwrap();
        let mask = image::GrayImage::from_raw(2, 1, vec![1, 2]).unwrap();
        mask.save(&mask_path).unwrap();

        write_original_overlay(&image_path, &mask_path, &output_path).unwrap();
        let overlay = image::open(&output_path).unwrap().to_rgb8();
        let tobacco = overlay.get_pixel(0, 0).0;
        let weed = overlay.get_pixel(1, 0).0;
        assert!(tobacco[1] > tobacco[0], "tobacco is tinted green");
        assert!(weed[2] > weed[0], "weed is tinted blue");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn metadata_roundtrip() {
        let dir = temp_dir("metadata");
        let metadata = ResultMetadata {
            instances: Some(3),
            score: Some(0.91),
        };
        write_metadata(&dir, "abc", &metadata).unwrap();
        let loaded = read_metadata(&dir, "abc").unwrap();
        assert_eq!(loaded.instances, Some(3));
        assert_eq!(loaded.score, Some(0.91));
        fs::remove_dir_all(&dir).unwrap();
    }
}
