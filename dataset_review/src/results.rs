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
use crate::i18n::tr;

pub const DEFAULT_CONFIDENCE: f64 = 0.7;

/// Version of the overlay look itself. Bump it whenever mask colours or baked
/// annotations change so old PNGs are never reused with the previous style.
pub const OVERLAY_RENDER_VERSION: u32 = 3;

/// How much of the image one tobacco component must cover to get a box.
const MIN_COMPONENT_FRACTION: f64 = 0.001;
/// Upper bound on boxes drawn for a dataset mask.
const MAX_ORIGINAL_BOXES: usize = 8;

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

/// Binary/class mask that belongs to a result overlay. The dataset baseline
/// stores class ids (1 tobacco, 2 weed); SAM 3 results store a binary tobacco
/// mask. The mask is the editable source of truth, the PNG overlay is only for
/// display.
pub fn mask_path(masks_dir: &Path, key: &str) -> PathBuf {
    masks_dir.join(format!("{key}.mask.png"))
}

/// Which mask classes an overlay shows. For the dataset baseline the user can
/// hide tobacco, weed, or both from the page-1 toolbar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisibleClasses {
    pub tobacco: bool,
    pub weed: bool,
}

impl Default for VisibleClasses {
    fn default() -> Self {
        Self {
            tobacco: true,
            weed: true,
        }
    }
}

impl VisibleClasses {
    pub fn tag(self) -> String {
        format!(
            "t{}w{}",
            u8::from(self.tobacco),
            u8::from(self.weed)
        )
    }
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
    parts.push(format!("render={OVERLAY_RENDER_VERSION}"));
    parts.join("|")
}

/// Signature of the dataset baseline overlay, which has no detection method.
///
/// The visible classes are part of the signature: hiding tobacco or weed must
/// not reuse the overlay of the previous class selection.
pub fn original_signature(dataset_key: &str, visible: VisibleClasses) -> String {
    format!(
        "original|dataset={dataset_key}|visible={}|render={OVERLAY_RENDER_VERSION}",
        visible.tag()
    )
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

/// One detected tobacco instance: a normalized box and the detector score that
/// produced it. Dataset-mask components have no score.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct InstanceBox {
    #[serde(default)]
    pub box_xywh: [f32; 4],
    #[serde(default)]
    pub score: Option<f64>,
}

/// Metadata stored next to an overlay so counts and boxes survive a restart.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ResultMetadata {
    #[serde(default)]
    pub instances: Option<usize>,
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub image_size: Option<[u32; 2]>,
    #[serde(default)]
    pub boxes: Vec<InstanceBox>,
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
        .map_err(|error| tr!("Не удалось создать {}: {error}", "Could not create {}: {error}", masks_dir.display()))?;
    let bytes = serde_json::to_vec_pretty(metadata)
        .map_err(|error| tr!("Не удалось сериализовать метаданные результата: {error}", "Could not serialize the result metadata: {error}"))?;
    fs::write(metadata_path(masks_dir, key), bytes)
        .map_err(|error| tr!("Не удалось записать метаданные результата: {error}", "Could not write the result metadata: {error}"))
}

/// Sibling `semantic_masks` directory for the migrated dataset.
pub fn semantic_mask_path(dataset_dir: &Path, image_name: &str) -> Option<PathBuf> {
    let parent = dataset_dir.parent()?;
    let directory = parent.join("semantic_masks");
    let path = directory.join(image_name);
    path.is_file().then_some(path)
}

/// Result of painting the dataset mask: its size and one box per tobacco blob.
#[derive(Clone, Debug, Default)]
pub struct OriginalOverlay {
    pub image_size: [u32; 2],
    pub boxes: Vec<InstanceBox>,
}

/// Paint the dataset's three-class mask over a photograph.
///
/// Class 1 is tobacco, class 2 is weed; the background stays untouched. The
/// tobacco colour is the same orange as the SAM 3 overlay, and every tobacco
/// component gets a bounding box so both kinds of result are comparable.
/// `visible` lets the page-1 toolbar hide one or both classes.
pub fn write_original_overlay(
    image_path: &Path,
    mask_path: &Path,
    output_path: &Path,
    visible: VisibleClasses,
) -> Result<OriginalOverlay, String> {
    let image = image::open(image_path)
        .map_err(|error| tr!("Не удалось открыть {}: {error}", "Could not open {}: {error}", image_path.display()))?
        .to_rgb8();
    let mask = image::open(mask_path)
        .map_err(|error| tr!("Не удалось открыть {}: {error}", "Could not open {}: {error}", mask_path.display()))?
        .to_luma8();

    let image_size = write_class_overlay(&image, &mask, output_path, visible)?;

    Ok(OriginalOverlay {
        image_size,
        boxes: tobacco_boxes(&mask),
    })
}

/// Blend the visible classes of a class mask over an already decoded image.
///
/// Shared by the dataset baseline, the manual mask editor and the dataset
/// export, so all three show the same colours for the same classes.
pub fn write_class_overlay(
    image: &image::RgbImage,
    mask: &image::GrayImage,
    output_path: &Path,
    visible: VisibleClasses,
) -> Result<[u32; 2], String> {
    if image.dimensions() != mask.dimensions() {
        return Err(tr!(
            "Размер маски {}x{} не совпадает с фотографией {}x{}",
            "Mask size {}x{} does not match the photograph {}x{}",
            mask.width(),
            mask.height(),
            image.width(),
            image.height()
        ));
    }

    let mut overlay = image::RgbImage::new(image.width(), image.height());
    for (x, y, pixel) in image.enumerate_pixels() {
        let class = mask.get_pixel(x, y)[0];
        let (color, alpha) = match class {
            1 if visible.tobacco => ([255.0, 128.0, 26.0], 0.5),
            2 if visible.weed => ([72.0, 122.0, 255.0], 0.28),
            _ => ([0.0, 0.0, 0.0], 0.0),
        };
        let rgb = if alpha > 0.0 {
            blend(pixel.0, color, alpha)
        } else {
            pixel.0
        };
        overlay.put_pixel(x, y, image::Rgb(rgb));
    }

    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| tr!("Не удалось создать {}: {error}", "Could not create {}: {error}", parent.display()))?;
    }
    overlay
        .save(output_path)
        .map_err(|error| tr!("Не удалось записать {}: {error}", "Could not write {}: {error}", output_path.display()))?;

    Ok([image.width(), image.height()])
}

/// Read a class mask (0 background, 1 tobacco, 2 weed) from disk.
pub fn read_class_mask(path: &Path) -> Result<image::GrayImage, String> {
    image::open(path)
        .map(|image| image.to_luma8())
        .map_err(|error| tr!("Не удалось открыть маску {}: {error}", "Could not open the mask {}: {error}", path.display()))
}

/// Keep only one class of a class mask as a 0/255 binary mask.
pub fn class_binary(mask: &image::GrayImage, class: u8) -> image::GrayImage {
    image::GrayImage::from_fn(mask.width(), mask.height(), |x, y| {
        if mask.get_pixel(x, y)[0] == class {
            image::Luma([255])
        } else {
            image::Luma([0])
        }
    })
}

/// Turn any grayscale mask into a 0/255 binary mask.
pub fn threshold_binary(mask: &image::GrayImage, threshold: u8) -> image::GrayImage {
    image::GrayImage::from_fn(mask.width(), mask.height(), |x, y| {
        if mask.get_pixel(x, y)[0] > threshold {
            image::Luma([255])
        } else {
            image::Luma([0])
        }
    })
}

/// Turn a 0/255 binary mask into a class mask with ids 0 and `class`.
pub fn binary_to_class(mask: &image::GrayImage, class: u8) -> image::GrayImage {
    image::GrayImage::from_fn(mask.width(), mask.height(), |x, y| {
        if mask.get_pixel(x, y)[0] > 127 {
            image::Luma([class])
        } else {
            image::Luma([0])
        }
    })
}

/// Bounding boxes of the tobacco components of a dataset mask.
///
/// Components are 4-connected, sorted by area and truncated so a fragmented
/// mask cannot bury the photograph under a wall of boxes.
pub fn tobacco_boxes(mask: &image::GrayImage) -> Vec<InstanceBox> {
    let (width, height) = mask.dimensions();
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let stride = width as usize;
    let total = stride * height as usize;
    let min_area = ((total as f64 * MIN_COMPONENT_FRACTION).round() as usize).max(64);
    let mut visited = vec![false; total];
    let mut found: Vec<(usize, [u32; 4])> = Vec::new();

    for start_y in 0..height {
        for start_x in 0..width {
            let start = start_y as usize * stride + start_x as usize;
            if visited[start] || mask.get_pixel(start_x, start_y)[0] != 1 {
                continue;
            }
            let mut stack = vec![(start_x, start_y)];
            visited[start] = true;
            let (mut min_x, mut max_x) = (start_x, start_x);
            let (mut min_y, mut max_y) = (start_y, start_y);
            let mut area = 0_usize;
            while let Some((x, y)) = stack.pop() {
                area += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                let mut push = |nx: u32, ny: u32, stack: &mut Vec<(u32, u32)>| {
                    let index = ny as usize * stride + nx as usize;
                    if !visited[index] && mask.get_pixel(nx, ny)[0] == 1 {
                        visited[index] = true;
                        stack.push((nx, ny));
                    }
                };
                if x > 0 {
                    push(x - 1, y, &mut stack);
                }
                if x + 1 < width {
                    push(x + 1, y, &mut stack);
                }
                if y > 0 {
                    push(x, y - 1, &mut stack);
                }
                if y + 1 < height {
                    push(x, y + 1, &mut stack);
                }
            }
            if area >= min_area {
                found.push((area, [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1]));
            }
        }
    }

    found.sort_by_key(|item| std::cmp::Reverse(item.0));
    found.truncate(MAX_ORIGINAL_BOXES);
    found
        .into_iter()
        .map(|(_, [x, y, box_width, box_height])| InstanceBox {
            box_xywh: [
                x as f32 / width as f32,
                y as f32 / height as f32,
                box_width as f32 / width as f32,
                box_height as f32 / height as f32,
            ],
            score: None,
        })
        .collect()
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
    /// Binary tobacco mask written next to the overlay; the mask editor needs
    /// pixels, not the tinted PNG.
    pub mask: Option<PathBuf>,
    pub instances: Option<usize>,
    pub score: Option<f64>,
    pub image_size: Option<[u32; 2]>,
    pub boxes: Vec<InstanceBox>,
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
            return Err(tr!(
                "Не найден скрипт SAM 3 worker: {}",
                "SAM 3 worker script not found: {}",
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
            .map_err(|error| tr!("Не удалось запустить поток SAM 3: {error}", "Could not start the SAM 3 thread: {error}"))?;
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
            let message = tr!("Не удалось запустить Python {}: {error}", "Could not start Python {}: {error}", python.display());
            for request in requests {
                let _ = request.reply.send(worker_failure(&message, &log_path));
            }
            return;
        }
    };

    let Some(stdin) = child.stdin.take() else {
        let message = crate::i18n::t("Python worker не отдал stdin", "Python worker did not provide stdin");
        for request in requests {
            let _ = request.reply.send(worker_failure(message, &log_path));
        }
        let _ = child.kill();
        return;
    };
    let Some(stdout) = child.stdout.take() else {
        let message = crate::i18n::t("Python worker не отдал stdout", "Python worker did not provide stdout");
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
                    &tr!("Не удалось сериализовать запрос SAM 3: {error}", "Could not serialize the SAM 3 request: {error}"),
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
                crate::i18n::t(
                    "SAM 3 worker закрыл входной поток",
                    "SAM 3 worker closed the input stream",
                ),
                &log_path,
            ));
            break;
        }

        let response = loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => {
                    break worker_failure(
                        crate::i18n::t(
                            "SAM 3 worker завершился, не вернув результат",
                            "SAM 3 worker exited without returning a result",
                        ),
                        &log_path,
                    );
                }
                Ok(_) => {}
                Err(error) => {
                    break worker_failure(
                        &tr!("Не удалось прочитать ответ SAM 3: {error}", "Could not read the SAM 3 response: {error}"),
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
        mask: value
            .get("mask")
            .and_then(Value::as_str)
            .map(PathBuf::from),
        instances: value
            .get("instances")
            .and_then(Value::as_u64)
            .map(|count| count as usize),
        score: value.get("score").and_then(Value::as_f64),
        image_size: match (
            value.get("width").and_then(Value::as_u64),
            value.get("height").and_then(Value::as_u64),
        ) {
            (Some(width), Some(height)) => Some([width as u32, height as u32]),
            _ => None,
        },
        boxes: value
            .get("boxes")
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(instance_box).collect())
            .unwrap_or_default(),
        error: value
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_owned),
    }
}

fn instance_box(value: &Value) -> Option<InstanceBox> {
    let array = value.get("box_xywh")?.as_array()?;
    if array.len() != 4 {
        return None;
    }
    let mut box_xywh = [0.0_f32; 4];
    for (slot, item) in box_xywh.iter_mut().zip(array) {
        let number = item.as_f64()?;
        if !number.is_finite() {
            return None;
        }
        *slot = number as f32;
    }
    Some(InstanceBox {
        box_xywh,
        score: value.get("score").and_then(Value::as_f64),
    })
}

fn worker_failure(message: &str, log_path: &Path) -> WorkerResponse {
    let tail = log_tail(log_path);
    let error = if tail.is_empty() {
        tr!("{message}. Лог: {}", "{message}. Log: {}", log_path.display())
    } else {
        tr!(
            "{message}. Лог: {}\n{tail}",
            "{message}. Log: {}\n{tail}",
            log_path.display()
        )
    };
    WorkerResponse {
        ok: false,
        output: None,
        mask: None,
        instances: None,
        score: None,
        image_size: None,
        boxes: Vec::new(),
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
    fn original_overlay_tints_tobacco_orange_and_weed_blue() {
        let dir = temp_dir("overlay");
        let image_path = dir.join("image.png");
        let mask_path = dir.join("mask.png");
        let output_path = dir.join("overlay.png");

        let image = image::RgbImage::from_pixel(2, 1, image::Rgb([100, 100, 100]));
        image.save(&image_path).unwrap();
        let mask = image::GrayImage::from_raw(2, 1, vec![1, 2]).unwrap();
        mask.save(&mask_path).unwrap();

        let overlay = write_original_overlay(
            &image_path,
            &mask_path,
            &output_path,
            VisibleClasses::default(),
        )
        .unwrap();
        assert_eq!(overlay.image_size, [2, 1]);
        let tinted = image::open(&output_path).unwrap().to_rgb8();
        let tobacco = tinted.get_pixel(0, 0).0;
        let weed = tinted.get_pixel(1, 0).0;
        assert!(
            tobacco[0] > tobacco[1] && tobacco[1] > tobacco[2],
            "tobacco is tinted orange"
        );
        assert!(weed[2] > weed[0], "weed is tinted blue");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn original_overlay_hides_deselected_classes() {
        let dir = temp_dir("overlay_visibility");
        let image_path = dir.join("image.png");
        let mask_path = dir.join("mask.png");
        let output_path = dir.join("overlay.png");

        let image = image::RgbImage::from_pixel(2, 1, image::Rgb([100, 100, 100]));
        image.save(&image_path).unwrap();
        let mask = image::GrayImage::from_raw(2, 1, vec![1, 2]).unwrap();
        mask.save(&mask_path).unwrap();

        let visible = VisibleClasses {
            tobacco: false,
            weed: true,
        };
        write_original_overlay(&image_path, &mask_path, &output_path, visible).unwrap();
        let tinted = image::open(&output_path).unwrap().to_rgb8();
        assert_eq!(
            tinted.get_pixel(0, 0).0,
            [100, 100, 100],
            "tobacco is hidden"
        );
        assert!(tinted.get_pixel(1, 0).0[2] > tinted.get_pixel(1, 0).0[0]);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn original_signature_tracks_visible_classes() {
        let both = original_signature("dataset", VisibleClasses::default());
        let weed_only = original_signature(
            "dataset",
            VisibleClasses {
                tobacco: false,
                weed: true,
            },
        );
        let tobacco_only = original_signature(
            "dataset",
            VisibleClasses {
                tobacco: true,
                weed: false,
            },
        );
        assert_ne!(both, weed_only);
        assert_ne!(both, tobacco_only);
        assert_ne!(weed_only, tobacco_only);
        assert_ne!(
            result_key(&both, "image.png"),
            result_key(&weed_only, "image.png")
        );
    }

    #[test]
    fn class_binary_keeps_only_one_class() {
        let mask = image::GrayImage::from_raw(4, 1, vec![0, 1, 2, 1]).unwrap();
        let tobacco = class_binary(&mask, 1);
        assert_eq!(tobacco.as_raw(), &vec![0, 255, 0, 255]);
        let weed = class_binary(&mask, 2);
        assert_eq!(weed.as_raw(), &vec![0, 0, 255, 0]);
    }

    #[test]
    fn tobacco_boxes_follow_components_and_skip_specks() {
        let mut mask = image::GrayImage::from_pixel(40, 20, image::Luma([0]));
        // An 8x8 tobacco blob at (4, 6) plus a single stray pixel.
        for y in 6..14 {
            for x in 4..12 {
                mask.put_pixel(x, y, image::Luma([1]));
            }
        }
        mask.put_pixel(30, 2, image::Luma([1]));

        let boxes = tobacco_boxes(&mask);
        assert_eq!(boxes.len(), 1, "the 1-pixel speck is below the threshold");
        let [x, y, width, height] = boxes[0].box_xywh;
        assert!((x - 0.1).abs() < 1e-6);
        assert!((y - 0.3).abs() < 1e-6);
        assert!((width - 0.2).abs() < 1e-6);
        assert!((height - 0.4).abs() < 1e-6);
        assert_eq!(boxes[0].score, None);
    }

    #[test]
    fn metadata_roundtrip() {
        let dir = temp_dir("metadata");
        let metadata = ResultMetadata {
            instances: Some(3),
            score: Some(0.91),
            image_size: Some([480, 352]),
            boxes: vec![InstanceBox {
                box_xywh: [0.25, 0.5, 0.1, 0.2],
                score: Some(0.91),
            }],
        };
        write_metadata(&dir, "abc", &metadata).unwrap();
        let loaded = read_metadata(&dir, "abc").unwrap();
        assert_eq!(loaded.instances, Some(3));
        assert_eq!(loaded.score, Some(0.91));
        assert_eq!(loaded.image_size, Some([480, 352]));
        assert_eq!(loaded.boxes.len(), 1);
        assert_eq!(loaded.boxes[0].box_xywh, [0.25, 0.5, 0.1, 0.2]);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn worker_response_reads_boxes_and_image_size() {
        let value: Value = serde_json::from_str(
            r#"{
                "ok": true,
                "instances": 2,
                "score": 0.95,
                "width": 480,
                "height": 352,
                "boxes": [
                    {"box_xywh": [0.1, 0.2, 0.3, 0.4], "score": 0.95},
                    {"box_xywh": [0.5, 0.1, 0.2, 0.2]}
                ]
            }"#,
        )
        .unwrap();
        let response = worker_response(value);
        assert_eq!(response.image_size, Some([480, 352]));
        assert_eq!(response.boxes.len(), 2);
        assert_eq!(response.boxes[0].box_xywh, [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(response.boxes[0].score, Some(0.95));
        assert_eq!(response.boxes[1].score, None);
    }
}
