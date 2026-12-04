//! Dataset discovery, review state, and run conditions.
//!
//! This module deliberately has no GPUI types so the file-system and state
//! behaviour can be covered by ordinary unit tests.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::i18n::{self, Lang, tr};

const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp"];
const STORE_VERSION: u32 = 1;
const METHODS_VERSION: u32 = 1;

/// One photograph offered by the review feed.
#[derive(Clone, Debug)]
pub struct ImageItem {
    pub name: String,
    pub path: PathBuf,
}

/// A way in which tobacco was detected or segmented for a photograph.
#[derive(Clone, Copy, Debug)]
pub struct Variant {
    pub id: &'static str,
}

impl Variant {
    pub fn title(self) -> &'static str {
        match self.id {
            "reference_box" => i18n::t("Reference box", "Reference box"),
            "text" => i18n::t("Текстовый промпт", "Text prompt"),
            "original" => i18n::t("Исходная маска", "Original mask"),
            _ => self.id,
        }
    }

    pub fn hint(self) -> &'static str {
        match self.id {
            "reference_box" => i18n::t(
                "Один эталонный бокс с выбранной картинки",
                "One sample box from a selected image",
            ),
            "text" => i18n::t(
                "Tobacco задаётся текстом для SAM 3",
                "Tobacco is described by a text prompt for SAM 3",
            ),
            "original" => i18n::t(
                "Разметка исходного датасета без SAM 3",
                "Original dataset annotation without SAM 3",
            ),
            _ => self.id,
        }
    }
}

pub const VARIANTS: [Variant; 3] = [
    Variant { id: "reference_box" },
    Variant { id: "text" },
    Variant { id: "original" },
];

pub const FALLBACK_VARIANT_ID: &str = "original";

pub fn variant_by_id(id: &str) -> Variant {
    VARIANTS
        .iter()
        .copied()
        .find(|variant| variant.id == id)
        .or_else(|| {
            VARIANTS
                .iter()
                .copied()
                .find(|variant| variant.id == FALLBACK_VARIANT_ID)
        })
        .unwrap_or(VARIANTS[0])
}

/// The default detection variant for images that have no saved choice yet.
///
/// The current pseudo-label run records its prompt mode in `config.json`, so the
/// feed starts with that mode instead of hard-coding a guess. An environment
/// override exists for reviewing a different run.
pub fn default_variant_id() -> String {
    if let Some(value) =
        cli_value("--default-variant").or_else(|| env_value("DATASET_REVIEW_DEFAULT_VARIANT"))
    {
        return variant_by_id(value.trim()).id.to_string();
    }

    if let Some(mode) = run_config()
        .as_ref()
        .and_then(|value| value.get("tobacco_prompt_mode"))
        .and_then(|value| value.as_str())
    {
        return variant_by_id(mode).id.to_string();
    }

    FALLBACK_VARIANT_ID.to_string()
}

pub fn default_dataset_dir() -> PathBuf {
    if let Some(value) = cli_value("--images").or_else(|| env_value("DATASET_REVIEW_IMAGES")) {
        return PathBuf::from(value);
    }

    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../data/tobacco_migrated/images"),
        PathBuf::from("data/tobacco_migrated/images"),
    ];

    candidates
        .iter()
        .find(|candidate| candidate.is_dir())
        .cloned()
        .unwrap_or_else(|| candidates[0].clone())
}

pub fn default_state_path() -> PathBuf {
    if let Some(value) = cli_value("--state").or_else(|| env_value("DATASET_REVIEW_STATE")) {
        return PathBuf::from(value);
    }

    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("state")
        .join("reviews.json")
}

pub fn default_methods_path() -> PathBuf {
    if let Some(value) = cli_value("--methods").or_else(|| env_value("DATASET_REVIEW_METHODS")) {
        return PathBuf::from(value);
    }

    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("state")
        .join("methods.json")
}

pub fn run_config_path() -> PathBuf {
    if let Some(value) = cli_value("--config").or_else(|| env_value("DATASET_REVIEW_CONFIG")) {
        return PathBuf::from(value);
    }

    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../experiments/reproductions/tobacco-pseudolabels-1/config.json")
}

fn env_value(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

fn cli_value(flag: &str) -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == flag {
            return args.next();
        }
        if let Some(value) = arg.strip_prefix(&format!("{flag}=")) {
            return Some(value.to_string());
        }
    }
    None
}

fn run_config() -> Option<serde_json::Value> {
    let raw = read_text(&run_config_path())?;
    serde_json::from_str(&raw).ok()
}

/// Read a UTF-8 text file without a byte-order mark.
///
/// Editors on Windows sometimes write a BOM; serde rejects it if it is kept.
fn read_text(path: &Path) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|raw| raw.trim_start_matches('\u{feff}').to_string())
}

/// Read the run-level settings shown as read-only context on the second page.
#[derive(Clone, Debug)]
pub struct RunConditions {
    pub path: PathBuf,
    pub available: bool,
    pub prompt_mode: Option<String>,
    pub tobacco_prompt: Option<String>,
    pub confidence: Option<f64>,
    pub resolution: Option<u64>,
    pub weed_prompt: Option<String>,
    pub checkpoint: Option<String>,
    pub checkpoint_path: Option<String>,
}

impl RunConditions {
    pub fn load() -> Self {
        let path = run_config_path();
        let path = fs::canonicalize(&path).unwrap_or(path);
        let path = PathBuf::from(
            path.to_string_lossy()
                .trim_start_matches(r"\\?\")
                .to_string(),
        );
        let config =
            read_text(&path).and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok());

        let Some(config) = config else {
            return Self {
                path,
                available: false,
                prompt_mode: None,
                tobacco_prompt: None,
                confidence: None,
                resolution: None,
                weed_prompt: None,
                checkpoint: None,
                checkpoint_path: None,
            };
        };

        let checkpoint_path = config
            .get("checkpoint")
            .and_then(|value| value.as_str())
            .map(str::to_owned);
        let checkpoint = checkpoint_path.as_deref().map(|value| {
            Path::new(value)
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| value.to_string())
        });

        Self {
            path,
            available: true,
            prompt_mode: config
                .get("tobacco_prompt_mode")
                .and_then(|value| value.as_str())
                .filter(|mode| *mode != "yolo_boxes")
                .map(str::to_owned),
            tobacco_prompt: config
                .get("tobacco_prompt")
                .and_then(|value| value.as_str())
                .map(str::to_owned),
            confidence: config.get("confidence").and_then(|value| value.as_f64()),
            resolution: config.get("resolution").and_then(|value| value.as_u64()),
            weed_prompt: config
                .get("weed_prompt")
                .and_then(|value| value.as_str())
                .map(str::to_owned),
            checkpoint,
            checkpoint_path,
        }
    }
}

/// How tobacco is detected for a review variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MethodKind {
    /// SAM 3 receives a text prompt such as `tobacco`, `leaf` or `plant`.
    Prompt,
    /// SAM 3 receives one or more user-drawn reference boxes.
    ReferenceBox,
}

impl MethodKind {
    pub fn id(self) -> &'static str {
        match self {
            MethodKind::Prompt => "text",
            MethodKind::ReferenceBox => "reference_box",
        }
    }

    /// Kind name used by the Python inference protocol.
    pub fn worker_kind(self) -> &'static str {
        match self {
            MethodKind::Prompt => "prompt",
            MethodKind::ReferenceBox => "reference_box",
        }
    }
}

/// One image selected for a reference-box prompt, with its sample box.
///
/// `box_xywh` is normalized to the image (`x`, `y`, `width`, `height` in
/// `0..=1`) so the same sample can be replayed at another resolution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReferenceSample {
    pub image: String,
    #[serde(default)]
    pub image_size: [u32; 2],
    #[serde(default)]
    pub box_xywh: Option<[f32; 4]>,
}

impl ReferenceSample {
    pub fn path(&self, dataset_dir: &Path) -> PathBuf {
        dataset_dir.join(&self.image)
    }
}

/// One way to detect tobacco, as shown on the conditions page.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DetectionMethod {
    pub id: String,
    pub name: String,
    pub kind: MethodKind,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub samples: Vec<ReferenceSample>,
}

impl DetectionMethod {
    pub fn hint(&self) -> String {
        match self.kind {
            MethodKind::Prompt => {
                let prompt = self.prompt.as_deref().unwrap_or("tobacco plant");
                if i18n::lang() == Lang::Ru {
                    format!("SAM 3 получает текст «{prompt}»")
                } else {
                    format!("SAM 3 receives the prompt “{prompt}”")
                }
            }
            MethodKind::ReferenceBox => {
                let boxes = self
                    .samples
                    .iter()
                    .filter(|sample| sample.box_xywh.is_some())
                    .count();
                if self.samples.is_empty() {
                    i18n::t(
                        "Выберите изображения и нарисуйте бокс-образец",
                        "Choose images and draw a sample box",
                    )
                    .to_string()
                } else {
                    format!(
                        "{} {}, {} {}",
                        self.samples.len(),
                        i18n::plural(
                            self.samples.len(),
                            "изображение",
                            "изображения",
                            "изображений",
                            "image",
                            "images"
                        ),
                        boxes,
                        i18n::plural(boxes, "бокс", "бокса", "боксов", "box", "boxes")
                    )
                }
            }
        }
    }
}

/// JSON-backed list of detection methods for the current dataset.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MethodStore {
    #[serde(default = "methods_version")]
    pub version: u32,
    #[serde(default)]
    pub methods: Vec<DetectionMethod>,
}

fn methods_version() -> u32 {
    METHODS_VERSION
}

impl MethodStore {
    pub fn new() -> Self {
        Self {
            version: METHODS_VERSION,
            methods: Vec::new(),
        }
    }

    /// Load the methods file, seeding the built-in methods when it is missing.
    ///
    /// Older files may still contain the removed `yolo_boxes` method. Such
    /// entries are dropped instead of invalidating the whole file, so the user's
    /// prompt and reference-box methods survive the migration.
    pub fn load(path: &Path, conditions: &RunConditions) -> Self {
        let mut store = read_text(path)
            .and_then(|raw| parse_methods(&raw))
            .unwrap_or_else(|| Self::default_for(conditions));

        store.version = METHODS_VERSION;
        if store.methods.is_empty() {
            store = Self::default_for(conditions);
        }
        store
    }

    /// Methods that exist in the current labeling notebook and can be edited.
    pub fn default_for(conditions: &RunConditions) -> Self {
        let prompt = conditions
            .tobacco_prompt
            .clone()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| "tobacco plant".to_string());

        let mut store = Self::new();
        store.methods.push(DetectionMethod {
            id: "text".to_string(),
            name: prompt.clone(),
            kind: MethodKind::Prompt,
            prompt: Some(prompt),
            samples: Vec::new(),
        });
        store.methods.push(DetectionMethod {
            id: "reference_box".to_string(),
            name: "Reference box".to_string(),
            kind: MethodKind::ReferenceBox,
            prompt: None,
            samples: Vec::new(),
        });
        store
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let parent = path
            .parent()
            .ok_or_else(|| tr!("У пути {} нет родительской папки", "Path {} has no parent folder", path.display()))?;
        fs::create_dir_all(parent)
            .map_err(|error| tr!("Не удалось создать {}: {error}", "Could not create {}: {error}", parent.display()))?;

        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|error| tr!("Не удалось сериализовать способы: {error}", "Could not serialize the methods: {error}"))?;
        let temporary = path.with_extension("json.tmp");
        fs::write(&temporary, &bytes)
            .map_err(|error| tr!("Не удалось записать {}: {error}", "Could not write {}: {error}", temporary.display()))?;

        if fs::rename(&temporary, path).is_err() {
            let _ = fs::remove_file(path);
            fs::rename(&temporary, path)
                .map_err(|error| tr!("Не удалось заменить {}: {error}", "Could not replace {}: {error}", path.display()))?;
        }

        Ok(())
    }

    pub fn method(&self, id: &str) -> Option<&DetectionMethod> {
        self.methods.iter().find(|method| method.id == id)
    }

    pub fn method_mut(&mut self, id: &str) -> Option<&mut DetectionMethod> {
        self.methods.iter_mut().find(|method| method.id == id)
    }

    pub fn add_prompt(&mut self, name: Option<String>, prompt: String) -> String {
        let prompt = prompt.trim().to_string();
        let name = name
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| prompt.clone());
        let id = self.unique_id("prompt");
        self.methods.push(DetectionMethod {
            id: id.clone(),
            name,
            kind: MethodKind::Prompt,
            prompt: Some(prompt),
            samples: Vec::new(),
        });
        id
    }

    pub fn add_reference(&mut self, name: Option<String>) -> String {
        let name = name
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| "Reference box".to_string());
        let id = self.unique_id("reference_box");
        self.methods.push(DetectionMethod {
            id: id.clone(),
            name,
            kind: MethodKind::ReferenceBox,
            prompt: None,
            samples: Vec::new(),
        });
        id
    }

    pub fn remove(&mut self, id: &str) -> bool {
        let before = self.methods.len();
        self.methods.retain(|method| method.id != id);
        self.methods.len() != before
    }

    pub fn unique_id(&self, base: &str) -> String {
        let mut candidate = base.to_string();
        let mut suffix = 2;
        while self.method(candidate.as_str()).is_some() {
            candidate = format!("{base}-{suffix}");
            suffix += 1;
        }
        candidate
    }
}

/// Parse a methods file, discarding the removed `yolo_boxes` method.
fn parse_methods(raw: &str) -> Option<MethodStore> {
    let mut value: serde_json::Value = serde_json::from_str(raw).ok()?;
    if let Some(methods) = value
        .get_mut("methods")
        .and_then(|methods| methods.as_array_mut())
    {
        methods.retain(|method| {
            method.get("kind").and_then(|kind| kind.as_str()) != Some("yolo_boxes")
        });
        for method in methods.iter_mut() {
            if let Some(method) = method.as_object_mut() {
                method.remove("yolo");
            }
        }
    }
    serde_json::from_value(value).ok()
}

/// List supported images in `dir`, sorted naturally (`image_2` before `image_10`).
pub fn scan_images(dir: &Path) -> Result<Vec<ImageItem>, String> {
    let entries = fs::read_dir(dir)
        .map_err(|error| tr!("Не удалось прочитать {}: {error}", "Could not read {}: {error}", dir.display()))?;

    let mut items = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(extension) = path.extension().and_then(|value| value.to_str()) else {
            continue;
        };
        if !IMAGE_EXTENSIONS
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(extension))
        {
            continue;
        }

        items.push(ImageItem {
            name: path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
            path,
        });
    }

    items.sort_by(|left, right| natural_cmp(&left.name, &right.name));

    if items.is_empty() {
        return Err(tr!(
            "В {} нет поддерживаемых изображений ({})",
            "No supported images in {} ({})",
            dir.display(),
            IMAGE_EXTENSIONS.join(", ")
        ));
    }

    Ok(items)
}

/// Which verdict, if any, the reviewer gave to a photograph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    #[default]
    None,
    Good,
    Bad,
}

impl Verdict {
    pub fn is_reviewed(self) -> bool {
        !matches!(self, Verdict::None)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReviewEntry {
    pub variant: String,
    #[serde(default)]
    pub verdict: Verdict,
}

impl ReviewEntry {
    fn new(variant: &str) -> Self {
        Self {
            variant: variant.to_string(),
            verdict: Verdict::None,
        }
    }
}

/// Persisted, per-image review decisions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReviewStore {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub dataset: String,
    #[serde(default)]
    pub images: BTreeMap<String, ReviewEntry>,
}

impl ReviewStore {
    pub fn new(dataset: &str) -> Self {
        Self {
            version: STORE_VERSION,
            dataset: dataset.to_string(),
            images: BTreeMap::new(),
        }
    }

    /// Load a store; a missing or unreadable file starts an empty one.
    pub fn load(path: &Path, dataset: &str) -> Self {
        let mut store = read_text(path)
            .and_then(|raw| serde_json::from_str::<ReviewStore>(&raw).ok())
            .unwrap_or_else(|| ReviewStore::new(dataset));

        store.version = STORE_VERSION;
        if store.dataset.is_empty() {
            store.dataset = dataset.to_string();
        }
        for entry in store.images.values_mut() {
            if entry.variant == "yolo_boxes" {
                entry.variant = FALLBACK_VARIANT_ID.to_string();
            }
        }
        store
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let parent = path
            .parent()
            .ok_or_else(|| tr!("У пути {} нет родительской папки", "Path {} has no parent folder", path.display()))?;
        fs::create_dir_all(parent)
            .map_err(|error| tr!("Не удалось создать {}: {error}", "Could not create {}: {error}", parent.display()))?;

        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|error| tr!("Не удалось сериализовать состояние: {error}", "Could not serialize the review state: {error}"))?;

        let temporary = path.with_extension("json.tmp");
        fs::write(&temporary, &bytes)
            .map_err(|error| tr!("Не удалось записать {}: {error}", "Could not write {}: {error}", temporary.display()))?;

        if fs::rename(&temporary, path).is_err() {
            // Windows rename does not always replace an existing destination.
            let _ = fs::remove_file(path);
            fs::rename(&temporary, path)
                .map_err(|error| tr!("Не удалось заменить {}: {error}", "Could not replace {}: {error}", path.display()))?;
        }

        Ok(())
    }

    pub fn entry(&self, name: &str) -> Option<&ReviewEntry> {
        self.images.get(name)
    }

    pub fn verdict_for(&self, name: &str) -> Verdict {
        self.entry(name)
            .map(|entry| entry.verdict)
            .unwrap_or_default()
    }

    pub fn variant_for(&self, name: &str, fallback: &str) -> String {
        self.entry(name)
            .map(|entry| entry.variant.clone())
            .unwrap_or_else(|| fallback.to_string())
    }

    pub fn set_variant(&mut self, name: &str, variant: &str) {
        let entry = self
            .images
            .entry(name.to_string())
            .or_insert_with(|| ReviewEntry::new(variant));
        entry.variant = variant.to_string();
    }

    /// Point every listed photograph at `variant`, keeping their verdicts, and
    /// report how many were written. Used by the page-1 "apply to all" button.
    pub fn set_variant_for_all<'a>(
        &mut self,
        names: impl Iterator<Item = &'a str>,
        variant: &str,
    ) -> usize {
        let mut updated = 0;
        for name in names {
            self.set_variant(name, variant);
            updated += 1;
        }
        updated
    }

    pub fn set_verdict(&mut self, name: &str, verdict: Verdict, default_variant: &str) {
        let entry = self
            .images
            .entry(name.to_string())
            .or_insert_with(|| ReviewEntry::new(default_variant));
        entry.verdict = verdict;
    }

    /// Give every listed photograph the same verdict without touching the
    /// method chosen for it. Used by the page-1 "mark every photo" button.
    pub fn set_verdict_for_all<'a>(
        &mut self,
        names: impl Iterator<Item = &'a str>,
        verdict: Verdict,
        default_variant: &str,
    ) -> usize {
        let mut updated = 0;
        for name in names {
            self.set_verdict(name, verdict, default_variant);
            updated += 1;
        }
        updated
    }
}

/// Review totals used by the header and the second-page summary.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    pub reviewed: usize,
    pub good: usize,
    pub bad: usize,
}

impl ReviewStore {
    pub fn counts<'a>(&self, names: impl Iterator<Item = &'a str>) -> Counts {
        let mut counts = Counts::default();
        for name in names {
            match self.verdict_for(name) {
                Verdict::Good => {
                    counts.reviewed += 1;
                    counts.good += 1;
                }
                Verdict::Bad => {
                    counts.reviewed += 1;
                    counts.bad += 1;
                }
                Verdict::None => {}
            }
        }
        counts
    }
}

#[derive(Debug)]
enum Token {
    Number(String),
    Text(String),
}

fn tokenize(value: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut chars = value.char_indices().peekable();

    while let Some((start, character)) = chars.next() {
        let numeric = character.is_ascii_digit();
        let mut end = start + character.len_utf8();

        while let Some(&(index, next)) = chars.peek() {
            if next.is_ascii_digit() == numeric {
                end = index + next.len_utf8();
                chars.next();
            } else {
                break;
            }
        }

        let part = &value[start..end];
        if numeric {
            tokens.push(Token::Number(part.to_string()));
        } else {
            tokens.push(Token::Text(part.to_ascii_lowercase()));
        }
    }

    tokens
}

fn natural_cmp(left: &str, right: &str) -> Ordering {
    let left_tokens = tokenize(left);
    let right_tokens = tokenize(right);

    for (left_token, right_token) in left_tokens.iter().zip(right_tokens.iter()) {
        let ordering = match (left_token, right_token) {
            (Token::Number(left_number), Token::Number(right_number)) => {
                let left_digits = left_number.trim_start_matches('0');
                let right_digits = right_number.trim_start_matches('0');
                left_digits
                    .len()
                    .cmp(&right_digits.len())
                    .then_with(|| left_digits.cmp(right_digits))
                    .then_with(|| left_number.len().cmp(&right_number.len()))
            }
            (Token::Number(_), Token::Text(_)) => Ordering::Less,
            (Token::Text(_), Token::Number(_)) => Ordering::Greater,
            (Token::Text(left_text), Token::Text(right_text)) => left_text.cmp(right_text),
        };

        if ordering != Ordering::Equal {
            return ordering;
        }
    }

    left_tokens
        .len()
        .cmp(&right_tokens.len())
        .then_with(|| left.cmp(right))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_file(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "dataset_review_{tag}_{}_{}.json",
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn natural_sort_orders_numbers() {
        let mut names = vec![
            "image_10.png".to_string(),
            "image_2.png".to_string(),
            "image_000001.png".to_string(),
        ];
        names.sort_by(|left, right| natural_cmp(left, right));
        assert_eq!(
            names,
            vec![
                "image_000001.png".to_string(),
                "image_2.png".to_string(),
                "image_10.png".to_string()
            ]
        );
    }

    #[test]
    fn scan_filters_and_sorts_images() {
        let dir = temp_file("scan").with_extension("dir");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("frame_10.png"), b"").unwrap();
        fs::write(dir.join("frame_2.png"), b"").unwrap();
        fs::write(dir.join("notes.txt"), b"").unwrap();

        let items = scan_images(&dir).unwrap();
        let names: Vec<_> = items.iter().map(|item| item.name.as_str()).collect();
        assert_eq!(names, vec!["frame_2.png", "frame_10.png"]);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn store_roundtrip_keeps_decisions() {
        let path = temp_file("store");
        let mut store = ReviewStore::new("test-dataset");
        store.set_variant("image_000001.png", "text");
        store.set_verdict("image_000001.png", Verdict::Good, "text");
        store.set_verdict("image_000002.png", Verdict::Bad, "text");
        store.save(&path).unwrap();

        let loaded = ReviewStore::load(&path, "test-dataset");
        assert_eq!(loaded.variant_for("image_000001.png", "text"), "text");
        assert_eq!(loaded.verdict_for("image_000001.png"), Verdict::Good);
        assert_eq!(loaded.verdict_for("image_000002.png"), Verdict::Bad);
        assert_eq!(loaded.verdict_for("image_000003.png"), Verdict::None);

        let counts =
            loaded.counts(["image_000001.png", "image_000002.png", "image_000003.png"].into_iter());
        assert_eq!(counts.reviewed, 2);
        assert_eq!(counts.good, 1);
        assert_eq!(counts.bad, 1);

        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn verdict_can_be_cleared() {
        let mut store = ReviewStore::new("test-dataset");
        store.set_verdict("image.png", Verdict::Good, "text");
        assert_eq!(store.verdict_for("image.png"), Verdict::Good);
        store.set_verdict("image.png", Verdict::None, "text");
        assert_eq!(store.verdict_for("image.png"), Verdict::None);
        assert!(
            store.entry("image.png").is_some(),
            "entry is kept for its variant"
        );
    }

    fn empty_conditions() -> RunConditions {
        RunConditions {
            path: PathBuf::from("config.json"),
            available: false,
            prompt_mode: None,
            tobacco_prompt: None,
            confidence: None,
            resolution: None,
            weed_prompt: None,
            checkpoint: None,
            checkpoint_path: None,
        }
    }

    #[test]
    fn default_methods_cover_labeling_notebook() {
        let conditions = empty_conditions();
        let store = MethodStore::default_for(&conditions);
        let ids: Vec<_> = store
            .methods
            .iter()
            .map(|method| method.id.as_str())
            .collect();
        assert_eq!(ids, vec!["text", "reference_box"]);
        assert_eq!(
            store.method("text").unwrap().prompt.as_deref(),
            Some("tobacco plant")
        );
        assert_eq!(
            store.method("reference_box").unwrap().kind,
            MethodKind::ReferenceBox
        );
    }

    #[test]
    fn methods_roundtrip_keeps_samples() {
        let path = temp_file("methods");
        let mut store = MethodStore::new();
        let id = store.add_reference(Some("Мой бокс".to_string()));
        store
            .method_mut(&id)
            .unwrap()
            .samples
            .push(ReferenceSample {
                image: "image_000001.png".to_string(),
                image_size: [480, 352],
                box_xywh: Some([0.2, 0.25, 0.3, 0.4]),
            });
        store.add_prompt(Some("Лист".to_string()), "leaf".to_string());
        store.save(&path).unwrap();

        let loaded = MethodStore::load(&path, &empty_conditions());
        let method = loaded.method(&id).unwrap();
        assert_eq!(method.name, "Мой бокс");
        assert_eq!(method.samples[0].image, "image_000001.png");
        assert_eq!(method.samples[0].box_xywh, Some([0.2, 0.25, 0.3, 0.4]));
        assert_eq!(loaded.methods.len(), 2);

        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn unique_method_ids_get_suffixes() {
        let mut store = MethodStore::new();
        let first = store.add_reference(None);
        let second = store.add_reference(None);
        assert_eq!(first, "reference_box");
        assert_eq!(second, "reference_box-2");
    }

    #[test]
    fn legacy_yolo_methods_are_dropped_on_load() {
        let path = temp_file("legacy_methods");
        let legacy = r#"{
            "version": 1,
            "methods": [
                {
                    "id": "text",
                    "name": "tobacco plant",
                    "kind": "prompt",
                    "prompt": "tobacco plant",
                    "samples": []
                },
                {
                    "id": "yolo_boxes",
                    "name": "YOLO-боксы",
                    "kind": "yolo_boxes",
                    "prompt": null,
                    "samples": [],
                    "yolo": {
                        "dataset": "../data/tobacco_yolo",
                        "count": 1,
                        "seed": 44,
                        "class_id": 0
                    }
                }
            ]
        }"#;
        fs::write(&path, legacy).unwrap();

        let loaded = MethodStore::load(&path, &empty_conditions());
        assert!(loaded.method("yolo_boxes").is_none());
        assert_eq!(loaded.methods.len(), 1);
        assert_eq!(loaded.methods[0].id, "text");

        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn state_load_accepts_utf8_bom() {
        let path = temp_file("bom");
        fs::write(
            &path,
            "\u{feff}{\"version\":1,\"dataset\":\"test\",\"images\":{\"image.png\":{\"variant\":\"text\",\"verdict\":\"good\"}}}",
        )
        .unwrap();

        let loaded = ReviewStore::load(&path, "test");
        assert_eq!(loaded.variant_for("image.png", "original"), "text");
        assert_eq!(loaded.verdict_for("image.png"), Verdict::Good);

        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn legacy_yolo_variant_falls_back_to_original() {
        assert_eq!(variant_by_id("yolo_boxes").id, "original");

        let path = temp_file("legacy_reviews");
        fs::write(
            &path,
            r#"{"version":1,"dataset":"test","images":{"image.png":{"variant":"yolo_boxes","verdict":"good"}}}"#,
        )
        .unwrap();

        let loaded = ReviewStore::load(&path, "test");
        assert_eq!(loaded.variant_for("image.png", "text"), "original");

        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn variant_applies_to_every_photo_and_keeps_verdicts() {
        let mut store = ReviewStore::new("test");
        store.set_verdict("image_000001.png", Verdict::Good, "original");
        store.set_verdict("image_000002.png", Verdict::Bad, "original");

        let names = ["image_000001.png", "image_000002.png", "image_000003.png"];
        let updated = store.set_variant_for_all(names.iter().copied(), "reference_box");

        assert_eq!(updated, 3);
        for name in names {
            assert_eq!(store.variant_for(name, "original"), "reference_box");
        }
        assert_eq!(store.verdict_for("image_000001.png"), Verdict::Good);
        assert_eq!(store.verdict_for("image_000002.png"), Verdict::Bad);
        assert_eq!(store.verdict_for("image_000003.png"), Verdict::None);
    }

    #[test]
    fn verdict_applies_to_every_photo_and_keeps_variants() {
        let mut store = ReviewStore::new("test");
        store.set_variant("image_000001.png", "text");
        store.set_variant("image_000002.png", "original");

        let names = ["image_000001.png", "image_000002.png", "image_000003.png"];
        let updated =
            store.set_verdict_for_all(names.iter().copied(), Verdict::Good, "reference_box");

        assert_eq!(updated, 3);
        for name in names {
            assert_eq!(store.verdict_for(name), Verdict::Good);
        }
        assert_eq!(store.variant_for("image_000001.png", "text"), "text");
        assert_eq!(store.variant_for("image_000002.png", "original"), "original");
        assert_eq!(
            store.variant_for("image_000003.png", "reference_box"),
            "reference_box"
        );

        // The same bulk action with Verdict::None is what the toggle button
        // uses to uncheck every photo again.
        let cleared =
            store.set_verdict_for_all(names.iter().copied(), Verdict::None, "reference_box");
        assert_eq!(cleared, 3);
        for name in names {
            assert_eq!(store.verdict_for(name), Verdict::None);
        }
        assert_eq!(store.variant_for("image_000001.png", "text"), "text");
    }
}
