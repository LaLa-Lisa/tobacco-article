//! Dataset discovery, review state, and run conditions.
//!
//! This module deliberately has no GPUI types so the file-system and state
//! behaviour can be covered by ordinary unit tests.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp"];
const STORE_VERSION: u32 = 1;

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
    pub title: &'static str,
    pub hint: &'static str,
}

pub const VARIANTS: [Variant; 4] = [
    Variant {
        id: "yolo_boxes",
        title: "YOLO-боксы",
        hint: "Референсные боксы из data/tobacco_yolo",
    },
    Variant {
        id: "reference_box",
        title: "Reference box",
        hint: "Один эталонный бокс с выбранной картинки",
    },
    Variant {
        id: "text",
        title: "Текстовый промпт",
        hint: "Tobacco задаётся текстом для SAM 3",
    },
    Variant {
        id: "original",
        title: "Исходная маска",
        hint: "Разметка исходного датасета без SAM 3",
    },
];

pub const FALLBACK_VARIANT_ID: &str = "yolo_boxes";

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
        manifest.join("../data/tobacco_yolo/images"),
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
    let raw = fs::read_to_string(run_config_path()).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Read the run-level settings shown as read-only context on the second page.
#[derive(Clone, Debug)]
pub struct RunConditions {
    pub path: PathBuf,
    pub available: bool,
    pub prompt_mode: Option<String>,
    pub confidence: Option<f64>,
    pub resolution: Option<u64>,
    pub weed_prompt: Option<String>,
    pub checkpoint: Option<String>,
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
        let config = fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok());

        let Some(config) = config else {
            return Self {
                path,
                available: false,
                prompt_mode: None,
                confidence: None,
                resolution: None,
                weed_prompt: None,
                checkpoint: None,
            };
        };

        Self {
            path,
            available: true,
            prompt_mode: config
                .get("tobacco_prompt_mode")
                .and_then(|value| value.as_str())
                .map(str::to_owned),
            confidence: config.get("confidence").and_then(|value| value.as_f64()),
            resolution: config.get("resolution").and_then(|value| value.as_u64()),
            weed_prompt: config
                .get("weed_prompt")
                .and_then(|value| value.as_str())
                .map(str::to_owned),
            checkpoint: config
                .get("checkpoint")
                .and_then(|value| value.as_str())
                .map(|value| {
                    Path::new(value)
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_else(|| value.to_string())
                }),
        }
    }
}

/// List supported images in `dir`, sorted naturally (`image_2` before `image_10`).
pub fn scan_images(dir: &Path) -> Result<Vec<ImageItem>, String> {
    let entries = fs::read_dir(dir)
        .map_err(|error| format!("Не удалось прочитать {}: {error}", dir.display()))?;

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
        return Err(format!(
            "В {} нет поддерживаемых изображений ({})",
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
        let mut store = fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str::<ReviewStore>(&raw).ok())
            .unwrap_or_else(|| ReviewStore::new(dataset));

        store.version = STORE_VERSION;
        if store.dataset.is_empty() {
            store.dataset = dataset.to_string();
        }
        store
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let parent = path
            .parent()
            .ok_or_else(|| format!("У пути {} нет родительской папки", path.display()))?;
        fs::create_dir_all(parent)
            .map_err(|error| format!("Не удалось создать {}: {error}", parent.display()))?;

        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|error| format!("Не удалось сериализовать состояние: {error}"))?;

        let temporary = path.with_extension("json.tmp");
        fs::write(&temporary, &bytes)
            .map_err(|error| format!("Не удалось записать {}: {error}", temporary.display()))?;

        if fs::rename(&temporary, path).is_err() {
            // Windows rename does not always replace an existing destination.
            let _ = fs::remove_file(path);
            fs::rename(&temporary, path)
                .map_err(|error| format!("Не удалось заменить {}: {error}", path.display()))?;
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

    pub fn set_verdict(&mut self, name: &str, verdict: Verdict, default_variant: &str) {
        let entry = self
            .images
            .entry(name.to_string())
            .or_insert_with(|| ReviewEntry::new(default_variant));
        entry.verdict = verdict;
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
        store.set_verdict("image_000001.png", Verdict::Good, "yolo_boxes");
        store.set_verdict("image_000002.png", Verdict::Bad, "yolo_boxes");
        store.save(&path).unwrap();

        let loaded = ReviewStore::load(&path, "test-dataset");
        assert_eq!(loaded.variant_for("image_000001.png", "yolo_boxes"), "text");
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
        store.set_verdict("image.png", Verdict::Good, "yolo_boxes");
        assert_eq!(store.verdict_for("image.png"), Verdict::Good);
        store.set_verdict("image.png", Verdict::None, "yolo_boxes");
        assert_eq!(store.verdict_for("image.png"), Verdict::None);
        assert!(
            store.entry("image.png").is_some(),
            "entry is kept for its variant"
        );
    }
}
