//! Manual mask/box edits, one record per detection method and photograph.
//!
//! The editor works on a class mask (0 background, 1 tobacco, 2 weed) and a
//! list of boxes. Saving writes the mask PNG and a small JSON index, so the
//! correction survives a restart and takes priority over the cached result of
//! the same method. The generated overlay stays a cache and can be deleted.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::i18n::tr;
use crate::results::{InstanceBox, VisibleClasses};

const EDITS_VERSION: u32 = 1;

/// Directory with edited class masks and their generated overlays.
pub fn default_masks_dir() -> PathBuf {
    if let Some(value) = setting("--edit-masks", "DATASET_REVIEW_EDIT_MASKS") {
        return PathBuf::from(value);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("state")
        .join("edits")
}

/// JSON index of saved edits.
pub fn default_store_path() -> PathBuf {
    if let Some(value) = setting("--edits", "DATASET_REVIEW_EDITS") {
        return PathBuf::from(value);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("state")
        .join("edits.json")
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

/// One saved correction: the class mask file, its size and the edited boxes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EditRecord {
    /// File name inside the edit-mask directory, not a full path.
    pub mask: String,
    pub image_size: [u32; 2],
    #[serde(default)]
    pub boxes: Vec<InstanceBox>,
    /// Unix milliseconds of the last save. It is part of the overlay cache name,
    /// so saving again can never reuse a stale overlay.
    pub updated: u64,
}

/// Persisted edits keyed by the hash of method and image name.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EditStore {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub edits: BTreeMap<String, EditRecord>,
}

impl Default for EditStore {
    fn default() -> Self {
        Self::new()
    }
}

impl EditStore {
    pub fn new() -> Self {
        Self {
            version: EDITS_VERSION,
            edits: BTreeMap::new(),
        }
    }

    pub fn load(path: &Path) -> Self {
        let mut store = fs::read_to_string(path)
            .ok()
            .map(|raw| raw.trim_start_matches('\u{feff}').to_string())
            .and_then(|raw| serde_json::from_str::<EditStore>(&raw).ok())
            .unwrap_or_default();
        store.version = EDITS_VERSION;
        store
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let parent = path
            .parent()
            .ok_or_else(|| tr!("У пути {} нет родительской папки", "Path {} has no parent folder", path.display()))?;
        fs::create_dir_all(parent)
            .map_err(|error| tr!("Не удалось создать {}: {error}", "Could not create {}: {error}", parent.display()))?;

        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|error| tr!("Не удалось сериализовать правки: {error}", "Could not serialize the edits: {error}"))?;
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

    pub fn get(&self, method_id: &str, image_name: &str) -> Option<&EditRecord> {
        self.edits.get(&edit_key(method_id, image_name))
    }

    pub fn has(&self, method_id: &str, image_name: &str) -> bool {
        self.get(method_id, image_name).is_some()
    }

    pub fn insert(&mut self, method_id: &str, image_name: &str, record: EditRecord) {
        self.edits
            .insert(edit_key(method_id, image_name), record);
    }

    pub fn remove(&mut self, method_id: &str, image_name: &str) -> Option<EditRecord> {
        self.edits.remove(&edit_key(method_id, image_name))
    }
}

/// Stable key for one (method, image) pair. Method ids and file names are
/// hashed together, so a renamed or edited method gets its own record.
pub fn edit_key(method_id: &str, image_name: &str) -> String {
    let payload = format!("{method_id}\n{image_name}");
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

/// Class-mask file for an edit key.
pub fn mask_file_name(key: &str) -> String {
    format!("{key}.png")
}

/// Generated overlay for one saved revision and class selection.
pub fn overlay_path(
    masks_dir: &Path,
    key: &str,
    updated: u64,
    visible: VisibleClasses,
) -> PathBuf {
    masks_dir.join(format!("{key}-{updated}-{}.png", visible.tag()))
}

pub fn mask_path(masks_dir: &Path, record: &EditRecord) -> PathBuf {
    masks_dir.join(&record.mask)
}

/// Read the class mask of a saved edit.
pub fn read_mask(masks_dir: &Path, record: &EditRecord) -> Result<image::GrayImage, String> {
    crate::results::read_class_mask(&mask_path(masks_dir, record))
}

/// Write the class mask of an edit, creating the directory when needed.
pub fn write_mask(
    masks_dir: &Path,
    file_name: &str,
    mask: &image::GrayImage,
) -> Result<(), String> {
    fs::create_dir_all(masks_dir)
        .map_err(|error| tr!("Не удалось создать {}: {error}", "Could not create {}: {error}", masks_dir.display()))?;
    let path = masks_dir.join(file_name);
    mask.save(&path)
        .map_err(|error| tr!("Не удалось записать маску {}: {error}", "Could not write the mask {}: {error}", path.display()))
}

/// Delete generated overlays of an edit key so the next render rebuilds them.
pub fn clear_overlays(masks_dir: &Path, key: &str) {
    let Ok(entries) = fs::read_dir(masks_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with(key) && name.ends_with(".png") && name != format!("{key}.png") {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Remove the mask file of a deleted edit.
pub fn remove_mask(masks_dir: &Path, record: &EditRecord) {
    let _ = fs::remove_file(mask_path(masks_dir, record));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "dataset_review_edits_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn edit_keys_are_stable_and_pair_specific() {
        let first = edit_key("text", "image_000001.png");
        assert_eq!(first, edit_key("text", "image_000001.png"));
        assert_ne!(first, edit_key("original", "image_000001.png"));
        assert_ne!(first, edit_key("text", "image_000002.png"));
    }

    #[test]
    fn edit_store_roundtrip_and_remove() {
        let dir = temp_dir("store");
        let path = dir.join("edits.json");
        let mut store = EditStore::new();
        store.insert(
            "original",
            "image_000001.png",
            EditRecord {
                mask: mask_file_name(&edit_key("original", "image_000001.png")),
                image_size: [480, 352],
                boxes: vec![InstanceBox {
                    box_xywh: [0.1, 0.2, 0.3, 0.4],
                    score: None,
                }],
                updated: 42,
            },
        );
        store.save(&path).unwrap();

        let loaded = EditStore::load(&path);
        let record = loaded.get("original", "image_000001.png").unwrap();
        assert_eq!(record.image_size, [480, 352]);
        assert_eq!(record.boxes[0].box_xywh, [0.1, 0.2, 0.3, 0.4]);
        assert!(loaded.has("original", "image_000001.png"));
        assert!(!loaded.has("text", "image_000001.png"));

        let mut loaded = loaded;
        assert!(loaded.remove("original", "image_000001.png").is_some());
        assert!(!loaded.has("original", "image_000001.png"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn class_mask_roundtrip() {
        let dir = temp_dir("mask");
        let key = edit_key("text", "image.png");
        let mask = image::GrayImage::from_raw(3, 1, vec![0, 1, 2]).unwrap();
        write_mask(&dir, &mask_file_name(&key), &mask).unwrap();
        let record = EditRecord {
            mask: mask_file_name(&key),
            image_size: [3, 1],
            boxes: Vec::new(),
            updated: 1,
        };
        let loaded = read_mask(&dir, &record).unwrap();
        assert_eq!(loaded.as_raw(), mask.as_raw());
        remove_mask(&dir, &record);
        assert!(!mask_path(&dir, &record).exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
