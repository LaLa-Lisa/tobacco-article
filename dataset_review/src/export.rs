//! Dataset export for the photographs marked **пиздато**.
//!
//! Every exported photograph gets the weed mask of the dataset baseline and the
//! tobacco mask that is active for that photograph right now: the selected
//! method's mask, a manual edit when one exists, or the original tobacco mask
//! for `Исходная маска`. The export is a self-contained directory with the
//! photographs, both binary masks, review overlays and a manifest.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::i18n::tr;
use crate::results::{self, VisibleClasses};

const EXPORT_VERSION: u32 = 1;

pub fn default_root() -> PathBuf {
    if let Some(value) = setting("--exports", "DATASET_REVIEW_EXPORTS") {
        return PathBuf::from(value);
    }
    if let Ok(saved) = fs::read_to_string(saved_root_path()) {
        let saved = saved.trim();
        if !saved.is_empty() {
            return PathBuf::from(saved);
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("exports")
}

/// Small text file remembering the last folder chosen in the folder dialog.
pub fn saved_root_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("state")
        .join("export_root.txt")
}

/// Remember the chosen root for the next launch. Environment/CLI overrides
/// still win over this value.
pub fn remember_root(root: &Path) -> Result<(), String> {
    let path = saved_root_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| tr!("Не удалось создать {}: {error}", "Could not create {}: {error}", parent.display()))?;
    }
    fs::write(&path, root.display().to_string())
        .map_err(|error| tr!("Не удалось сохранить {}: {error}", "Could not save {}: {error}", path.display()))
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

/// One exported photograph and the files written for it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportRow {
    pub image: String,
    pub method: String,
    pub method_name: String,
    pub edited: bool,
    pub image_size: [u32; 2],
    pub tobacco_pixels: u64,
    pub weed_pixels: u64,
    pub tobacco_mask: String,
    pub weed_mask: String,
    pub overlay: String,
}

/// Inputs for one exported photograph.
pub struct ExportInput<'a> {
    pub image_name: &'a str,
    pub source_image: &'a Path,
    pub method_id: &'a str,
    pub method_name: &'a str,
    pub edited: bool,
    pub tobacco: &'a image::GrayImage,
    pub weed: &'a image::GrayImage,
}

/// Create a fresh timestamped export directory.
pub fn create_run_dir(root: &Path) -> Result<PathBuf, String> {
    fs::create_dir_all(root)
        .map_err(|error| tr!("Не удалось создать {}: {error}", "Could not create {}: {error}", root.display()))?;

    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let mut candidate = root.join(format!("export-{seconds}"));
    let mut suffix = 2;
    while candidate.exists() {
        candidate = root.join(format!("export-{seconds}-{suffix}"));
        suffix += 1;
    }

    for directory in ["images", "masks/tobacco", "masks/weed", "overlays"] {
        let path = candidate.join(directory);
        fs::create_dir_all(&path)
            .map_err(|error| tr!("Не удалось создать {}: {error}", "Could not create {}: {error}", path.display()))?;
    }
    Ok(candidate)
}

/// Write one image, its two masks and the review overlay.
pub fn write_item(dir: &Path, input: ExportInput<'_>) -> Result<ExportRow, String> {
    let (width, height) = input.tobacco.dimensions();
    if input.weed.dimensions() != (width, height) {
        return Err(tr!(
            "Маски {} имеют разные размеры: {}x{} и {}x{}",
            "Masks for {} have different sizes: {}x{} and {}x{}",
            input.image_name,
            width,
            height,
            input.weed.width(),
            input.weed.height()
        ));
    }

    let images_dir = dir.join("images");
    let tobacco_dir = dir.join("masks").join("tobacco");
    let weed_dir = dir.join("masks").join("weed");
    let overlays_dir = dir.join("overlays");

    fs::copy(input.source_image, images_dir.join(input.image_name))
        .map_err(|error| tr!("Не удалось скопировать {}: {error}", "Could not copy {}: {error}", input.image_name))?;

    let tobacco_mask = tobacco_dir.join(input.image_name);
    input
        .tobacco
        .save(&tobacco_mask)
        .map_err(|error| tr!("Не удалось записать {}: {error}", "Could not write {}: {error}", tobacco_mask.display()))?;

    let weed_mask = weed_dir.join(input.image_name);
    input
        .weed
        .save(&weed_mask)
        .map_err(|error| tr!("Не удалось записать {}: {error}", "Could not write {}: {error}", weed_mask.display()))?;

    // Combined class mask for the human-readable overlay: tobacco wins where
    // the two masks overlap.
    let classes = image::GrayImage::from_fn(width, height, |x, y| {
        if input.tobacco.get_pixel(x, y)[0] > 127 {
            image::Luma([1])
        } else if input.weed.get_pixel(x, y)[0] > 127 {
            image::Luma([2])
        } else {
            image::Luma([0])
        }
    });
    let overlay_path = overlays_dir.join(input.image_name);
    let image = image::open(input.source_image).map_err(|error| {
        tr!(
            "Не удалось открыть {} для оверлея: {error}",
            "Could not open {} for the overlay: {error}",
            input.source_image.display()
        )
    })?;
    results::write_class_overlay(
        &image.to_rgb8(),
        &classes,
        &overlay_path,
        VisibleClasses::default(),
    )?;

    Ok(ExportRow {
        image: input.image_name.to_string(),
        method: input.method_id.to_string(),
        method_name: input.method_name.to_string(),
        edited: input.edited,
        image_size: [width, height],
        tobacco_pixels: count_foreground(input.tobacco),
        weed_pixels: count_foreground(input.weed),
        tobacco_mask: format!("masks/tobacco/{}", input.image_name),
        weed_mask: format!("masks/weed/{}", input.image_name),
        overlay: format!("overlays/{}", input.image_name),
    })
}

fn count_foreground(mask: &image::GrayImage) -> u64 {
    mask.pixels()
        .filter(|pixel| pixel[0] > 127)
        .count() as u64
}

/// Manifest written next to the exported files.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportManifest {
    pub version: u32,
    pub dataset: String,
    pub created_at: u64,
    pub images: usize,
    /// The export was stopped by the user before the last photograph.
    pub cancelled: bool,
    pub errors: Vec<String>,
    pub rows: Vec<ExportRow>,
}

/// Write both `manifest.json` and `manifest.csv`; returns the JSON path.
pub fn finish(
    dir: &Path,
    dataset: &str,
    rows: Vec<ExportRow>,
    errors: Vec<String>,
    cancelled: bool,
) -> Result<PathBuf, String> {
    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let manifest = ExportManifest {
        version: EXPORT_VERSION,
        dataset: dataset.to_string(),
        created_at,
        images: rows.len(),
        cancelled,
        errors,
        rows,
    };

    let json_path = dir.join("manifest.json");
    let bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|error| tr!("Не удалось сериализовать манифест: {error}", "Could not serialize the manifest: {error}"))?;
    fs::write(&json_path, bytes)
        .map_err(|error| tr!("Не удалось записать {}: {error}", "Could not write {}: {error}", json_path.display()))?;

    let mut csv = String::from(
        "image,method,method_name,edited,width,height,tobacco_pixels,weed_pixels,tobacco_mask,weed_mask,overlay\n",
    );
    for row in &manifest.rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{}\n",
            csv_field(&row.image),
            csv_field(&row.method),
            csv_field(&row.method_name),
            row.edited,
            row.image_size[0],
            row.image_size[1],
            row.tobacco_pixels,
            row.weed_pixels,
            csv_field(&row.tobacco_mask),
            csv_field(&row.weed_mask),
            csv_field(&row.overlay),
        ));
    }
    let csv_path = dir.join("manifest.csv");
    fs::write(&csv_path, csv)
        .map_err(|error| tr!("Не удалось записать {}: {error}", "Could not write {}: {error}", csv_path.display()))?;

    Ok(json_path)
}

fn csv_field(value: &str) -> String {
    format!("\"{}\"", value.replace('"', "\"\""))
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
            "dataset_review_export_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn export_writes_image_masks_overlay_and_manifest() {
        let root = temp_dir("run");
        let dir = create_run_dir(&root).unwrap();
        let source = dir.join("source.png");
        image::RgbImage::from_pixel(2, 2, image::Rgb([120, 120, 120]))
            .save(&source)
            .unwrap();

        let tobacco = image::GrayImage::from_raw(2, 2, vec![255, 0, 0, 255]).unwrap();
        let weed = image::GrayImage::from_raw(2, 2, vec![0, 255, 0, 255]).unwrap();
        let row = write_item(
            &dir,
            ExportInput {
                image_name: "image_000001.png",
                source_image: &source,
                method_id: "text",
                method_name: "tobacco, plant",
                edited: false,
                tobacco: &tobacco,
                weed: &weed,
            },
        )
        .unwrap();

        assert_eq!(row.tobacco_pixels, 2);
        assert_eq!(row.weed_pixels, 2);
        assert!(dir.join("images/image_000001.png").is_file());
        assert!(dir.join("masks/tobacco/image_000001.png").is_file());
        assert!(dir.join("masks/weed/image_000001.png").is_file());
        assert!(dir.join("overlays/image_000001.png").is_file());

        let manifest_path = finish(&dir, "test", vec![row], Vec::new(), false).unwrap();
        let raw = fs::read_to_string(&manifest_path).unwrap();
        let manifest: ExportManifest = serde_json::from_str(&raw).unwrap();
        assert_eq!(manifest.images, 1);
        assert_eq!(manifest.rows[0].method_name, "tobacco, plant");

        let csv = fs::read_to_string(dir.join("manifest.csv")).unwrap();
        assert!(csv.contains("\"tobacco, plant\""), "method name is quoted");
        assert!(csv.contains("\"image_000001.png\""));

        fs::remove_dir_all(&root).unwrap();
    }
}
