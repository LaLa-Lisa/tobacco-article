//! Конвейер маски сорняков: рамки табака → защитная область → HSV → сорняки.
//!
//! Страница «Пайплайн» считает этапы локально, без Python: кадр, рамки из
//! разметки, защитная маска, HSV-растительность и итоговая маска сорняков
//! собираются в фоне и приходят в интерфейс готовыми текстурами. Формулы
//! метрик повторяют `manual_notebooks/scripts/weed_masks.py`.

use std::fs;
use std::path::Path;

use image::{DynamicImage, Rgba, RgbaImage, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::dataset::{self, DatasetImage, PreviewImage};

/// Длинная сторона панели: четыре этапа рисуются рядом, больше не нужно.
pub const STAGE_MAX_SIDE: u32 = 820;
/// Значение маски табака и сорняка в семантической разметке.
pub const CLASS_TOBACCO: u8 = 1;
pub const CLASS_WEED: u8 = 2;

const PROTECTION_RGBA: [u8; 3] = [248, 113, 113];
const VEGETATION_RGBA: [u8; 3] = [74, 222, 128];
const WEEDS_RGBA: [u8; 3] = [56, 189, 248];
const BOX_RGBA: [u8; 3] = [255, 214, 48];
const PROTECTION_ALPHA: f32 = 0.38;
const VEGETATION_ALPHA: f32 = 0.45;
const WEEDS_ALPHA: f32 = 0.55;

/// Параметры этапов; по умолчанию совпадают с `mask_config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineParams {
    pub h_min: u8,
    pub h_max: u8,
    pub s_min: u8,
    pub v_min: u8,
    /// Отступ защитной рамки в пикселях исходного разрешения.
    pub padding: u32,
    /// Минимальная площадь контура сорняка в пикселях предпросмотра.
    pub min_area: u32,
    pub filter_contours: bool,
}

impl Default for PipelineParams {
    fn default() -> Self {
        Self {
            h_min: 35,
            h_max: 85,
            s_min: 40,
            v_min: 40,
            padding: 0,
            min_area: 50,
            filter_contours: true,
        }
    }
}

impl PipelineParams {
    /// Приводит значения к допустимым границам OpenCV HSV.
    pub fn sanitized(self) -> Self {
        let h_min = self.h_min.min(179);
        let h_max = self.h_max.min(179).max(h_min);
        Self {
            h_min,
            h_max,
            s_min: self.s_min.min(255),
            v_min: self.v_min.min(255),
            padding: self.padding.min(128),
            min_area: self.min_area.min(20_000),
            filter_contours: self.filter_contours,
        }
    }

}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Narrow,
    Default,
    Wide,
}

impl Preset {
    pub fn label(self) -> &'static str {
        match self {
            Preset::Narrow => "Узкий",
            Preset::Default => "Текущий",
            Preset::Wide => "Широкий",
        }
    }

    pub fn params(self) -> PipelineParams {
        match self {
            Preset::Narrow => PipelineParams {
                h_min: 40,
                h_max: 80,
                s_min: 50,
                v_min: 50,
                ..PipelineParams::default()
            },
            Preset::Default => PipelineParams::default(),
            Preset::Wide => PipelineParams {
                h_min: 25,
                h_max: 95,
                s_min: 30,
                v_min: 30,
                ..PipelineParams::default()
            },
        }
    }
}

/// Изображение выборки, на котором показываются этапы.
#[derive(Clone, Debug)]
pub struct PipelineSample {
    pub item: DatasetImage,
}

/// Выборка для панели: сначала `val`, если её нет — первая непустая.
#[derive(Clone, Debug, Default)]
pub struct PipelineSamples {
    pub split: String,
    pub images: Vec<DatasetImage>,
    pub dataset: String,
    /// Путь, по которому прочитан датасет: при его смене выборка перечитывается.
    pub path: String,
}

impl PipelineSamples {
    pub fn count(&self) -> usize {
        self.images.len()
    }

    pub fn sample(&self, index: usize) -> Option<PipelineSample> {
        let item = self.images.get(index)?.clone();
        Some(PipelineSample { item })
    }
}

/// Читает датасет и оставляет одну выборку для разбора.
pub fn load_samples(path: &Path) -> Result<PipelineSamples, String> {
    let data = dataset::load(path)?;
    let chosen = data
        .split_index("val")
        .or_else(|| data.split_index("valid"))
        .or_else(|| data.splits.iter().position(|split| split.name != dataset::ALL_SPLIT_NAME))
        .or_else(|| if data.splits.is_empty() { None } else { Some(0) })
        .ok_or_else(|| "в датасете нет выборок с изображениями".to_string())?;
    let split = &data.splits[chosen];
    if split.images.is_empty() {
        return Err(format!("выборка «{}» пуста", split.name));
    }
    Ok(PipelineSamples {
        split: split.name.clone(),
        images: split.images.as_ref().clone(),
        dataset: crate::state::short_path(&data.root.to_string_lossy()),
        path: path.to_string_lossy().into_owned(),
    })
}

/// Числовые метрики одного кадра; сравнение с разметкой — только при её наличии.
#[derive(Clone, Debug, Default)]
pub struct StageStats {
    pub boxes: usize,
    pub vegetation: f32,
    pub weeds: f32,
    pub gt_crop: Option<f32>,
    pub gt_weed: Option<f32>,
    pub weed_iou: Option<f32>,
    pub weed_precision: Option<f32>,
    pub weed_recall: Option<f32>,
    pub crop_to_weed: Option<f32>,
    pub weed_in_protection: Option<f32>,
    pub crop_outside_protection: Option<f32>,
    pub kept_components: usize,
    pub removed_components: usize,
}

/// Готовые панели этапов и метрики для одного кадра.
#[derive(Debug)]
pub struct StageSet {
    pub frame: PreviewImage,
    pub protection: PreviewImage,
    pub vegetation: PreviewImage,
    pub weeds: PreviewImage,
    pub width: u32,
    pub height: u32,
    pub stats: StageStats,
    pub params: PipelineParams,
}

impl StageSet {
    /// Все текстуры: при замене набора их нужно освободить.
    pub fn textures(&self) -> Vec<std::sync::Arc<gpui::RenderImage>> {
        vec![
            self.frame.image.clone(),
            self.protection.image.clone(),
            self.vegetation.image.clone(),
            self.weeds.image.clone(),
        ]
    }
}

/// Один этап конвейера для схемы и подписей.
pub struct StageInfo {
    pub title: &'static str,
    pub short: &'static str,
    pub detail: &'static str,
    pub formula: &'static str,
}

pub const STAGES: [StageInfo; 5] = [
    StageInfo {
        title: "Кадр",
        short: "RGB в исходном разрешении",
        detail: "Изображение поля или плантации табака. Все координаты этапов \
                 остаются в пикселях исходного кадра: рамки, защитная область и \
                 маска сорняков не масштабируются обратно вручную.",
        formula: "I(x, y) ∈ [0, 255]³",
    },
    StageInfo {
        title: "Детектор табака",
        short: "рамки класса tobacco",
        detail: "Детектор ищет целые растения табака. В интерфейсе показываются \
                 рамки из разметки (как в демонстрационном прогоне): веса модели в \
                 репозитории могут отсутствовать. Порог уверенности — 0.25, вход — \
                 1024 px; ниже порога рамка не попадает в защиту.",
        formula: "B = {b : score(b) ≥ τ}, τ = 0.25",
    },
    StageInfo {
        title: "Защитная область",
        short: "объединение рамок с отступом",
        detail: "Рамки объединяются в бинарную маску P и расширяются на p пикселей \
                 с каждой стороны. Всё, что попало в P, запрещено считать сорняком: \
                 это цена защиты табака. Отступ p хранится в конфигурации.",
        formula: "P = ⋃_{b ∈ B} dilate(b, p)",
    },
    StageInfo {
        title: "HSV-растительность",
        short: "цветовой порог OpenCV",
        detail: "Кадр переводится в HSV (H — 0…179, S и V — 0…255). Пиксель \
                 считается растительностью, если все три канала попадают в \
                 включительные границы. Порог фиксирован и настраивается ползунками.",
        formula: "V = {x : H(x) ∈ [h₀, h₁], S(x) ≥ s₀, V(x) ≥ v₀}",
    },
    StageInfo {
        title: "Маска сорняков",
        short: "растительность минус защита",
        detail: "Из маски растительности вычитается защитная область; мелкие \
                 контуры удаляются фильтром площади. Это итоговый результат \
                 конвейера — его сравнивают с эталонной маской сорняков.",
        formula: "W = V ∧ ¬P, |C| ≥ A_min",
    },
];

/// Вариант абляции: что включено и зачем он нужен.
pub struct VariantInfo {
    pub id: &'static str,
    pub title: &'static str,
    pub detail: &'static str,
}

pub const VARIANTS: [VariantInfo; 4] = [
    VariantInfo {
        id: "hsv_only",
        title: "Только HSV",
        detail: "Растительность по цвету, без вычитания защиты. Диагностический \
                 контроль: показывает, сколько табака HSV ошибочно считает сорняком.",
    },
    VariantInfo {
        id: "crop_exclusion_only",
        title: "Только защита",
        detail: "Всё вне рамок табака считается потенциальным сорняком. Проверяет \
                 вклад одного детектора, без цветового порога.",
    },
    VariantInfo {
        id: "hsv_crop_exclusion",
        title: "HSV + защита",
        detail: "Основной вариант: растительность по HSV минус защитные области. \
                 Здесь детектор и цветовой порог работают вместе.",
    },
    VariantInfo {
        id: "final_contour_filtering",
        title: "HSV + защита + контуры",
        detail: "Итоговый вариант: к основному добавляется удаление контуров \
                 меньше A_min пикселей. Убирает мелкие цветовые выбросы.",
    },
];

/// Отрисовка этапов; вызывается в фоновом потоке.
pub fn render(sample: &PipelineSample, params: PipelineParams) -> Result<StageSet, String> {
    let params = params.sanitized();
    let source = image::open(&sample.item.image)
        .map_err(|error| format!("Не удалось открыть {}: {error}", sample.item.image.display()))?;
    let source_width = source.width();
    let source_height = source.height();
    let (width, height) = scaled_size(source_width, source_height, STAGE_MAX_SIDE);
    let base = if (width, height) != (source_width, source_height) {
        source
            .resize_exact(width, height, FilterType::Triangle)
            .to_rgba8()
    } else {
        source.to_rgba8()
    };
    // Параметры конфигурации заданы в пикселях исходного кадра: на уменьшенном
    // предпросмотре отступ и площадь контура масштабируются вместе с кадром.
    let scale = width as f32 / source_width.max(1) as f32;
    let padding = (params.padding as f32 * scale).round() as u32;
    let min_area = ((params.min_area as f32) * scale * scale).round().max(1.0) as u32;

    let boxes = read_boxes(sample.item.label.as_deref(), width, height);
    let mut protection = vec![false; (width * height) as usize];
    for (x0, y0, x1, y1) in &boxes {
        fill_protection(&mut protection, width, height, *x0, *y0, *x1, *y1, padding);
    }
    let vegetation = vegetation_mask(&base, &params);
    let mut weeds: Vec<bool> = vegetation
        .iter()
        .zip(protection.iter())
        .map(|(veg, prot)| *veg && !prot)
        .collect();
    let (kept_components, removed_components) = if params.filter_contours {
        filter_components(&mut weeds, width, height, min_area)
    } else {
        (0, 0)
    };
    let truth = sample
        .item
        .mask
        .as_deref()
        .and_then(|path| load_truth(path, width, height));
    let stats = stats(
        &boxes,
        &protection,
        &vegetation,
        &weeds,
        truth.as_deref(),
        kept_components,
        removed_components,
    );

    let frame = dataset::preview_from_rgba(draw_boxes(&base, &boxes), source_width, source_height);
    let protection_panel = dataset::preview_from_rgba(
        overlay(&base, &protection, PROTECTION_RGBA, PROTECTION_ALPHA),
        source_width,
        source_height,
    );
    let vegetation_panel = dataset::preview_from_rgba(
        overlay(&base, &vegetation, VEGETATION_RGBA, VEGETATION_ALPHA),
        source_width,
        source_height,
    );
    let weeds_panel = dataset::preview_from_rgba(
        overlay(&base, &weeds, WEEDS_RGBA, WEEDS_ALPHA),
        source_width,
        source_height,
    );

    Ok(StageSet {
        frame,
        protection: protection_panel,
        vegetation: vegetation_panel,
        weeds: weeds_panel,
        width,
        height,
        stats,
        params,
    })
}

fn scaled_size(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    let scale = (max_side as f64 / width.max(height).max(1) as f64).min(1.0);
    (
        ((width as f64 * scale).round() as u32).max(1),
        ((height as f64 * scale).round() as u32).max(1),
    )
}

/// Рамки YOLO (нормализованные) в пикселях предпросмотра; класс 0 — табак.
fn read_boxes(label: Option<&Path>, width: u32, height: u32) -> Vec<(f32, f32, f32, f32)> {
    let Some(label) = label else {
        return Vec::new();
    };
    let Ok(text) = fs::read_to_string(label) else {
        return Vec::new();
    };
    let (w, h) = (width as f32, height as f32);
    let mut boxes = Vec::new();
    for line in text.lines() {
        let values: Vec<f32> = line
            .split_whitespace()
            .filter_map(|value| value.parse::<f32>().ok())
            .collect();
        if values.len() < 5 {
            continue;
        }
        let class = values[0].round() as i64;
        if class != 0 {
            continue;
        }
        if values.len() == 5 {
            let (cx, cy, bw, bh) = (values[1], values[2], values[3], values[4]);
            if bw <= 0.0 || bh <= 0.0 {
                continue;
            }
            boxes.push((
                (cx - bw / 2.0) * w,
                (cy - bh / 2.0) * h,
                (cx + bw / 2.0) * w,
                (cy + bh / 2.0) * h,
            ));
        } else {
            let mut min_x = f32::MAX;
            let mut min_y = f32::MAX;
            let mut max_x = f32::MIN;
            let mut max_y = f32::MIN;
            for pair in values[1..].chunks_exact(2) {
                min_x = min_x.min(pair[0] * w);
                min_y = min_y.min(pair[1] * h);
                max_x = max_x.max(pair[0] * w);
                max_y = max_y.max(pair[1] * h);
            }
            if max_x > min_x && max_y > min_y {
                boxes.push((min_x, min_y, max_x, max_y));
            }
        }
    }
    boxes
}

fn fill_protection(
    mask: &mut [bool],
    width: u32,
    height: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    padding: u32,
) {
    let pad = padding as f32;
    let left = (x0.min(x1) - pad).floor().clamp(0.0, width as f32) as u32;
    let top = (y0.min(y1) - pad).floor().clamp(0.0, height as f32) as u32;
    let right = (x0.max(x1) + pad).ceil().clamp(0.0, width as f32) as u32;
    let bottom = (y0.max(y1) + pad).ceil().clamp(0.0, height as f32) as u32;
    if right <= left || bottom <= top {
        return;
    }
    for y in top..bottom {
        let row = (y * width) as usize;
        for x in left..right {
            mask[row + x as usize] = true;
        }
    }
}

/// HSV-маска по границам OpenCV: H 0…179, S и V 0…255, границы включительные.
fn vegetation_mask(base: &RgbaImage, params: &PipelineParams) -> Vec<bool> {
    let mut mask = Vec::with_capacity((base.width() * base.height()) as usize);
    for pixel in base.pixels() {
        let (h, s, v) = rgb_to_hsv(pixel[0], pixel[1], pixel[2]);
        mask.push(h >= params.h_min && h <= params.h_max && s >= params.s_min && v >= params.v_min);
    }
    mask
}

/// Перевод RGB в HSV так же, как `cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)`.
pub fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let saturation = if max == 0 {
        0
    } else {
        ((delta as u32 * 255 + max as u32 / 2) / max as u32).min(255) as u8
    };
    let hue = if delta == 0 {
        0.0
    } else {
        let delta = delta as f32;
        let raw = if max == r {
            60.0 * ((g as f32 - b as f32) / delta)
        } else if max == g {
            120.0 + 60.0 * ((b as f32 - r as f32) / delta)
        } else {
            240.0 + 60.0 * ((r as f32 - g as f32) / delta)
        };
        if raw < 0.0 { raw + 360.0 } else { raw }
    };
    // OpenCV хранит H в 0…179: оттенок у самой границы 360° переходит в 0,
    // а не зажимается в 179.
    let hue = ((hue / 2.0).round() as i32).rem_euclid(180) as u8;
    (hue, saturation, max)
}

/// Удаляет контуры меньше `min_area`; возвращает (оставлено, удалено) контуров.
fn filter_components(mask: &mut [bool], width: u32, height: u32, min_area: u32) -> (usize, usize) {
    let total = (width * height) as usize;
    let mut seen = vec![false; total];
    let mut stack: Vec<usize> = Vec::new();
    let mut component: Vec<usize> = Vec::new();
    let mut kept = 0usize;
    let mut removed = 0usize;
    for start in 0..total {
        if !mask[start] || seen[start] {
            continue;
        }
        component.clear();
        stack.clear();
        stack.push(start);
        seen[start] = true;
        while let Some(index) = stack.pop() {
            component.push(index);
            let x = index % width as usize;
            let y = index / width as usize;
            // Восемь соседей: так же связывает пиксели `findContours`/CCL в OpenCV.
            for (dx, dy) in [
                (-1i64, -1i64),
                (-1, 0),
                (-1, 1),
                (0, -1),
                (0, 1),
                (1, -1),
                (1, 0),
                (1, 1),
            ] {
                let nx = x as i64 + dx;
                let ny = y as i64 + dy;
                if nx < 0 || ny < 0 || nx >= width as i64 || ny >= height as i64 {
                    continue;
                }
                let next = ny as usize * width as usize + nx as usize;
                if mask[next] && !seen[next] {
                    seen[next] = true;
                    stack.push(next);
                }
            }
        }
        if component.len() < min_area.max(1) as usize {
            for index in &component {
                mask[*index] = false;
            }
            removed += 1;
        } else {
            kept += 1;
        }
    }
    (kept, removed)
}

fn load_truth(path: &Path, width: u32, height: u32) -> Option<Vec<u8>> {
    let mask = image::open(path).ok()?.to_luma8();
    let mask = if mask.dimensions() != (width, height) {
        DynamicImage::ImageLuma8(mask)
            .resize_exact(width, height, FilterType::Nearest)
            .to_luma8()
    } else {
        mask
    };
    Some(mask.into_raw())
}

fn stats(
    boxes: &[(f32, f32, f32, f32)],
    protection: &[bool],
    vegetation: &[bool],
    weeds: &[bool],
    truth: Option<&[u8]>,
    kept: usize,
    removed: usize,
) -> StageStats {
    let total = weeds.len().max(1) as f32;
    let mut stats = StageStats {
        boxes: boxes.len(),
        vegetation: vegetation.iter().filter(|value| **value).count() as f32 / total,
        weeds: weeds.iter().filter(|value| **value).count() as f32 / total,
        kept_components: kept,
        removed_components: removed,
        ..StageStats::default()
    };
    let Some(truth) = truth else {
        return stats;
    };
    let mut crop = 0u64;
    let mut weed = 0u64;
    let mut intersection = 0u64;
    let mut union = 0u64;
    let mut predicted = 0u64;
    let mut crop_as_weed = 0u64;
    let mut weed_in_protection = 0u64;
    let mut crop_outside = 0u64;
    for (index, label) in truth.iter().enumerate() {
        let is_crop = *label == CLASS_TOBACCO;
        let is_weed = *label == CLASS_WEED;
        let predicted_weed = weeds.get(index).copied().unwrap_or(false);
        if is_crop {
            crop += 1;
            if predicted_weed {
                crop_as_weed += 1;
            }
            if !protection.get(index).copied().unwrap_or(false) {
                crop_outside += 1;
            }
        }
        if is_weed {
            weed += 1;
            if predicted_weed {
                intersection += 1;
            }
            if protection.get(index).copied().unwrap_or(false) {
                weed_in_protection += 1;
            }
        }
        if is_weed || predicted_weed {
            union += 1;
        }
        if predicted_weed {
            predicted += 1;
        }
    }
    if crop + weed == 0 {
        return stats;
    }
    stats.gt_crop = Some(crop as f32 / total);
    stats.gt_weed = Some(weed as f32 / total);
    stats.weed_iou = ratio(intersection, union);
    stats.weed_precision = ratio(intersection, predicted);
    stats.weed_recall = ratio(intersection, weed);
    stats.crop_to_weed = ratio(crop_as_weed, crop);
    stats.weed_in_protection = ratio(weed_in_protection, weed);
    stats.crop_outside_protection = ratio(crop_outside, crop);
    stats
}

fn ratio(numerator: u64, denominator: u64) -> Option<f32> {
    if denominator == 0 {
        None
    } else {
        Some(numerator as f32 / denominator as f32)
    }
}

fn draw_boxes(base: &RgbaImage, boxes: &[(f32, f32, f32, f32)]) -> RgbaImage {
    let mut canvas = base.clone();
    for (x0, y0, x1, y1) in boxes {
        let left = x0.min(*x1).floor().max(0.0) as u32;
        let top = y0.min(*y1).floor().max(0.0) as u32;
        let right = (x0.max(*x1).ceil() as u32).min(canvas.width());
        let bottom = (y0.max(*y1).ceil() as u32).min(canvas.height());
        if right <= left || bottom <= top {
            continue;
        }
        let color = Rgba([BOX_RGBA[0], BOX_RGBA[1], BOX_RGBA[2], 255]);
        for thickness in 0..2u32 {
            for x in left..right {
                put(&mut canvas, x, top + thickness, color);
                put(&mut canvas, x, bottom.saturating_sub(1 + thickness), color);
            }
            for y in top..bottom {
                put(&mut canvas, left + thickness, y, color);
                put(&mut canvas, right.saturating_sub(1 + thickness), y, color);
            }
        }
    }
    canvas
}

fn overlay(base: &RgbaImage, mask: &[bool], color: [u8; 3], alpha: f32) -> RgbaImage {
    let mut canvas = base.clone();
    let (width, height) = (canvas.width(), canvas.height());
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            if !mask.get(index).copied().unwrap_or(false) {
                continue;
            }
            let pixel = canvas.get_pixel_mut(x, y);
            for channel in 0..3 {
                pixel[channel] = ((1.0 - alpha) * pixel[channel] as f32
                    + alpha * color[channel] as f32)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
        }
    }
    canvas
}

fn put(canvas: &mut RgbaImage, x: u32, y: u32, color: Rgba<u8>) {
    if x < canvas.width() && y < canvas.height() {
        canvas.put_pixel(x, y, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hsv_matches_opencv_for_known_colors() {
        assert_eq!(rgb_to_hsv(255, 0, 0), (0, 255, 255));
        assert_eq!(rgb_to_hsv(0, 255, 0), (60, 255, 255));
        assert_eq!(rgb_to_hsv(0, 0, 255), (120, 255, 255));
        assert_eq!(rgb_to_hsv(0, 0, 0), (0, 0, 0));
        assert_eq!(rgb_to_hsv(255, 255, 255), (0, 0, 255));
        let (h, s, v) = rgb_to_hsv(128, 128, 128);
        assert_eq!((h, s, v), (0, 0, 128));
        // Оттенок чуть ниже 360° переходит в 0, как в OpenCV.
        assert_eq!(rgb_to_hsv(239, 47, 49), (0, 205, 239));
        assert_eq!(rgb_to_hsv(202, 19, 20), (0, 231, 202));
    }

    #[test]
    fn params_are_clamped_and_ordered() {
        let params = PipelineParams {
            h_min: 200,
            h_max: 10,
            s_min: 255,
            padding: 999,
            ..PipelineParams::default()
        }
        .sanitized();
        assert_eq!(params.h_min, 179);
        assert_eq!(params.h_max, 179);
        assert_eq!(params.s_min, 255);
        assert_eq!(params.padding, 128);
    }

    #[test]
    fn green_pixels_pass_the_default_threshold() {
        let base = RgbaImage::from_pixel(2, 1, Rgba([40, 160, 60, 255]));
        let mask = vegetation_mask(&base, &PipelineParams::default());
        assert!(mask[0] && mask[1]);
    }

    #[test]
    fn small_components_are_removed() {
        let (width, height) = (10u32, 10u32);
        let mut mask = vec![false; 100];
        mask[0] = true;
        for x in 20..24 {
            mask[x] = true;
        }
        let (kept, removed) = filter_components(&mut mask, width, height, 3);
        assert_eq!((kept, removed), (1, 1));
        assert!(!mask[0]);
        assert!(mask[20]);
    }

    #[test]
    fn protection_is_padded_and_clipped() {
        let mut mask = vec![false; 100];
        fill_protection(&mut mask, 10, 10, 2.0, 2.0, 4.0, 4.0, 2);
        assert!(mask[0]);
        assert!(mask[5 * 10 + 5]);
        assert!(!mask[9 * 10 + 9]);
    }

    #[test]
    fn stats_follow_pixel_formulas() {
        let truth = vec![1u8, 1, 2, 2, 0, 0];
        let weeds = vec![true, false, true, false, false, false];
        let protection = vec![false, true, true, false, false, false];
        let stats = stats(&[], &protection, &[], &weeds, Some(&truth), 1, 0);
        assert_eq!(stats.gt_crop, Some(2.0 / 6.0));
        assert_eq!(stats.gt_weed, Some(2.0 / 6.0));
        assert_eq!(stats.weed_iou, Some(1.0 / 3.0));
        assert_eq!(stats.weed_precision, Some(0.5));
        assert_eq!(stats.weed_recall, Some(0.5));
        assert_eq!(stats.crop_to_weed, Some(0.5));
        assert_eq!(stats.weed_in_protection, Some(0.5));
        assert_eq!(stats.crop_outside_protection, Some(0.5));
    }

    #[test]
    fn empty_denominators_are_none() {
        let truth = vec![0u8, 0, 0];
        let weeds = vec![false, false, false];
        let stats = stats(&[], &[false; 3], &[], &weeds, Some(&truth), 0, 0);
        assert!(stats.gt_weed.is_none());
        assert!(stats.weed_iou.is_none());
    }
}
