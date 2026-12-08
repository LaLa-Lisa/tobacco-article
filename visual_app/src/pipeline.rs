//! Конвейер маски сорняков: детектор табака → защитная область → HSV → сорняки.
//!
//! Страница «Пайплайн» показывает пять кадров одного этапа: исходный кадр,
//! детекции выбранной модели, защитную область, HSV-растительность и итоговую
//! маску сорняков. Детекции приходят из Python-моста, а все маски считаются
//! локально; это позволяет двигать пороги без повторного запуска модели.
//! Формулы метрик повторяют `manual_notebooks/scripts/weed_masks.py`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::{DynamicImage, Rgba, RgbaImage, imageops::FilterType};
use serde::{Deserialize, Serialize};

use crate::dataset::{self, DatasetImage, PreviewImage};

/// Длинная сторона панели: пять карточек стоят рядом, и превью занимает
/// примерно 200–400 px на экране. Меньше пикселей — плавнее перетаскивание.
pub const STAGE_MAX_SIDE: u32 = 400;
/// Размер превью в режиме фокуса: одна панель занимает почти всё окно.
pub const FOCUS_MAX_SIDE: u32 = 900;
/// Значение маски табака и сорняка в семантической разметке.
pub const CLASS_TOBACCO: u8 = 1;
pub const CLASS_WEED: u8 = 2;
/// Порог, с которым мост возвращает детекции: интерфейс фильтрует их ползунком.
pub const MIN_DETECTION_CONF: f32 = 0.01;
/// Порог уверенности детектора по умолчанию.
pub const DEFAULT_CONF: f32 = 0.25;

const PROTECTION_RGBA: [u8; 3] = [248, 113, 113];
const VEGETATION_RGBA: [u8; 3] = [74, 222, 128];
const WEEDS_RGBA: [u8; 3] = [56, 189, 248];
pub const BOX_RGBA: [u8; 3] = [255, 214, 48];
pub const GT_BOX_RGBA: [u8; 3] = [192, 132, 252];
pub const DIFF_TP_RGBA: [u8; 3] = [74, 222, 128];
pub const DIFF_FP_RGBA: [u8; 3] = [248, 113, 113];
pub const DIFF_FN_RGBA: [u8; 3] = [96, 165, 250];
const PROTECTION_ALPHA: f32 = 0.38;
const VEGETATION_ALPHA: f32 = 0.45;
const WEEDS_ALPHA: f32 = 0.55;
const DIFF_ALPHA: f32 = 0.62;

/// Параметры этапов; по умолчанию совпадают с `mask_config.json`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineParams {
    /// Порог уверенности детектора: ниже него рамка не попадает в защиту.
    pub conf: f32,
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
            conf: DEFAULT_CONF,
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
    /// Приводит значения к допустимым границам OpenCV HSV и порога детектора.
    pub fn sanitized(self) -> Self {
        let h_min = self.h_min.min(179);
        let h_max = self.h_max.min(179).max(h_min);
        Self {
            conf: if self.conf.is_finite() {
                self.conf.clamp(MIN_DETECTION_CONF, 0.99)
            } else {
                DEFAULT_CONF
            },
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

/// Что показывать поверх этапов и какие сравнения с датасетом включены.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageOptions {
    /// Чёрно-белая маска вместо наложения на HSV-этапе.
    pub hsv_mask_only: bool,
    /// Добавить к предсказанным рамкам эталонные рамки датасета.
    pub compare_detection: bool,
    /// Показать разницу предсказанной маски сорняков с эталонной.
    pub compare_weeds: bool,
}

/// Одна детекция модели в координатах исходного кадра.
#[derive(Clone, Debug)]
pub struct DetectorBox {
    pub class_id: i64,
    pub label: String,
    pub score: f32,
    /// xyxy в пикселях исходного изображения.
    pub xyxy: [f32; 4],
    /// Внешний контур маски в пикселях исходного изображения. Пусто у
    /// детекторов и у сегментаторов, не вернувших маску для этой детекции.
    pub mask: Vec<[f32; 2]>,
}

/// Детекция, приведённая к пикселям предпросмотра. `polygon` непуст, если у
/// детекции есть маска: тогда защитная область строится по ней, а не по рамке.
#[derive(Clone, Debug, PartialEq)]
struct DetectorRegion {
    xyxy: (f32, f32, f32, f32),
    polygon: Vec<(f32, f32)>,
}

/// Ответ детектора для одного кадра; порог применяется локально при отрисовке.
#[derive(Clone, Debug, Default)]
pub struct DetectorOutput {
    pub model_id: String,
    pub width: u32,
    pub height: u32,
    pub boxes: Vec<DetectorBox>,
    pub device: String,
    pub weights_kind: String,
    pub elapsed_s: f32,
}

impl DetectorOutput {
    /// Рамки табака не ниже порога. Мост возвращает детекции при минимальном
    /// пороге, поэтому ползунок уверенности не перезапускает модель.
    pub fn tobacco_boxes(&self, conf: f32) -> Vec<&DetectorBox> {
        self.boxes
            .iter()
            .filter(|item| is_tobacco(item) && item.score >= conf)
            .collect()
    }

    /// Сколько детекций останется после порога.
    pub fn count_at(&self, conf: f32) -> usize {
        self.tobacco_boxes(conf).len()
    }

    /// Сколько детекций после порога имеют маску-полигон. У детекторов это
    /// ноль, у instance-сегментаторов — обычно все.
    pub fn masks_at(&self, conf: f32) -> usize {
        self.tobacco_boxes(conf)
            .iter()
            .filter(|item| {
                item.mask.len() >= 3
                    && item
                        .mask
                        .iter()
                        .all(|[x, y]| x.is_finite() && y.is_finite())
            })
            .count()
    }
}

fn is_tobacco(item: &DetectorBox) -> bool {
    // Датасет содержит один класс — tobacco. Для провайдеров без имён классов
    // достаточно номера 0; чужие классы COCO-моделей сюда не попадают.
    item.class_id == 0 && (item.label.is_empty() || item.label.eq_ignore_ascii_case("tobacco"))
}

/// Декодированный кадр, его HSV-каналы и эталонная разметка. Пересчёт
/// ползунка берёт этот кэш, поэтому цветовое преобразование и чтение
/// label/mask выполняются один раз на кадр.
#[derive(Clone, Debug)]
pub struct SourceImage {
    pub path: PathBuf,
    pub base: Arc<RgbaImage>,
    /// HSV каждого пикселя: H 0…179, S и V 0…255.
    pub hsv: Arc<Vec<(u8, u8, u8)>>,
    /// Рамки табака из label-файла в пикселях предпросмотра.
    pub gt_boxes: Arc<Vec<(f32, f32, f32, f32)>>,
    /// Эталонная семантическая маска в пикселях предпросмотра.
    pub truth: Option<Arc<Vec<u8>>>,
    pub source_width: u32,
    pub source_height: u32,
    /// Ограничение длинной стороны, с которым собран этот кэш.
    pub max_side: u32,
}

impl SourceImage {
    fn load(sample: &PipelineSample, max_side: u32) -> Result<Self, String> {
        let source = image::open(&sample.item.image).map_err(|error| {
            format!(
                "Не удалось открыть {}: {error}",
                sample.item.image.display()
            )
        })?;
        let source_width = source.width();
        let source_height = source.height();
        let (width, height) = scaled_size(source_width, source_height, max_side);
        let base = if (width, height) != (source_width, source_height) {
            source
                .resize_exact(width, height, FilterType::Triangle)
                .to_rgba8()
        } else {
            source.to_rgba8()
        };
        let hsv = base
            .pixels()
            .map(|pixel| rgb_to_hsv(pixel[0], pixel[1], pixel[2]))
            .collect();
        let gt_boxes = read_boxes(sample.item.label.as_deref(), width, height);
        let truth = sample
            .item
            .mask
            .as_deref()
            .and_then(|path| load_truth(path, width, height))
            .map(Arc::new);
        Ok(Self {
            path: sample.item.image.clone(),
            base: Arc::new(base),
            hsv: Arc::new(hsv),
            gt_boxes: Arc::new(gt_boxes),
            truth,
            source_width,
            source_height,
            max_side,
        })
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
    /// Сколько рамок табака размечено в датасете для этого кадра.
    pub gt_boxes: usize,
    /// Сколько рамок модели совпало с эталоном при IoU ≥ 0.5.
    pub matched_boxes: usize,
    /// Рамки модели без пары в датасете.
    pub extra_boxes: usize,
    /// Эталонные рамки, которые модель не нашла.
    pub missed_boxes: usize,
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
    pub detection: PreviewImage,
    pub protection: PreviewImage,
    pub vegetation: PreviewImage,
    pub weeds: PreviewImage,
    pub width: u32,
    pub height: u32,
    pub stats: StageStats,
    /// Есть ли у кадра эталонная семантическая маска.
    pub truth_mask: bool,
    /// Исходный кадр и HSV: повторные пересчёты ползунков не перечитывают файл.
    pub source: SourceImage,
}

impl StageSet {
    /// Все текстуры: при замене набора их нужно освободить.
    pub fn textures(&self) -> Vec<std::sync::Arc<gpui::RenderImage>> {
        vec![
            self.frame.image.clone(),
            self.detection.image.clone(),
            self.protection.image.clone(),
            self.vegetation.image.clone(),
            self.weeds.image.clone(),
        ]
    }
}

/// Отрисовка этапов; вызывается в фоновом потоке.
///
/// `detections` — ответ выбранной модели для этого кадра. Если он ещё не
/// пришёл, кадр и HSV-панели всё равно считаются, а защита и маска сорняков
/// остаются пустыми. `options` включает чёрно-белую HSV-маску и сравнение
/// двух панелей с эталонной разметкой датасета.
pub fn render(
    sample: &PipelineSample,
    params: PipelineParams,
    detections: Option<&DetectorOutput>,
    options: StageOptions,
    max_side: u32,
    cached: Option<&SourceImage>,
) -> Result<StageSet, String> {
    let params = params.sanitized();
    let source = match cached {
        Some(source) if source.path == sample.item.image && source.max_side == max_side => {
            source.clone()
        }
        _ => SourceImage::load(sample, max_side)?,
    };
    let source_width = source.source_width;
    let source_height = source.source_height;
    let width = source.base.width();
    let height = source.base.height();
    let base = source.base.as_ref();
    // Параметры конфигурации заданы в пикселях исходного кадра: на уменьшенном
    // предпросмотре отступ и площадь контура масштабируются вместе с кадром.
    let scale = width as f32 / source_width.max(1) as f32;
    let padding = (params.padding as f32 * scale).round() as u32;
    let min_area = ((params.min_area as f32) * scale * scale).round().max(1.0) as u32;

    let regions = detections
        .map(|output| detector_regions(output, width, height, params.conf))
        .unwrap_or_default();
    let boxes: Vec<(f32, f32, f32, f32)> = regions.iter().map(|region| region.xyxy).collect();
    // Эталонные рамки нужны и при выключенном сравнении: по их числу
    // интерфейс подсказывает, есть ли разметка у кадра.
    let gt_boxes = source.gt_boxes.as_slice();
    let truth = source.truth.as_deref().map(|value| value.as_slice());
    let (matched_boxes, extra_boxes, missed_boxes) = match_boxes(&boxes, gt_boxes);
    let mut protection = vec![false; (width * height) as usize];
    for region in &regions {
        fill_region(&mut protection, width, height, region);
    }
    // Отступ — расширение объединения областей на p пикселей: для рамок это
    // прежний прямоугольник с полями, для полигонов — та же маска, утолщённая
    // во все стороны. Одна операция на весь кадр дешевле, чем обход на каждую
    // детекцию, и одинаково обрабатывает пересекающиеся маски.
    let protection = if padding > 0 {
        dilate_mask(&protection, width, height, padding)
    } else {
        protection
    };
    let vegetation = vegetation_mask_from_hsv(&source.hsv, &params);
    // Без детекций защитной области нет: показывать растительность как итоговую
    // маску сорняков было бы неверно.
    let mut weeds: Vec<bool> = if detections.is_some() {
        vegetation
            .iter()
            .zip(protection.iter())
            .map(|(veg, prot)| *veg && !prot)
            .collect()
    } else {
        vec![false; vegetation.len()]
    };
    let (kept_components, removed_components) = if params.filter_contours {
        filter_components(&mut weeds, width, height, min_area)
    } else {
        (0, 0)
    };
    let mut stats = stats(
        &boxes,
        &protection,
        &vegetation,
        &weeds,
        truth,
        kept_components,
        removed_components,
    );
    stats.gt_boxes = gt_boxes.len();
    stats.matched_boxes = matched_boxes;
    stats.extra_boxes = extra_boxes;
    stats.missed_boxes = missed_boxes;

    let frame = dataset::preview_from_rgba(base.clone(), source_width, source_height);
    let mut detection_canvas = base.clone();
    // У сегментатора показываем саму маску: иначе панель «Детектор» не
    // позволяет понять, почему защитная область уже рамки. Заливка слабая,
    // контур и рамка остаются читаемыми поверх листвы.
    let masked = regions.iter().any(|region| region.polygon.len() >= 3);
    if masked {
        let mut filled = vec![false; (width * height) as usize];
        for region in &regions {
            if region.polygon.len() >= 3 {
                fill_polygon(&mut filled, width, height, &region.polygon);
            }
        }
        detection_canvas = overlay(&detection_canvas, &filled, BOX_RGBA, 0.20);
        for region in &regions {
            if region.polygon.len() >= 3 {
                draw_polyline_on(&mut detection_canvas, &region.polygon, BOX_RGBA, 2);
            }
        }
    }
    draw_boxes_on(&mut detection_canvas, &boxes, BOX_RGBA, 2);
    if options.compare_detection {
        // Углы поверх полных рамок модели: совпадающие боксы не перекрывают
        // эталонную разметку полностью.
        draw_dashed_boxes_on(&mut detection_canvas, gt_boxes, GT_BOX_RGBA, 2);
    }
    let detection_panel =
        dataset::preview_from_rgba(detection_canvas, source_width, source_height);
    let protection_panel = dataset::preview_from_rgba(
        overlay(base, &protection, PROTECTION_RGBA, PROTECTION_ALPHA),
        source_width,
        source_height,
    );
    let vegetation_canvas = if options.hsv_mask_only {
        binary_mask(&vegetation, width, height)
    } else {
        overlay(base, &vegetation, VEGETATION_RGBA, VEGETATION_ALPHA)
    };
    let vegetation_panel =
        dataset::preview_from_rgba(vegetation_canvas, source_width, source_height);
    let weeds_canvas = if options.compare_weeds {
        match truth {
            Some(truth) => difference_overlay(base, &weeds, truth),
            None => overlay(base, &weeds, WEEDS_RGBA, WEEDS_ALPHA),
        }
    } else {
        overlay(base, &weeds, WEEDS_RGBA, WEEDS_ALPHA)
    };
    let weeds_panel = dataset::preview_from_rgba(weeds_canvas, source_width, source_height);

    Ok(StageSet {
        frame,
        detection: detection_panel,
        protection: protection_panel,
        vegetation: vegetation_panel,
        weeds: weeds_panel,
        width,
        height,
        stats,
        truth_mask: truth.is_some(),
        source,
    })
}

fn scaled_size(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    let scale = (max_side as f64 / width.max(height).max(1) as f64).min(1.0);
    (
        ((width as f64 * scale).round() as u32).max(1),
        ((height as f64 * scale).round() as u32).max(1),
    )
}

/// Детекции детектора или instance-сегментатора в пикселях предпросмотра,
/// уже отфильтрованные по порогу. У сегментатора вместе с рамкой приходит
/// полигон маски; если маска не пришла или повреждена, остаётся рамка.
fn detector_regions(
    output: &DetectorOutput,
    width: u32,
    height: u32,
    conf: f32,
) -> Vec<DetectorRegion> {
    let source_width = output.width.max(1) as f32;
    let source_height = output.height.max(1) as f32;
    let sx = width as f32 / source_width;
    let sy = height as f32 / source_height;
    output
        .tobacco_boxes(conf)
        .into_iter()
        .filter_map(|item| {
            let [x0, y0, x1, y1] = item.xyxy;
            if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
                return None;
            }
            let (left, right) = (x0.min(x1) * sx, x0.max(x1) * sx);
            let (top, bottom) = (y0.min(y1) * sy, y0.max(y1) * sy);
            if right <= left || bottom <= top {
                return None;
            }
            // Одна нечисловая точка делает полигон непригодным: выбрасывать её
            // из контура нельзя, иначе заливка поедет. Такая детекция
            // защищается прямоугольником.
            let polygon = if item.mask.len() >= 3
                && item
                    .mask
                    .iter()
                    .all(|[x, y]| x.is_finite() && y.is_finite())
            {
                item.mask
                    .iter()
                    .map(|[x, y]| (x * sx, y * sy))
                    .collect()
            } else {
                Vec::new()
            };
            Some(DetectorRegion {
                xyxy: (left, top, right, bottom),
                polygon,
            })
        })
        .collect()
}

/// Защитная область одной детекции без отступа: полигон маски, иначе рамка.
fn fill_region(mask: &mut [bool], width: u32, height: u32, region: &DetectorRegion) {
    if region.polygon.len() >= 3 {
        fill_polygon(mask, width, height, &region.polygon);
    } else {
        fill_box(mask, width, height, region.xyxy);
    }
}

fn fill_box(mask: &mut [bool], width: u32, height: u32, xyxy: (f32, f32, f32, f32)) {
    let (x0, y0, x1, y1) = xyxy;
    let left = x0.min(x1).floor().clamp(0.0, width as f32) as u32;
    let top = y0.min(y1).floor().clamp(0.0, height as f32) as u32;
    let right = x0.max(x1).ceil().clamp(0.0, width as f32) as u32;
    let bottom = y0.max(y1).ceil().clamp(0.0, height as f32) as u32;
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

/// Заливка полигона по правилу чётности на центрах пикселей: тот же результат,
/// что у бинарной маски сегментатора, уменьшенной до предпросмотра.
fn fill_polygon(mask: &mut [bool], width: u32, height: u32, points: &[(f32, f32)]) {
    if points.len() < 3 {
        return;
    }
    let min_y = points.iter().map(|(_, y)| *y).fold(f32::INFINITY, f32::min);
    let max_y = points
        .iter()
        .map(|(_, y)| *y)
        .fold(f32::NEG_INFINITY, f32::max);
    if !(min_y.is_finite() && max_y.is_finite()) {
        return;
    }
    let top = min_y.floor().clamp(0.0, height as f32) as u32;
    let bottom = max_y.ceil().clamp(0.0, height as f32) as u32;
    let mut crossings: Vec<f32> = Vec::new();
    for y in top..bottom {
        let scan = y as f32 + 0.5;
        crossings.clear();
        for index in 0..points.len() {
            let (x1, y1) = points[index];
            let (x2, y2) = points[(index + 1) % points.len()];
            // Полуоткрытое правило: вершина на строке разметки считается один
            // раз, поэтому горизонтальные рёбра не дают двойных пересечений.
            if (y1 <= scan && y2 > scan) || (y2 <= scan && y1 > scan) {
                let t = (scan - y1) / (y2 - y1);
                let x = x1 + t * (x2 - x1);
                if x.is_finite() {
                    crossings.push(x);
                }
            }
        }
        crossings.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for pair in crossings.chunks_exact(2) {
            let (left, right) = (pair[0], pair[1]);
            if !(left.is_finite() && right.is_finite()) || right <= left {
                continue;
            }
            let start = left.floor().clamp(0.0, width as f32) as u32;
            let end = right.ceil().clamp(0.0, width as f32) as u32;
            let row = (y * width) as usize;
            for x in start..end {
                let center = x as f32 + 0.5;
                if center >= left && center < right {
                    mask[row + x as usize] = true;
                }
            }
        }
    }
}

/// Расширение двоичной маски квадратом радиуса `radius`. Для рамок это в
/// точности прежний прямоугольник с полями p (floor(x0-p)…ceil(x1+p)), для
/// полигонов — та же маска, утолщённая на p во все стороны.
fn dilate_mask(mask: &[bool], width: u32, height: u32, radius: u32) -> Vec<bool> {
    let (w, h) = (width as usize, height as usize);
    if radius == 0 || w == 0 || h == 0 || mask.len() < w * h {
        return mask.to_vec();
    }
    let r = radius as usize;
    let mut horizontal = vec![false; mask.len()];
    let mut row = vec![false; w];
    for y in 0..h {
        let slice = &mask[y * w..(y + 1) * w];
        let mut count = slice[..=r.min(w - 1)]
            .iter()
            .filter(|value| **value)
            .count();
        for x in 0..w {
            row[x] = count > 0;
            if x + r + 1 < w && slice[x + r + 1] {
                count += 1;
            }
            if x >= r && slice[x - r] {
                count -= 1;
            }
        }
        horizontal[y * w..(y + 1) * w].copy_from_slice(&row);
    }
    let mut out = vec![false; mask.len()];
    let mut counts = vec![0usize; w];
    for yy in 0..=r.min(h - 1) {
        for x in 0..w {
            if horizontal[yy * w + x] {
                counts[x] += 1;
            }
        }
    }
    let mut column = vec![false; w];
    for y in 0..h {
        for x in 0..w {
            column[x] = counts[x] > 0;
        }
        out[y * w..(y + 1) * w].copy_from_slice(&column);
        if y + r + 1 < h {
            let add = (y + r + 1) * w;
            for x in 0..w {
                if horizontal[add + x] {
                    counts[x] += 1;
                }
            }
        }
        if y >= r {
            let remove = (y - r) * w;
            for x in 0..w {
                if horizontal[remove + x] {
                    counts[x] -= 1;
                }
            }
        }
    }
    out
}

/// HSV-маска по границам OpenCV: H 0…179, S и V 0…255, границы включительные.
fn vegetation_mask_from_hsv(hsv: &[(u8, u8, u8)], params: &PipelineParams) -> Vec<bool> {
    hsv.iter()
        .map(|(h, s, v)| {
            *h >= params.h_min
                && *h <= params.h_max
                && *s >= params.s_min
                && *v >= params.v_min
        })
        .collect()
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
    let mut stack: Vec<(u32, u32)> = Vec::new();
    let mut component: Vec<usize> = Vec::new();
    let mut kept = 0usize;
    let mut removed = 0usize;
    for start in 0..total {
        if !mask[start] || seen[start] {
            continue;
        }
        component.clear();
        stack.clear();
        let start_x = start as u32 % width;
        let start_y = start as u32 / width;
        stack.push((start_x, start_y));
        seen[start] = true;
        while let Some((x, y)) = stack.pop() {
            component.push((y * width + x) as usize);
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
                let next = (ny as u32 * width + nx as u32) as usize;
                if mask[next] && !seen[next] {
                    seen[next] = true;
                    stack.push((nx as u32, ny as u32));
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

/// Рамки табака из YOLO-разметки датасета в пикселях предпросмотра.
fn read_boxes(label: Option<&Path>, width: u32, height: u32) -> Vec<(f32, f32, f32, f32)> {
    let Some(label) = label else {
        return Vec::new();
    };
    let Ok(text) = fs::read_to_string(label) else {
        return Vec::new();
    };
    parse_boxes(&text, width, height)
}

/// Разбирает нормализованные YOLO-строки: обычные боксы и полигоны.
fn parse_boxes(text: &str, width: u32, height: u32) -> Vec<(f32, f32, f32, f32)> {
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

/// Контур маски сегментатора. Толщина задаётся квадратом вокруг каждой точки
/// отрезка: полигон приходит уже упрощённым, поэтому шаг вдоль ребра дешёвый.
fn draw_polyline_on(
    canvas: &mut RgbaImage,
    points: &[(f32, f32)],
    color: [u8; 3],
    thickness: u32,
) {
    if points.len() < 2 {
        return;
    }
    let color = Rgba([color[0], color[1], color[2], 255]);
    let half = (thickness.max(1) / 2) as i64;
    let max_x = canvas.width() as f32 + 1.0;
    let max_y = canvas.height() as f32 + 1.0;
    for index in 0..points.len() {
        let (x1, y1) = points[index];
        let (x2, y2) = points[(index + 1) % points.len()];
        if !(x1.is_finite()
            && y1.is_finite()
            && x2.is_finite()
            && y2.is_finite())
        {
            continue;
        }
        // Контур, вышедший за кадр, обрезаем по краям: иначе огромная
        // координата от повреждённой маски превратила бы шаг вдоль ребра в
        // миллиарды итераций.
        let (x1, y1) = (x1.clamp(-1.0, max_x), y1.clamp(-1.0, max_y));
        let (x2, y2) = (x2.clamp(-1.0, max_x), y2.clamp(-1.0, max_y));
        let (dx, dy) = (x2 - x1, y2 - y1);
        let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as u32;
        for step in 0..=steps {
            let t = step as f32 / steps as f32;
            let x = (x1 + dx * t).round() as i64;
            let y = (y1 + dy * t).round() as i64;
            for oy in -half..=half {
                for ox in -half..=half {
                    let (px, py) = (x + ox, y + oy);
                    if px >= 0 && py >= 0 && px < canvas.width() as i64 && py < canvas.height() as i64
                    {
                        put(canvas, px as u32, py as u32, color);
                    }
                }
            }
        }
    }
}

fn draw_boxes_on(
    canvas: &mut RgbaImage,
    boxes: &[(f32, f32, f32, f32)],
    color: [u8; 3],
    thickness: u32,
) {
    let color = Rgba([color[0], color[1], color[2], 255]);
    for (x0, y0, x1, y1) in boxes {
        let left = x0.min(*x1).floor().max(0.0) as u32;
        let top = y0.min(*y1).floor().max(0.0) as u32;
        let right = (x0.max(*x1).ceil() as u32).min(canvas.width());
        let bottom = (y0.max(*y1).ceil() as u32).min(canvas.height());
        if right <= left || bottom <= top {
            continue;
        }
        for offset in 0..thickness {
            for x in left..right {
                put(canvas, x, top + offset, color);
                put(canvas, x, bottom.saturating_sub(1 + offset), color);
            }
            for y in top..bottom {
                put(canvas, left + offset, y, color);
                put(canvas, right.saturating_sub(1 + offset), y, color);
            }
        }
    }
}

/// Штриховая эталонная рамка: даже при почти полном совпадении с рамкой
/// модели видно, что это отдельная разметка, а не украшение предсказания.
fn draw_dashed_boxes_on(
    canvas: &mut RgbaImage,
    boxes: &[(f32, f32, f32, f32)],
    color: [u8; 3],
    thickness: u32,
) {
    let color = Rgba([color[0], color[1], color[2], 255]);
    let dash = (canvas.width() / 70).clamp(5, 12);
    let gap = (dash / 2).max(3);
    for (x0, y0, x1, y1) in boxes {
        let left = x0.min(*x1).floor().max(0.0) as u32;
        let top = y0.min(*y1).floor().max(0.0) as u32;
        let right = (x0.max(*x1).ceil() as u32).min(canvas.width());
        let bottom = (y0.max(*y1).ceil() as u32).min(canvas.height());
        if right <= left || bottom <= top {
            continue;
        }
        for offset in 0..thickness {
            let mut x = left;
            while x < right {
                for px in x..(x + dash).min(right) {
                    put(canvas, px, top + offset, color);
                    put(canvas, px, bottom.saturating_sub(1 + offset), color);
                }
                x += dash + gap;
            }
            let mut y = top;
            while y < bottom {
                for py in y..(y + dash).min(bottom) {
                    put(canvas, left + offset, py, color);
                    put(canvas, right.saturating_sub(1 + offset), py, color);
                }
                y += dash + gap;
            }
        }
    }
}

/// Пересечение рамок по площади (IoU).
fn box_iou(left: (f32, f32, f32, f32), right: (f32, f32, f32, f32)) -> f32 {
    let (lx0, ly0, lx1, ly1) = left;
    let (rx0, ry0, rx1, ry1) = right;
    let lx0 = lx0.min(lx1);
    let ly0 = ly0.min(ly1);
    let lx1 = lx0.max(lx1);
    let ly1 = ly0.max(ly1);
    let rx0 = rx0.min(rx1);
    let ry0 = ry0.min(ry1);
    let rx1 = rx0.max(rx1);
    let ry1 = ry0.max(ry1);
    let width = (lx1.min(rx1) - lx0.max(rx0)).max(0.0);
    let height = (ly1.min(ry1) - ly0.max(ry0)).max(0.0);
    let intersection = width * height;
    let left_area = (lx1 - lx0).max(0.0) * (ly1 - ly0).max(0.0);
    let right_area = (rx1 - rx0).max(0.0) * (ry1 - ry0).max(0.0);
    let union = left_area + right_area - intersection;
    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

/// Жадное сопоставление рамок модели с эталоном при IoU ≥ 0.5.
fn match_boxes(
    predicted: &[(f32, f32, f32, f32)],
    truth: &[(f32, f32, f32, f32)],
) -> (usize, usize, usize) {
    let mut used = vec![false; truth.len()];
    let mut matched = 0;
    for box_ in predicted {
        let mut best_index = None;
        let mut best_iou = 0.5;
        for (index, gt) in truth.iter().enumerate() {
            if used[index] {
                continue;
            }
            let iou = box_iou(*box_, *gt);
            if iou >= best_iou {
                best_iou = iou;
                best_index = Some(index);
            }
        }
        if let Some(index) = best_index {
            used[index] = true;
            matched += 1;
        }
    }
    (
        matched,
        predicted.len().saturating_sub(matched),
        truth.len().saturating_sub(matched),
    )
}

/// Разница предсказанной и эталонной масок сорняков: зелёный — совпало,
/// красный — лишнее, синий — пропущено.
fn difference_overlay(base: &RgbaImage, weeds: &[bool], truth: &[u8]) -> RgbaImage {
    let mut canvas = base.clone();
    let keep = 1.0 - DIFF_ALPHA;
    let data: &mut [u8] = canvas.as_mut();
    for (index, pixel) in data.chunks_exact_mut(4).enumerate() {
        let predicted = weeds.get(index).copied().unwrap_or(false);
        let truth_weed = truth.get(index).copied().unwrap_or(0) == CLASS_WEED;
        let Some(color) = difference_color(predicted, truth_weed) else {
            continue;
        };
        for channel in 0..3 {
            pixel[channel] = (keep * pixel[channel] as f32 + DIFF_ALPHA * color[channel] as f32)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    canvas
}

fn difference_color(predicted: bool, truth_weed: bool) -> Option<[u8; 3]> {
    match (predicted, truth_weed) {
        (true, true) => Some(DIFF_TP_RGBA),
        (true, false) => Some(DIFF_FP_RGBA),
        (false, true) => Some(DIFF_FN_RGBA),
        (false, false) => None,
    }
}

fn overlay(base: &RgbaImage, mask: &[bool], color: [u8; 3], alpha: f32) -> RgbaImage {
    let mut canvas = base.clone();
    let keep = 1.0 - alpha;
    let tint = [
        alpha * color[0] as f32,
        alpha * color[1] as f32,
        alpha * color[2] as f32,
    ];
    let data: &mut [u8] = canvas.as_mut();
    for (index, pixel) in data.chunks_exact_mut(4).enumerate() {
        if !mask.get(index).copied().unwrap_or(false) {
            continue;
        }
        for channel in 0..3 {
            pixel[channel] = (keep * pixel[channel] as f32 + tint[channel])
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    canvas
}

/// Чёрно-белая маска: белое — пиксель проходит HSV-порог, чёрное — нет.
fn binary_mask(mask: &[bool], width: u32, height: u32) -> RgbaImage {
    let mut canvas = RgbaImage::new(width, height);
    let data: &mut [u8] = canvas.as_mut();
    for (pixel, on) in data.chunks_exact_mut(4).zip(mask.iter()) {
        let value = if *on { 255 } else { 0 };
        pixel.copy_from_slice(&[value, value, value, 255]);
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
            conf: 2.0,
            h_min: 200,
            h_max: 10,
            s_min: 255,
            padding: 999,
            ..PipelineParams::default()
        }
        .sanitized();
        assert_eq!(params.conf, 0.99);
        assert_eq!(params.h_min, 179);
        assert_eq!(params.h_max, 179);
        assert_eq!(params.s_min, 255);
        assert_eq!(params.padding, 128);
    }

    #[test]
    fn green_pixels_pass_the_default_threshold() {
        let base = RgbaImage::from_pixel(2, 1, Rgba([40, 160, 60, 255]));
        let hsv: Vec<_> = base
            .pixels()
            .map(|pixel| rgb_to_hsv(pixel[0], pixel[1], pixel[2]))
            .collect();
        let mask = vegetation_mask_from_hsv(&hsv, &PipelineParams::default());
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
        fill_box(&mut mask, 10, 10, (2.0, 2.0, 4.0, 4.0));
        let padded = dilate_mask(&mask, 10, 10, 2);
        assert!(padded[0]);
        assert!(padded[5 * 10 + 5]);
        assert!(!padded[9 * 10 + 9]);
        // Отступ не расширяет кадр: маска остаётся тех же размеров.
        assert_eq!(padded.len(), 100);
    }

    #[test]
    fn polygon_fill_is_inside_the_contour_only() {
        let (width, height) = (11u32, 11u32);
        let mut mask = vec![false; 121];
        let diamond = [(5.0, 1.0), (9.0, 5.0), (5.0, 9.0), (1.0, 5.0)];
        fill_polygon(&mut mask, width, height, &diamond);
        assert!(mask[5 * 11 + 5], "центр ромба");
        assert!(mask[5 * 11 + 6], "пиксель внутри ромба");
        assert!(!mask[1 * 11 + 1], "угол рамки не должен заливаться");
        assert!(!mask[1 * 11 + 9], "угол рамки не должен заливаться");
    }

    #[test]
    fn protection_polygon_wins_over_its_box() {
        let region = DetectorRegion {
            xyxy: (1.0, 1.0, 9.0, 9.0),
            polygon: vec![(5.0, 1.0), (9.0, 5.0), (5.0, 9.0), (1.0, 5.0)],
        };
        let mut mask = vec![false; 100];
        fill_region(&mut mask, 10, 10, &region);
        assert!(mask[5 * 10 + 5], "центр маски");
        assert!(!mask[1 * 10 + 1], "вне полигона, но внутри рамки");
        assert!(!mask[8 * 10 + 8], "вне полигона, но внутри рамки");
    }

    #[test]
    fn mask_polygons_are_scaled_and_padded() {
        let output = DetectorOutput {
            width: 100,
            height: 100,
            boxes: vec![DetectorBox {
                class_id: 0,
                label: "tobacco".into(),
                score: 0.9,
                xyxy: [20.0, 20.0, 60.0, 60.0],
                mask: vec![[40.0, 20.0], [60.0, 40.0], [40.0, 60.0], [20.0, 40.0]],
            }],
            ..DetectorOutput::default()
        };
        let regions = detector_regions(&output, 50, 50, 0.25);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].xyxy, (10.0, 10.0, 30.0, 30.0));
        assert_eq!(regions[0].polygon.len(), 4);
        assert_eq!(regions[0].polygon[1], (30.0, 20.0));

        let mut mask = vec![false; 2500];
        fill_region(&mut mask, 50, 50, &regions[0]);
        assert!(mask[20 * 50 + 20], "центр уменьшенного полигона");
        assert!(!mask[11 * 50 + 11], "угол уменьшенной рамки");
        let padded = dilate_mask(&mask, 50, 50, 2);
        assert!(padded[20 * 50 + 8], "отступ вокруг маски, а не рамки");
        assert!(output.masks_at(0.25) == 1);
    }

    #[test]
    fn detection_without_mask_falls_back_to_box() {
        let output = DetectorOutput {
            width: 10,
            height: 10,
            boxes: vec![DetectorBox {
                class_id: 0,
                label: "tobacco".into(),
                score: 0.9,
                xyxy: [2.0, 2.0, 6.0, 6.0],
                mask: vec![[2.0, 2.0], [f32::NAN, 4.0], [6.0, 2.0]],
            }],
            ..DetectorOutput::default()
        };
        let regions = detector_regions(&output, 10, 10, 0.25);
        assert_eq!(regions.len(), 1);
        assert!(regions[0].polygon.is_empty(), "битая маска отброшена");
        assert_eq!(regions[0].xyxy, (2.0, 2.0, 6.0, 6.0));
        assert_eq!(output.masks_at(0.25), 0);
    }

    #[test]
    fn detector_boxes_are_filtered_by_class_and_confidence() {
        let output = DetectorOutput {
            model_id: "yolov8n".into(),
            width: 100,
            height: 100,
            boxes: vec![
                DetectorBox {
                    class_id: 0,
                    label: "tobacco".into(),
                    score: 0.8,
                    xyxy: [10.0, 10.0, 40.0, 40.0],
                    mask: Vec::new(),
                },
                DetectorBox {
                    class_id: 0,
                    label: "tobacco".into(),
                    score: 0.2,
                    xyxy: [50.0, 50.0, 80.0, 80.0],
                    mask: Vec::new(),
                },
                DetectorBox {
                    class_id: 1,
                    label: "person".into(),
                    score: 0.9,
                    xyxy: [0.0, 0.0, 10.0, 10.0],
                    mask: Vec::new(),
                },
            ],
            ..DetectorOutput::default()
        };
        let regions = detector_regions(&output, 200, 200, 0.25);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].xyxy, (20.0, 20.0, 80.0, 80.0));
        assert_eq!(output.count_at(0.25), 1);
    }

    #[test]
    fn binary_mask_is_black_and_white() {
        let mask = vec![true, false, true, false];
        let image = binary_mask(&mask, 2, 2);
        assert_eq!(image.get_pixel(0, 0)[0], 255);
        assert_eq!(image.get_pixel(1, 0)[0], 0);
        assert_eq!(image.get_pixel(0, 1)[0], 255);
    }

    #[test]
    fn cached_source_is_used_after_the_file_disappears() {
        let path = std::env::temp_dir().join(format!(
            "visual_app_pipeline_source_{}.png",
            std::process::id()
        ));
        let label_path = std::env::temp_dir().join(format!(
            "visual_app_pipeline_source_{}.txt",
            std::process::id()
        ));
        let mask_path = std::env::temp_dir().join(format!(
            "visual_app_pipeline_source_{}_mask.png",
            std::process::id()
        ));
        let canvas = RgbaImage::from_pixel(8, 6, Rgba([40, 160, 60, 255]));
        canvas.save(&path).expect("временный кадр");
        std::fs::write(&label_path, "0 0.50 0.50 0.50 0.50\n").expect("временный label");
        RgbaImage::from_pixel(8, 6, Rgba([2, 2, 2, 255]))
            .save(&mask_path)
            .expect("временная маска");
        let sample = PipelineSample {
            item: DatasetImage {
                image: path.clone(),
                label: Some(label_path.clone()),
                mask: Some(mask_path.clone()),
                boxes: 0,
                polygons: 0,
            },
        };
        let first = render(
            &sample,
            PipelineParams::default(),
            None,
            StageOptions::default(),
            STAGE_MAX_SIDE,
            None,
        )
        .expect("первый рендер");
        assert_eq!(first.stats.gt_boxes, 1);
        assert!(first.truth_mask);

        // Если кэш не используется, второй рендер упадёт на открытии файла.
        for file in [&path, &label_path, &mask_path] {
            std::fs::remove_file(file).expect("удаление временного файла");
        }
        let second = render(
            &sample,
            PipelineParams::default(),
            None,
            StageOptions {
                hsv_mask_only: true,
                compare_detection: true,
                compare_weeds: true,
            },
            STAGE_MAX_SIDE,
            Some(&first.source),
        )
        .expect("рендер из кэша");
        assert_eq!(second.source.path, path);
        assert_eq!(second.source.base.dimensions(), (8, 6));
        assert_eq!(second.stats.gt_boxes, 1);
        assert!(second.truth_mask);
    }

    #[test]
    fn focus_resolution_rebuilds_the_source_cache() {
        let path = std::env::temp_dir().join(format!(
            "visual_app_pipeline_focus_{}.png",
            std::process::id()
        ));
        let canvas = RgbaImage::from_pixel(1000, 500, Rgba([40, 160, 60, 255]));
        canvas.save(&path).expect("временный кадр");
        let sample = PipelineSample {
            item: DatasetImage {
                image: path.clone(),
                label: None,
                mask: None,
                boxes: 0,
                polygons: 0,
            },
        };
        let row = render(
            &sample,
            PipelineParams::default(),
            None,
            StageOptions::default(),
            STAGE_MAX_SIDE,
            None,
        )
        .expect("ряд из пяти карточек");
        assert_eq!(row.source.max_side, STAGE_MAX_SIDE);
        assert_eq!(row.source.base.dimensions(), (400, 200));

        let focused = render(
            &sample,
            PipelineParams::default(),
            None,
            StageOptions::default(),
            FOCUS_MAX_SIDE,
            Some(&row.source),
        )
        .expect("панель в фокусе");
        assert_eq!(focused.source.max_side, FOCUS_MAX_SIDE);
        assert_eq!(focused.source.base.dimensions(), (900, 450));
        std::fs::remove_file(&path).expect("удаление временного кадра");
    }

    #[test]
    fn comparison_is_disabled_by_default() {
        let options = StageOptions::default();
        assert!(!options.compare_detection);
        assert!(!options.compare_weeds);
        assert!(!options.hsv_mask_only);
    }

    #[test]
    fn reference_boxes_are_parsed_from_yolo_labels() {
        let text = "0 0.50 0.50 0.20 0.40\n1 0.10 0.10 0.20 0.20\n";
        let boxes = parse_boxes(text, 100, 200);
        assert_eq!(boxes.len(), 1);
        let (x0, y0, x1, y1) = boxes[0];
        assert!((x0 - 40.0).abs() < 1e-4);
        assert!((y0 - 60.0).abs() < 1e-4);
        assert!((x1 - 60.0).abs() < 1e-4);
        assert!((y1 - 140.0).abs() < 1e-4);
    }

    #[test]
    fn boxes_are_matched_by_iou() {
        let a = (0.0, 0.0, 10.0, 10.0);
        let b = (0.0, 0.0, 10.0, 10.0);
        let c = (20.0, 20.0, 30.0, 30.0);
        assert!((box_iou(a, b) - 1.0).abs() < 1e-6);
        assert_eq!(box_iou(a, c), 0.0);
        assert_eq!(match_boxes(&[a], &[b]), (1, 0, 0));
        assert_eq!(match_boxes(&[a], &[]), (0, 1, 0));
        assert_eq!(match_boxes(&[], &[b]), (0, 0, 1));
        assert_eq!(match_boxes(&[a, c], &[b]), (1, 1, 0));
    }

    #[test]
    fn difference_colors_mark_tp_fp_and_fn() {
        assert_eq!(difference_color(true, true), Some(DIFF_TP_RGBA));
        assert_eq!(difference_color(true, false), Some(DIFF_FP_RGBA));
        assert_eq!(difference_color(false, true), Some(DIFF_FN_RGBA));
        assert_eq!(difference_color(false, false), None);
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
