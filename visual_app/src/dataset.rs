//! Просмотр датасета: поиск изображений, разметки и масок и отрисовка предпросмотра.
//!
//! Страница «Датасет» не запускает Python: YAML и списки разбиений читаются
//! напрямую, а предпросмотр собирается в фоновом потоке и передаётся в интерфейс
//! как `RenderImage`. Поэтому переключение боксов и масок не зависит от моста.

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gpui::{
    Pixels, RenderImage, ScrollStrategy, UniformListScrollHandle, point, px,
};
use image::{
    DynamicImage, Frame, GenericImageView, Rgba, RgbaImage, imageops::FilterType,
};

pub const IMAGE_SUFFIXES: [&str; 8] =
    [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"];

/// Сколько карточек в строке галереи и какая у строки высота.
pub const GALLERY_COLUMNS: usize = 2;
pub const GALLERY_ROW_HEIGHT: f32 = 360.0;
/// Объединённая выборка для прокрутки всего датасета.
pub const ALL_SPLIT_NAME: &str = "все";

/// Длинная сторона предпросмотра: дальше изображение всё равно ужимается окном.
pub const PREVIEW_MAX_SIDE: u32 = 1280;
const MASK_ALPHA: f32 = 0.55;
const BOX_THICKNESS: u32 = 2;
const MAX_WARNINGS: usize = 6;

/// Цвета совпадают с ноутбуком ревизии датасета: табак — красный, сорняки — зелёный.
pub const TOBACCO_RGB: [u8; 3] = [255, 51, 51];
pub const WEED_RGB: [u8; 3] = [26, 230, 51];
pub const BOX_RGB: [u8; 3] = [255, 214, 48];

const CLASS_COLORS: [[u8; 3]; 8] = [
    [255, 214, 48],
    [26, 230, 51],
    [255, 51, 51],
    [96, 165, 250],
    [192, 132, 252],
    [251, 191, 36],
    [45, 212, 191],
    [244, 114, 182],
];

/// Палитра предсказаний отделена от цветов разметки: голубые рамки модели
/// не путаются с жёлтыми боксами и красной/зелёной обучающей маской.
const PREDICTION_COLORS: [[u8; 3]; 8] = [
    [56, 189, 248],
    [232, 121, 249],
    [251, 146, 60],
    [163, 230, 53],
    [244, 114, 182],
    [45, 212, 191],
    [250, 204, 21],
    [148, 163, 184],
];

/// Одно изображение выборки и найденные рядом с ним файлы разметки.
#[derive(Clone, Debug)]
pub struct DatasetImage {
    pub image: PathBuf,
    pub label: Option<PathBuf>,
    pub mask: Option<PathBuf>,
    pub boxes: usize,
    pub polygons: usize,
}

impl DatasetImage {
    pub fn name(&self) -> String {
        self.image
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.image.display().to_string())
    }
}

#[derive(Clone, Debug)]
pub struct SplitData {
    pub name: String,
    pub images: Arc<Vec<DatasetImage>>,
}

impl SplitData {
    pub fn count(&self) -> usize {
        self.images.len()
    }
}

/// Разобранный датасет: корень, классы и выборки.
#[derive(Clone, Debug)]
pub struct DatasetData {
    pub root: PathBuf,
    pub class_names: Vec<String>,
    pub splits: Vec<SplitData>,
    /// Значения пикселей, которые встречаются в найденных масках (без фона).
    pub mask_classes: Vec<u8>,
    pub warnings: Vec<String>,
}

impl DatasetData {
    pub fn total_images(&self) -> usize {
        if let Some(all) = self
            .splits
            .iter()
            .find(|split| split.name == ALL_SPLIT_NAME)
        {
            return all.count();
        }
        self.splits.iter().map(SplitData::count).sum()
    }

    pub fn split_index(&self, name: &str) -> Option<usize> {
        self.splits.iter().position(|split| split.name == name)
    }

    /// Подпись класса маски: имя из data.yaml, затем известные семантические
    /// классы ревизии, затем номер.
    pub fn mask_class_label(&self, class: u8) -> String {
        if let Some(name) = (class as usize)
            .checked_sub(1)
            .and_then(|index| self.class_names.get(index))
        {
            return name.clone();
        }
        match class {
            1 => "табак".to_string(),
            2 => "сорняк".to_string(),
            other => format!("класс {other}"),
        }
    }
}

/// Сколько классов масок можно включать и выключать по отдельности.
pub const MASK_CLASS_LIMIT: usize = 64;

/// Набор классов масок: бит на значение пикселя.
///
/// Используется как набор скрытых классов: неизвестное значение (например,
/// класс из непросмотренной маски) остаётся видимым, а не пропадает молча.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub struct MaskClassSet(u64);

impl MaskClassSet {
    pub fn contains(self, class: usize) -> bool {
        class < MASK_CLASS_LIMIT && (self.0 >> class) & 1 == 1
    }

    pub fn toggle(&mut self, class: usize) {
        if class < MASK_CLASS_LIMIT {
            self.0 ^= 1 << class;
        }
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, Default)]
pub struct PreviewOptions {
    pub boxes: bool,
    pub masks: bool,
    /// Классы масок, которые не нужно рисовать.
    pub hidden_mask_classes: MaskClassSet,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct PreviewKey {
    pub image: PathBuf,
    pub options: PreviewOptions,
}

/// Готовый предпросмотр, который можно отдать в `img(...)`.
#[derive(Debug)]
pub struct PreviewImage {
    pub image: Arc<RenderImage>,
    pub source_width: u32,
    pub source_height: u32,
}

#[derive(Default)]
pub enum LoadState {
    #[default]
    Empty,
    Loading,
    Ready(DatasetData),
    Failed(String),
}

/// Состояние одной карточки галереи.
#[derive(Clone, Debug)]
pub enum PreviewSlot {
    Loading,
    Ready {
        image: Arc<RenderImage>,
        source_width: u32,
        source_height: u32,
    },
    Failed(String),
}

/// Состояние страницы: загруженный датасет, выборка, кэш карточек и переключатели.
pub struct Browser {
    pub state: LoadState,
    pub split: usize,
    pub show_boxes: bool,
    pub show_masks: bool,
    /// Какие классы масок скрыты; по умолчанию видны все.
    pub hidden_mask_classes: MaskClassSet,
    /// Готовые карточки для текущих переключателей.
    pub previews: HashMap<PreviewKey, PreviewSlot>,
    /// Какие строки галереи сейчас видны; обновляет сама галерея.
    pub visible_shared: Arc<Mutex<Range<usize>>>,
    /// Прокрутка галереи: по ней считаются ползунок и перетаскивание.
    pub gallery_scroll: UniformListScrollHandle,
    last_scroll: Pixels,
    scrollable: bool,
}

impl Default for Browser {
    fn default() -> Self {
        Self {
            state: LoadState::Empty,
            split: 0,
            show_boxes: true,
            show_masks: true,
            hidden_mask_classes: MaskClassSet::default(),
            previews: HashMap::new(),
            visible_shared: Arc::new(Mutex::new(0..GALLERY_COLUMNS)),
            gallery_scroll: UniformListScrollHandle::new(),
            last_scroll: px(0.0),
            scrollable: false,
        }
    }
}

impl Browser {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn begin_loading(&mut self) {
        *self = Self {
            state: LoadState::Loading,
            ..Self::default()
        };
    }

    pub fn set_data(&mut self, data: DatasetData) {
        self.split = data
            .split_index(ALL_SPLIT_NAME)
            .or_else(|| data.split_index("val"))
            .or_else(|| data.split_index("valid"))
            .or_else(|| data.split_index("train"))
            .unwrap_or(0);
        self.state = LoadState::Ready(data);
        self.hidden_mask_classes = MaskClassSet::default();
        self.previews.clear();
        self.reset_visible();
        self.scroll_to_top();
    }

    pub fn fail(&mut self, message: String) {
        self.state = LoadState::Failed(message);
        self.previews.clear();
    }

    pub fn data(&self) -> Option<&DatasetData> {
        match &self.state {
            LoadState::Ready(data) => Some(data),
            _ => None,
        }
    }

    pub fn split(&self) -> Option<&SplitData> {
        self.data().and_then(|data| data.splits.get(self.split))
    }

    pub fn options(&self) -> PreviewOptions {
        PreviewOptions {
            boxes: self.show_boxes,
            masks: self.show_masks,
            hidden_mask_classes: self.hidden_mask_classes,
        }
    }

    /// Виден ли класс маски: скрытые классы не рисуются.
    pub fn mask_class_visible(&self, class: u8) -> bool {
        !self.hidden_mask_classes.contains(class as usize)
    }

    pub fn toggle_mask_class(&mut self, class: u8) {
        self.hidden_mask_classes.toggle(class as usize);
    }

    pub fn show_all_mask_classes(&mut self) {
        self.hidden_mask_classes = MaskClassSet::default();
    }

    pub fn visible_rows(&self) -> Range<usize> {
        self.visible_shared
            .lock()
            .map(|visible| visible.clone())
            .unwrap_or(0..GALLERY_COLUMNS)
    }

    pub fn reset_visible(&self) {
        if let Ok(mut visible) = self.visible_shared.lock() {
            *visible = 0..GALLERY_COLUMNS;
        }
    }

    pub fn scroll_to_top(&mut self) {
        self.gallery_scroll
            .0
            .borrow()
            .base_handle
            .set_offset(point(px(0.0), px(0.0)));
        self.gallery_scroll
            .scroll_to_item(0, ScrollStrategy::Top);
        self.last_scroll = px(0.0);
        self.scrollable = false;
    }

    /// Изменилась ли прокрутка или доступность ползунка: нужно перерисовать.
    pub fn scroll_changed(&mut self) -> bool {
        let scrollable = scroll_metrics(&self.gallery_scroll).is_some();
        let offset = self.gallery_scroll.0.borrow().base_handle.offset().y;
        let changed = offset != self.last_scroll || scrollable != self.scrollable;
        self.last_scroll = offset;
        self.scrollable = scrollable;
        changed
    }

    /// Доля высоты списка под указателем. Координаты — оконные.
    pub fn scroll_fraction_at(&self, y: Pixels) -> Option<f32> {
        let state = self.gallery_scroll.0.borrow();
        let bounds = state.base_handle.bounds();
        if bounds.size.height <= px(0.0) {
            return None;
        }
        Some(((y - bounds.top()) / bounds.size.height).clamp(0.0, 1.0))
    }

    /// Прокручивает список к доле содержимого.
    pub fn scroll_to_fraction(&self, fraction: f32) {
        let state = self.gallery_scroll.0.borrow();
        let Some(size) = state.last_item_size else {
            return;
        };
        let viewport = size.item.height / px(1.0);
        let content = size.contents.height / px(1.0);
        let max = (content - viewport).max(0.0);
        let amount = fraction.clamp(0.0, 1.0) * max;
        state
            .base_handle
            .set_offset(point(px(0.0), px(-amount)));
    }

    pub fn has_preview(&self, key: &PreviewKey) -> bool {
        self.previews.contains_key(key)
    }

    pub fn mark_loading(&mut self, key: PreviewKey) {
        self.previews.insert(key, PreviewSlot::Loading);
    }

    pub fn finish_preview(&mut self, key: PreviewKey, preview: PreviewImage) {
        if matches!(self.previews.get(&key), Some(PreviewSlot::Loading)) {
            self.previews.insert(
                key,
                PreviewSlot::Ready {
                    image: preview.image,
                    source_width: preview.source_width,
                    source_height: preview.source_height,
                },
            );
        }
    }

    pub fn fail_preview(&mut self, key: PreviewKey, message: String) {
        if matches!(self.previews.get(&key), Some(PreviewSlot::Loading)) {
            self.previews.insert(key, PreviewSlot::Failed(message));
        }
    }

    /// Убирает все карточки; готовые изображения возвращаются, чтобы освободить текстуры.
    pub fn clear_previews(&mut self) -> Vec<Arc<RenderImage>> {
        let mut images = Vec::new();
        for (_, slot) in self.previews.drain() {
            if let PreviewSlot::Ready { image, .. } = slot {
                images.push(image);
            }
        }
        images
    }

    /// Оставляет только карточки из окна видимости.
    pub fn evict_outside(&mut self, keep: &HashSet<PathBuf>) -> Vec<Arc<RenderImage>> {
        let remove: Vec<PreviewKey> = self
            .previews
            .keys()
            .filter(|key| !keep.contains(&key.image))
            .cloned()
            .collect();
        let mut images = Vec::new();
        for key in remove {
            if let Some(PreviewSlot::Ready { image, .. }) = self.previews.remove(&key) {
                images.push(image);
            }
        }
        images
    }

    pub fn select_split(&mut self, index: usize) -> bool {
        let exists = self
            .data()
            .map(|data| index < data.splits.len())
            .unwrap_or(false);
        if !exists || self.split == index {
            return false;
        }
        self.split = index;
        self.reset_visible();
        self.scroll_to_top();
        true
    }
}

/// Доля прокрутки и относительная высота ползунка.
pub fn scroll_metrics(handle: &UniformListScrollHandle) -> Option<(f32, f32)> {
    let state = handle.0.borrow();
    let size = state.last_item_size?;
    let viewport = size.item.height / px(1.0);
    let content = size.contents.height / px(1.0);
    let max = (content - viewport).max(0.0);
    if max <= 1.0 {
        return None;
    }
    let offset = -(state.base_handle.offset().y / px(1.0));
    let fraction = (offset / max).clamp(0.0, 1.0);
    let thumb = (viewport / content).clamp(0.06, 1.0);
    Some((fraction, thumb))
}

// --- загрузка датасета ---

pub fn load(source: &Path) -> Result<DatasetData, String> {
    let source = source.to_path_buf();
    if !source.exists() {
        return Err(format!("Путь не найден: {}", source.display()));
    }
    let (yaml, root) = resolve_source(&source)?;
    let labels_dir = root.join("labels");
    let mut warnings = Vec::new();
    let mut splits = build_splits(&yaml, &root, &labels_dir, &mut warnings);
    if splits.is_empty() {
        splits = infer_splits(&root, &labels_dir, &mut warnings);
    }
    if splits.is_empty() {
        return Err(format!(
            "В датасете не найдено изображений: {}",
            root.display()
        ));
    }
    append_all_split(&mut splits);
    let mask_classes = scan_mask_classes(&splits);
    Ok(DatasetData {
        root,
        class_names: yaml.class_names(),
        splits,
        mask_classes,
        warnings,
    })
}

/// Сколько масок читать при поиске классов: полный проход по тысячам файлов
/// заметно задерживает открытие страницы, а классы в разметке одного датасета
/// совпадают почти всегда.
const MASK_CLASS_SCAN_LIMIT: usize = 128;

/// Значения масок, встречающиеся в выборках; 255 считается бинарным объектом.
fn scan_mask_classes(splits: &[SplitData]) -> Vec<u8> {
    let mut seen = HashSet::new();
    let mut paths = Vec::new();
    for split in splits {
        for image in split.images.iter() {
            if let Some(mask) = image.mask.as_ref() {
                if seen.insert(mask.clone()) {
                    paths.push(mask.clone());
                }
            }
        }
    }
    paths.sort();
    let stride = if paths.len() > MASK_CLASS_SCAN_LIMIT {
        paths.len().div_ceil(MASK_CLASS_SCAN_LIMIT)
    } else {
        1
    };
    let mut classes = std::collections::BTreeSet::new();
    for path in paths.iter().step_by(stride) {
        let Ok(mask) = image::open(path) else {
            continue;
        };
        if let DynamicImage::ImageLuma8(buffer) = mask {
            for pixel in buffer.pixels() {
                let class = mask_class_from_value(pixel[0]);
                if class > 0 && class < MASK_CLASS_LIMIT {
                    classes.insert(class as u8);
                }
            }
        }
    }
    classes.into_iter().collect()
}

/// Добавляет объединённую выборку, чтобы можно было прокрутить весь датасет.
fn append_all_split(splits: &mut Vec<SplitData>) {
    if splits.len() < 2 || splits.iter().any(|split| split.name == ALL_SPLIT_NAME) {
        return;
    }
    let mut seen = HashSet::new();
    let mut images = Vec::new();
    for split in splits.iter() {
        for image in split.images.iter() {
            if seen.insert(image.image.clone()) {
                images.push(image.clone());
            }
        }
    }
    splits.push(SplitData {
        name: ALL_SPLIT_NAME.to_string(),
        images: Arc::new(images),
    });
}

fn resolve_source(source: &Path) -> Result<(DataYaml, PathBuf), String> {
    if source.is_dir() {
        for name in ["data.yaml", "data.yml"] {
            let candidate = source.join(name);
            if candidate.is_file() {
                let yaml = read_yaml(&candidate)?;
                let root = dataset_root(&candidate, &yaml);
                return Ok((yaml, root));
            }
        }
        return Ok((DataYaml::default(), canonical_or(source.to_path_buf())));
    }
    let extension = lower_extension(source);
    if extension == "yaml" || extension == "yml" {
        let yaml = read_yaml(source)?;
        let root = dataset_root(source, &yaml);
        return Ok((yaml, root));
    }
    if extension == "txt" || extension == "lst" {
        // Разрешаем открыть один список изображений как датасет из одной выборки.
        let list_path = canonical_or(source.to_path_buf());
        let root = list_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let mut yaml = DataYaml::default();
        yaml.splits
            .push(("train".into(), list_path.to_string_lossy().into_owned()));
        return Ok((yaml, root));
    }
    Err("Выберите data.yaml, каталог датасета или файл со списком изображений".into())
}

fn read_yaml(path: &Path) -> Result<DataYaml, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("Не удалось прочитать {}: {error}", path.display()))?;
    Ok(parse_data_yaml(&text))
}

fn dataset_root(yaml_path: &Path, yaml: &DataYaml) -> PathBuf {
    let parent = yaml_path.parent().unwrap_or_else(|| Path::new("."));
    let base = match yaml.path.as_deref().map(str::trim).filter(|value| !value.is_empty()) {
        Some(value) => {
            let path = PathBuf::from(value);
            if path.is_absolute() {
                path
            } else {
                parent.join(path)
            }
        }
        None => parent.to_path_buf(),
    };
    canonical_or(base)
}

fn build_splits(
    yaml: &DataYaml,
    root: &Path,
    labels_dir: &Path,
    warnings: &mut Vec<String>,
) -> Vec<SplitData> {
    let mut splits = Vec::new();
    for name in ["train", "val", "test"] {
        let entries: Vec<&str> = yaml
            .splits
            .iter()
            .filter(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
            .collect();
        if entries.is_empty() {
            continue;
        }
        let mut images = Vec::new();
        for entry in entries {
            collect_entry(entry, root, &mut images, warnings);
        }
        if images.is_empty() {
            warn(warnings, format!("Выборка «{name}» пуста или не найдена"));
            continue;
        }
        splits.push(make_split(name, images, root, labels_dir));
    }
    splits
}

fn infer_splits(
    root: &Path,
    labels_dir: &Path,
    warnings: &mut Vec<String>,
) -> Vec<SplitData> {
    let mut splits: Vec<SplitData> = Vec::new();

    for name in ["train", "val", "valid", "test"] {
        let key = if name == "valid" { "val" } else { name };
        if splits.iter().any(|split| split.name == key) {
            continue;
        }
        let file = root.join(format!("{name}.txt"));
        if !file.is_file() {
            continue;
        }
        let mut images = Vec::new();
        collect_entry(&file.to_string_lossy(), root, &mut images, warnings);
        if !images.is_empty() {
            splits.push(make_split(key, images, root, labels_dir));
        }
    }

    for name in ["train", "val", "valid", "test"] {
        let key = if name == "valid" { "val" } else { name };
        if splits.iter().any(|split| split.name == key) {
            continue;
        }
        for directory in [root.join("images").join(name), root.join(name).join("images")] {
            if !directory.is_dir() {
                continue;
            }
            let mut images = Vec::new();
            collect_images(&directory, 2, &mut images);
            if !images.is_empty() {
                splits.push(make_split(key, images, root, labels_dir));
                break;
            }
        }
    }

    if splits.is_empty() {
        let images_dir = root.join("images");
        let scan_dir = if images_dir.is_dir() {
            images_dir
        } else {
            root.to_path_buf()
        };
        let mut images = Vec::new();
        collect_images(&scan_dir, 1, &mut images);
        if !images.is_empty() {
            splits.push(make_split("images", images, root, labels_dir));
        }
    }

    splits
}

fn collect_entry(entry: &str, base: &Path, out: &mut Vec<PathBuf>, warnings: &mut Vec<String>) {
    let path = resolve_split_entry(entry, base);
    if path.is_dir() {
        collect_images(&path, 3, out);
        return;
    }
    if path.is_file() {
        let extension = lower_extension(&path);
        if extension == "txt" || extension == "lst" {
            let parent = path.parent().unwrap_or(base).to_path_buf();
            match fs::read_to_string(&path) {
                Ok(text) => {
                    for line in text.lines() {
                        let line = line.trim();
                        if line.is_empty() {
                            continue;
                        }
                        let candidate = resolve_list_line(line, &parent, base);
                        if candidate.is_file() {
                            out.push(candidate);
                        } else {
                            warn(
                                warnings,
                                format!("Нет файла из списка: {}", candidate.display()),
                            );
                        }
                    }
                }
                Err(error) => warn(
                    warnings,
                    format!("Не удалось прочитать {}: {error}", path.display()),
                ),
            }
        } else if is_image(&path) {
            out.push(path);
        } else {
            warn(
                warnings,
                format!("Пропущен путь выборки: {}", path.display()),
            );
        }
        return;
    }
    warn(
        warnings,
        format!("Не найден путь выборки: {}", path.display()),
    );
}

fn resolve_split_entry(entry: &str, base: &Path) -> PathBuf {
    let path = Path::new(entry);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

/// Строки списков: `./...` разрешаются от файла списка, остальные — как в Ultralytics.
fn resolve_list_line(line: &str, list_parent: &Path, base: &Path) -> PathBuf {
    let path = Path::new(line);
    if path.is_absolute() {
        return path.to_path_buf();
    }
    if line.starts_with("./") || line.starts_with(".\\") {
        return list_parent.join(&line[2..]);
    }
    if path.exists() {
        return path.to_path_buf();
    }
    let from_list = list_parent.join(path);
    if from_list.exists() {
        return from_list;
    }
    let from_base = base.join(path);
    if from_base.exists() {
        return from_base;
    }
    from_list
}

fn collect_images(directory: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_images(&path, depth - 1, out);
        } else if is_image(&path) {
            out.push(path);
        }
    }
}

fn make_split(
    name: &str,
    images: Vec<PathBuf>,
    root: &Path,
    labels_dir: &Path,
) -> SplitData {
    let mask_dirs = mask_directories(root, name);
    let mut seen = HashSet::new();
    let mut items = Vec::with_capacity(images.len());
    for image in images {
        if !seen.insert(image.clone()) {
            continue;
        }
        let label = find_label(&image, labels_dir);
        let mask = find_mask(&image, &mask_dirs);
        let (boxes, polygons) = label
            .as_deref()
            .map(label_counts)
            .unwrap_or((0, 0));
        items.push(DatasetImage {
            image,
            label,
            mask,
            boxes,
            polygons,
        });
    }
    SplitData {
        name: name.to_string(),
        images: Arc::new(items),
    }
}

fn label_counts(path: &Path) -> (usize, usize) {
    let Ok(text) = fs::read_to_string(path) else {
        return (0, 0);
    };
    let rows = parse_label_rows(&text);
    let mut boxes = 0;
    let mut polygons = 0;
    for row in &rows {
        if row.values.len() == 4 {
            boxes += 1;
        } else if row.values.len() >= 6 && row.values.len() % 2 == 0 {
            polygons += 1;
        }
    }
    (boxes, polygons)
}

fn find_label(image: &Path, labels_dir: &Path) -> Option<PathBuf> {
    let stem = image.file_stem()?.to_string_lossy().into_owned();
    if let Some(replaced) = replace_component(image, "images", "labels") {
        let candidate = replaced.with_extension("txt");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let direct = labels_dir.join(format!("{stem}.txt"));
    direct.is_file().then_some(direct)
}

fn mask_directories(root: &Path, split: &str) -> Vec<PathBuf> {
    let mut directories = Vec::new();
    for name in ["semantic_masks", "masks", "gt_masks"] {
        directories.push(root.join(name));
        if !split.is_empty() {
            directories.push(root.join(name).join(split));
        }
    }
    directories.retain(|directory| directory.is_dir());
    directories
}

fn find_mask(image: &Path, directories: &[PathBuf]) -> Option<PathBuf> {
    let stem = image.file_stem()?.to_string_lossy().into_owned();
    for directory in directories {
        for extension in ["png", "tif", "tiff", "bmp"] {
            let candidate = directory.join(format!("{stem}.{extension}"));
            if candidate.is_file() && candidate.as_path() != image {
                return Some(candidate);
            }
        }
    }
    None
}

fn strip_verbatim(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn replace_component(path: &Path, from: &str, to: &str) -> Option<PathBuf> {
    let mut parts: Vec<OsString> = path
        .components()
        .map(|component| component.as_os_str().to_os_string())
        .collect();
    let index = parts
        .iter()
        .rposition(|part| part.to_string_lossy().eq_ignore_ascii_case(from))?;
    parts[index] = OsString::from(to);
    let mut path = PathBuf::new();
    for part in parts {
        path.push(part);
    }
    Some(path)
}

fn is_image(path: &Path) -> bool {
    IMAGE_SUFFIXES.contains(&lower_extension(path).as_str())
}

fn lower_extension(path: &Path) -> String {
    path.extension()
        .map(|extension| extension.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

fn canonical_or(path: PathBuf) -> PathBuf {
    strip_verbatim(fs::canonicalize(&path).unwrap_or(path))
}

fn warn(warnings: &mut Vec<String>, message: String) {
    if warnings.len() < MAX_WARNINGS {
        warnings.push(message);
    }
}

// --- YAML ---

#[derive(Default, Debug)]
struct DataYaml {
    path: Option<String>,
    /// Пары (выборка, путь/список) в порядке файла; `valid` приводится к `val`.
    splits: Vec<(String, String)>,
    names: Vec<String>,
    name_map: Vec<(usize, String)>,
}

impl DataYaml {
    fn push_split(&mut self, key: &str, value: String) {
        let key = if key == "valid" { "val" } else { key };
        self.splits.push((key.to_string(), value));
    }

    fn class_names(&self) -> Vec<String> {
        if !self.name_map.is_empty() {
            let mut items = self.name_map.clone();
            items.sort_by_key(|(index, _)| *index);
            return items.into_iter().map(|(_, name)| name).collect();
        }
        self.names.clone()
    }
}

fn parse_data_yaml(text: &str) -> DataYaml {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut data = DataYaml::default();
    let mut block: Option<String> = None;

    for raw in text.lines() {
        let line = strip_comment(raw);
        if line.trim().is_empty() {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        let trimmed = line.trim();

        if indent > 0 {
            match block.as_deref() {
                Some("names") => {
                    if let Some(item) = trimmed.strip_prefix("- ") {
                        data.names.push(unquote(item));
                    } else if let Some((key, value)) = split_key_value(trimmed) {
                        if let Ok(index) = key.trim().parse::<usize>() {
                            data.name_map.push((index, unquote(value)));
                        }
                    }
                }
                Some(key) => {
                    if let Some(item) = trimmed.strip_prefix("- ") {
                        let key = key.to_string();
                        data.push_split(&key, unquote(item));
                    }
                }
                None => {}
            }
            continue;
        }

        block = None;
        let Some((key, value)) = split_key_value(trimmed) else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        if value.is_empty() {
            let block_key = if key == "valid" { "val" } else { key };
            block = Some(block_key.to_string());
            continue;
        }
        match key {
            "names" => parse_names_value(value, &mut data),
            "path" => data.path = Some(unquote(value)),
            "train" | "val" | "valid" | "test" => {
                for item in parse_inline_list(value) {
                    data.push_split(key, item);
                }
            }
            _ => {}
        }
    }
    data
}

fn parse_names_value(value: &str, data: &mut DataYaml) {
    let value = value.trim();
    if let Some(inner) = value.strip_prefix('{').and_then(|rest| rest.strip_suffix('}')) {
        for item in split_inline_items(inner) {
            if let Some((key, name)) = split_key_value(&item) {
                if let Ok(index) = key.trim().parse::<usize>() {
                    data.name_map.push((index, unquote(name)));
                }
            }
        }
    } else if value.starts_with('[') {
        data.names = parse_inline_list(value);
    } else {
        data.names.push(unquote(value));
    }
}

fn parse_inline_list(value: &str) -> Vec<String> {
    let value = value.trim();
    let inner = value
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(value);
    split_inline_items(inner)
        .into_iter()
        .map(|item| unquote(&item))
        .filter(|item| !item.is_empty())
        .collect()
}

fn split_inline_items(value: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for character in value.chars() {
        match quote {
            Some(active) => {
                if character == active {
                    quote = None;
                }
                current.push(character);
            }
            None => {
                if character == '"' || character == '\'' {
                    quote = Some(character);
                    current.push(character);
                } else if character == ',' {
                    items.push(current.trim().to_string());
                    current.clear();
                } else {
                    current.push(character);
                }
            }
        }
    }
    if !current.trim().is_empty() {
        items.push(current.trim().to_string());
    }
    items
}

fn strip_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    for (index, character) in line.char_indices() {
        match quote {
            Some(active) => {
                if character == active {
                    quote = None;
                }
            }
            None => {
                if character == '"' || character == '\'' {
                    quote = Some(character);
                } else if character == '#' {
                    return &line[..index];
                }
            }
        }
    }
    line
}

fn split_key_value(value: &str) -> Option<(&str, &str)> {
    let index = value.find(':')?;
    Some((&value[..index], &value[index + 1..]))
}

fn unquote(value: &str) -> String {
    let value = value.trim();
    if value.len() >= 2 {
        let first = value.chars().next().unwrap();
        let last = value.chars().last().unwrap();
        if (first == '"' && last == '"') || (first == '\'' && last == '\'') {
            return value[1..value.len() - 1].to_string();
        }
    }
    value.to_string()
}

// --- разметка и предпросмотр ---

#[derive(Debug)]
struct LabelRow {
    class: usize,
    values: Vec<f32>,
}

fn parse_label_rows(text: &str) -> Vec<LabelRow> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let mut tokens = line.split_whitespace();
        let Some(class) = tokens.next() else {
            continue;
        };
        let Ok(class) = class.parse::<f32>() else {
            continue;
        };
        if !class.is_finite() || class < 0.0 || class.fract() != 0.0 {
            continue;
        }
        let mut values = Vec::new();
        let mut valid = true;
        for token in tokens {
            match token.parse::<f32>() {
                Ok(value) if value.is_finite() => values.push(value),
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if valid {
            rows.push(LabelRow {
                class: class as usize,
                values,
            });
        }
    }
    rows
}

fn read_rows(path: &Path) -> Vec<LabelRow> {
    fs::read_to_string(path)
        .map(|text| parse_label_rows(&text))
        .unwrap_or_default()
}

pub fn render_preview(
    item: &DatasetImage,
    options: PreviewOptions,
) -> Result<PreviewImage, String> {
    let source = image::open(&item.image)
        .map_err(|error| format!("Не удалось открыть {}: {error}", item.image.display()))?;
    let source_width = source.width();
    let source_height = source.height();
    let mut canvas = canvas_for(&source, PREVIEW_MAX_SIDE);

    let rows = item.label.as_deref().map(read_rows).unwrap_or_default();

    if options.masks {
        match item.mask.as_deref() {
            Some(path) => match image::open(path) {
                Ok(mask) => draw_mask(&mut canvas, &mask, options.hidden_mask_classes),
                Err(_) => draw_polygons(&mut canvas, &rows, options.hidden_mask_classes),
            },
            None => draw_polygons(&mut canvas, &rows, options.hidden_mask_classes),
        }
    }
    if options.boxes {
        draw_boxes(&mut canvas, &rows);
    }

    Ok(into_preview(canvas, source_width, source_height))
}

/// Загружает готовое изображение (например, кадр без разметки).
pub fn load_image_preview(path: &Path, max_side: u32) -> Result<PreviewImage, String> {
    let source = image::open(path)
        .map_err(|error| format!("Не удалось открыть {}: {error}", path.display()))?;
    let source_width = source.width();
    let source_height = source.height();
    let canvas = canvas_for(&source, max_side);
    Ok(into_preview(canvas, source_width, source_height))
}

/// Цвет предсказания: классы детектора нумеруются с нуля.
pub fn prediction_color(class_id: i64) -> [u8; 3] {
    PREDICTION_COLORS[class_id.max(0) as usize % PREDICTION_COLORS.len()]
}

/// Уменьшает изображение до заданной длинной стороны, если оно больше.
fn canvas_for(source: &DynamicImage, max_side: u32) -> RgbaImage {
    let (width, height) = (source.width(), source.height());
    let (target_width, target_height) = scaled_size(width, height, max_side);
    if (target_width, target_height) != (width, height) {
        source
            .resize_exact(target_width, target_height, FilterType::Triangle)
            .to_rgba8()
    } else {
        source.to_rgba8()
    }
}

/// Размер предпросмотра для исходного кадра: длинная сторона не больше `max_side`.
fn scaled_size(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    let scale = (max_side as f64 / width.max(height).max(1) as f64).min(1.0);
    let target_width = ((width as f64 * scale).round() as u32).max(1);
    let target_height = ((height as f64 * scale).round() as u32).max(1);
    (target_width, target_height)
}

/// Превращает RGBA-канвас в текстуру: `RenderImage` ждёт порядок BGRA.
fn into_preview(canvas: RgbaImage, source_width: u32, source_height: u32) -> PreviewImage {
    preview_from_rgba(canvas, source_width, source_height)
}

/// Готовая текстура из RGBA-канваса; этапы «Пайплайна» собирают её так же,
/// как галерея датасета, и освобождают через `Context::drop_image`.
pub fn preview_from_rgba(
    mut canvas: RgbaImage,
    source_width: u32,
    source_height: u32,
) -> PreviewImage {
    for pixel in canvas.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    let frame = Frame::new(canvas);
    PreviewImage {
        image: Arc::new(RenderImage::new(smallvec::smallvec![frame])),
        source_width,
        source_height,
    }
}

fn draw_mask(canvas: &mut RgbaImage, mask: &DynamicImage, hidden: MaskClassSet) {
    let resized = if mask.dimensions() != canvas.dimensions() {
        mask.resize_exact(canvas.width(), canvas.height(), FilterType::Nearest)
    } else {
        mask.clone()
    };
    match resized {
        DynamicImage::ImageLuma8(buffer) => {
            for (x, y, pixel) in buffer.enumerate_pixels() {
                let value = pixel[0];
                if value == 0 {
                    continue;
                }
                // Бинарные маски используют 255 как признак объекта.
                let class = mask_class_from_value(value);
                if hidden.contains(class) {
                    continue;
                }
                blend_pixel(canvas, x as i64, y as i64, mask_color(class), MASK_ALPHA);
            }
        }
        other => {
            // Цветные маски не кодируют класс значением пикселя, поэтому
            // пофайловое скрытие классов к ним неприменимо.
            let rgba = other.to_rgba8();
            for (x, y, pixel) in rgba.enumerate_pixels() {
                if pixel[3] == 0 {
                    continue;
                }
                let color = [pixel[0], pixel[1], pixel[2]];
                if color == [0, 0, 0] {
                    continue;
                }
                let alpha = MASK_ALPHA * (pixel[3] as f32 / 255.0);
                blend_pixel(canvas, x as i64, y as i64, color, alpha);
            }
        }
    }
}

fn mask_class_from_value(value: u8) -> usize {
    if value == 255 { 1 } else { value as usize }
}

fn draw_polygons(canvas: &mut RgbaImage, rows: &[LabelRow], hidden: MaskClassSet) {
    let (width, height) = (canvas.width() as f32, canvas.height() as f32);
    for row in rows {
        if row.values.len() < 6 || row.values.len() % 2 != 0 {
            continue;
        }
        let class = row.class + 1;
        if hidden.contains(class) {
            continue;
        }
        let points: Vec<(f32, f32)> = row
            .values
            .chunks_exact(2)
            .map(|pair| (pair[0] * width, pair[1] * height))
            .collect();
        fill_polygon(canvas, &points, mask_color(class), MASK_ALPHA);
    }
}

fn draw_boxes(canvas: &mut RgbaImage, rows: &[LabelRow]) {
    let (width, height) = (canvas.width() as f32, canvas.height() as f32);
    for row in rows {
        let Some((x0, y0, x1, y1)) = bounding_box(row, width, height) else {
            continue;
        };
        draw_rect(canvas, x0, y0, x1, y1, box_color(row.class), BOX_THICKNESS);
    }
}

fn bounding_box(row: &LabelRow, width: f32, height: f32) -> Option<(f32, f32, f32, f32)> {
    if row.values.len() == 4 {
        let (center_x, center_y, box_width, box_height) = (
            row.values[0],
            row.values[1],
            row.values[2],
            row.values[3],
        );
        if box_width <= 0.0 || box_height <= 0.0 {
            return None;
        }
        return Some((
            (center_x - box_width / 2.0) * width,
            (center_y - box_height / 2.0) * height,
            (center_x + box_width / 2.0) * width,
            (center_y + box_height / 2.0) * height,
        ));
    }
    if row.values.len() >= 6 && row.values.len() % 2 == 0 {
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;
        for pair in row.values.chunks_exact(2) {
            min_x = min_x.min(pair[0]);
            min_y = min_y.min(pair[1]);
            max_x = max_x.max(pair[0]);
            max_y = max_y.max(pair[1]);
        }
        if max_x > min_x && max_y > min_y {
            return Some((
                min_x * width,
                min_y * height,
                max_x * width,
                max_y * height,
            ));
        }
    }
    None
}

pub fn mask_color(class: usize) -> [u8; 3] {
    match class {
        1 => TOBACCO_RGB,
        2 => WEED_RGB,
        other => CLASS_COLORS[other % CLASS_COLORS.len()],
    }
}

fn box_color(class: usize) -> [u8; 3] {
    match class {
        0 => BOX_RGB,
        other => CLASS_COLORS[other % CLASS_COLORS.len()],
    }
}

fn draw_rect(
    canvas: &mut RgbaImage,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [u8; 3],
    thickness: u32,
) {
    let width = canvas.width() as i64;
    let height = canvas.height() as i64;
    let left = (x0.min(x1).floor() as i64).clamp(0, width);
    let right = (x0.max(x1).ceil() as i64).clamp(0, width);
    let top = (y0.min(y1).floor() as i64).clamp(0, height);
    let bottom = (y0.max(y1).ceil() as i64).clamp(0, height);
    if right <= left || bottom <= top {
        return;
    }
    let thickness = thickness.max(1) as i64;
    fill_rect(canvas, left, top, right, (top + thickness).min(bottom), color);
    fill_rect(
        canvas,
        left,
        (bottom - thickness).max(top),
        right,
        bottom,
        color,
    );
    fill_rect(canvas, left, top, (left + thickness).min(right), bottom, color);
    fill_rect(
        canvas,
        (right - thickness).max(left),
        top,
        right,
        bottom,
        color,
    );
}

fn fill_rect(
    canvas: &mut RgbaImage,
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
    color: [u8; 3],
) {
    let width = canvas.width() as i64;
    let height = canvas.height() as i64;
    let left = x0.clamp(0, width);
    let right = x1.clamp(0, width);
    let top = y0.clamp(0, height);
    let bottom = y1.clamp(0, height);
    for y in top..bottom {
        for x in left..right {
            canvas.put_pixel(x as u32, y as u32, Rgba([color[0], color[1], color[2], 255]));
        }
    }
}

fn blend_pixel(canvas: &mut RgbaImage, x: i64, y: i64, color: [u8; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= canvas.width() as i64 || y >= canvas.height() as i64 {
        return;
    }
    let alpha = alpha.clamp(0.0, 1.0);
    let pixel = canvas.get_pixel_mut(x as u32, y as u32);
    for channel in 0..3 {
        pixel[channel] = (pixel[channel] as f32 * (1.0 - alpha)
            + color[channel] as f32 * alpha)
            .round() as u8;
    }
    pixel[3] = 255;
}

fn fill_polygon(canvas: &mut RgbaImage, points: &[(f32, f32)], color: [u8; 3], alpha: f32) {
    if points.len() < 3 {
        return;
    }
    let height = canvas.height() as i64;
    let width = canvas.width() as i64;
    let mut intersections: Vec<f32> = Vec::new();
    for y in 0..height {
        let scan = y as f32 + 0.5;
        intersections.clear();
        for index in 0..points.len() {
            let (x1, y1) = points[index];
            let (x2, y2) = points[(index + 1) % points.len()];
            let crosses = (y1 <= scan && y2 > scan) || (y2 <= scan && y1 > scan);
            if crosses {
                let t = (scan - y1) / (y2 - y1);
                intersections.push(x1 + t * (x2 - x1));
            }
        }
        intersections.sort_by(|left, right| {
            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
        });
        for pair in intersections.chunks_exact(2) {
            let start = (pair[0].max(0.0).floor() as i64).clamp(0, width);
            let end = (pair[1].min(width as f32).ceil() as i64).clamp(0, width);
            for x in start..end {
                blend_pixel(canvas, x, y, color, alpha);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "visual-app-dataset-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::SeqCst)
            ));
            fs::create_dir_all(&path).expect("временный каталог");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_image(path: &Path, width: u32, height: u32, color: [u8; 4]) {
        RgbaImage::from_pixel(width, height, Rgba(color))
            .save(path)
            .expect("изображение");
    }

    fn write_mask(path: &Path, width: u32, height: u32, values: &[u8]) {
        image::GrayImage::from_raw(width, height, values.to_vec())
            .expect("маска")
            .save(path)
            .expect("маска");
    }

    #[test]
    fn yaml_parses_inline_and_block_values() {
        let text = "\
path: data/tobacco_migrated
train: train.txt
val:
  - val.txt
  - val_extra.txt
test: [test_a.txt, 'test_b.txt']
names:
  0: tobacco
  2: weed
  1: crop
";
        let yaml = parse_data_yaml(text);
        assert_eq!(yaml.path.as_deref(), Some("data/tobacco_migrated"));
        assert_eq!(yaml.class_names(), vec!["tobacco", "crop", "weed"]);
        let train: Vec<&str> = yaml
            .splits
            .iter()
            .filter(|(key, _)| key == "train")
            .map(|(_, value)| value.as_str())
            .collect();
        assert_eq!(train, vec!["train.txt"]);
        let val: Vec<&str> = yaml
            .splits
            .iter()
            .filter(|(key, _)| key == "val")
            .map(|(_, value)| value.as_str())
            .collect();
        assert_eq!(val, vec!["val.txt", "val_extra.txt"]);
        let test: Vec<&str> = yaml
            .splits
            .iter()
            .filter(|(key, _)| key == "test")
            .map(|(_, value)| value.as_str())
            .collect();
        assert_eq!(test, vec!["test_a.txt", "test_b.txt"]);
    }

    #[test]
    fn yaml_keeps_valid_as_val_and_ignores_comments() {
        let text = "path: \"./data\" # корень\nvalid: val.txt\nnames: ['tobacco']\n";
        let yaml = parse_data_yaml(text);
        assert_eq!(yaml.path.as_deref(), Some("./data"));
        assert_eq!(
            yaml.splits
                .iter()
                .filter(|(key, _)| key == "val")
                .map(|(_, value)| value.as_str())
                .collect::<Vec<_>>(),
            vec!["val.txt"]
        );
        assert_eq!(yaml.class_names(), vec!["tobacco"]);
    }

    #[test]
    fn labels_are_split_into_boxes_and_polygons() {
        let text = "0 0.5 0.5 0.25 0.25\n0 0.1 0.1 0.2 0.2 0.3 0.3\nbad line\n0 1 2\n";
        let rows = parse_label_rows(text);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].values.len(), 4);
        assert_eq!(rows[1].values.len(), 6);
        assert_eq!(rows[2].values.len(), 2);
        assert_eq!(
            label_counts_from_rows(&rows),
            (1, 1),
            "первая строка — бокс, вторая — полигон, третья — неполная"
        );
    }

    fn label_counts_from_rows(rows: &[LabelRow]) -> (usize, usize) {
        let mut boxes = 0;
        let mut polygons = 0;
        for row in rows {
            if row.values.len() == 4 {
                boxes += 1;
            } else if row.values.len() >= 6 && row.values.len() % 2 == 0 {
                polygons += 1;
            }
        }
        (boxes, polygons)
    }

    #[test]
    fn load_finds_images_labels_and_masks() {
        let dir = TempDir::new();
        fs::create_dir_all(dir.path().join("images")).unwrap();
        fs::create_dir_all(dir.path().join("labels")).unwrap();
        fs::create_dir_all(dir.path().join("semantic_masks")).unwrap();
        write_image(
            &dir.path().join("images").join("image_1.png"),
            8,
            8,
            [10, 20, 30, 255],
        );
        fs::write(
            dir.path().join("labels").join("image_1.txt"),
            "0 0.5 0.5 0.5 0.5\n0 0.1 0.1 0.2 0.2 0.3 0.3\n",
        )
        .unwrap();
        write_mask(
            &dir.path().join("semantic_masks").join("image_1.png"),
            8,
            8,
            &[1u8; 64],
        );
        fs::write(dir.path().join("train.txt"), "./images/image_1.png\n").unwrap();
        let yaml_path = dir.path().join("data.yaml");
        fs::write(
            &yaml_path,
            format!(
                "path: {}\ntrain: train.txt\nnames: [tobacco, weed]\n",
                dir.path().display()
            ),
        )
        .unwrap();

        let dataset = load(&yaml_path).expect("датасет загружается");
        assert_eq!(dataset.class_names, vec!["tobacco", "weed"]);
        assert_eq!(dataset.splits.len(), 1);
        let split = &dataset.splits[0];
        assert_eq!(split.name, "train");
        assert_eq!(split.count(), 1);
        let image = &split.images[0];
        assert_eq!(image.name(), "image_1.png");
        assert_eq!((image.boxes, image.polygons), (1, 1));
        assert!(image.label.is_some(), "файл разметки найден");
        assert!(image.mask.is_some(), "маска найдена");
        assert_eq!(dataset.total_images(), 1);
    }

    #[test]
    fn load_accepts_dataset_directory_and_image_list() {
        let dir = TempDir::new();
        fs::create_dir_all(dir.path().join("images")).unwrap();
        fs::create_dir_all(dir.path().join("labels")).unwrap();
        write_image(
            &dir.path().join("images").join("a.png"),
            4,
            4,
            [1, 2, 3, 255],
        );
        fs::write(dir.path().join("labels").join("a.txt"), "0 0.5 0.5 0.5 0.5\n").unwrap();
        fs::write(dir.path().join("train.txt"), "./images/a.png\n").unwrap();
        fs::write(dir.path().join("val.txt"), "./images/a.png\n").unwrap();

        let dataset = load(dir.path()).expect("каталог без data.yaml");
        let names: Vec<&str> = dataset
            .splits
            .iter()
            .map(|split| split.name.as_str())
            .collect();
        assert_eq!(names, vec!["train", "val", ALL_SPLIT_NAME]);
        assert_eq!(dataset.total_images(), 1);
        assert_eq!(dataset.splits.last().unwrap().count(), 1);

        let list = load(&dir.path().join("train.txt")).expect("один список изображений");
        assert_eq!(list.splits.len(), 1);
        assert_eq!(list.splits[0].name, "train");
        assert_eq!(list.splits[0].count(), 1);
    }

    #[test]
    fn preview_draws_boxes_and_masks() {
        let dir = TempDir::new();
        fs::create_dir_all(dir.path().join("images")).unwrap();
        fs::create_dir_all(dir.path().join("labels")).unwrap();
        fs::create_dir_all(dir.path().join("semantic_masks")).unwrap();
        let image_path = dir.path().join("images").join("frame.png");
        write_image(&image_path, 10, 10, [0, 0, 0, 255]);
        let label_path = dir.path().join("labels").join("frame.txt");
        fs::write(&label_path, "0 0.5 0.5 1.0 1.0\n").unwrap();
        let mask_path = dir.path().join("semantic_masks").join("frame.png");
        write_mask(&mask_path, 5, 5, &[2; 25]);

        let item = DatasetImage {
            image: image_path,
            label: Some(label_path),
            mask: None,
            boxes: 1,
            polygons: 0,
        };
        let boxes = render_preview(
            &item,
            PreviewOptions {
                boxes: true,
                masks: false,
                ..PreviewOptions::default()
            },
        )
        .expect("боксы");
        let bytes = boxes.image.as_bytes(0).expect("пиксели");
        assert_eq!(&bytes[0..4], &[48, 214, 255, 255], "жёлтая рамка в BGRA");
        assert_eq!((boxes.source_width, boxes.source_height), (10, 10));

        let item = DatasetImage {
            mask: Some(mask_path),
            ..item
        };
        let masks = render_preview(
            &item,
            PreviewOptions {
                boxes: false,
                masks: true,
                ..PreviewOptions::default()
            },
        )
        .expect("маски");
        let bytes = masks.image.as_bytes(0).expect("пиксели");
        assert_eq!(bytes[3], 255);
        assert!(bytes[1] > 100, "зелёный канал маски: {bytes:?}");
        assert!(bytes[0] < 60 && bytes[2] < 60, "зелёный оттенок: {bytes:?}");
    }

    #[test]
    fn mask_classes_can_be_hidden_separately() {
        let dir = TempDir::new();
        fs::create_dir_all(dir.path().join("images")).unwrap();
        fs::create_dir_all(dir.path().join("semantic_masks")).unwrap();
        let image_path = dir.path().join("images").join("frame.png");
        write_image(&image_path, 10, 10, [0, 0, 0, 255]);
        let mask_path = dir.path().join("semantic_masks").join("frame.png");
        write_mask(&mask_path, 10, 10, &[2; 100]);
        let item = DatasetImage {
            image: image_path,
            label: None,
            mask: Some(mask_path),
            boxes: 0,
            polygons: 0,
        };

        let mut hidden = MaskClassSet::default();
        hidden.toggle(2);
        let masked = render_preview(
            &item,
            PreviewOptions {
                boxes: false,
                masks: true,
                hidden_mask_classes: hidden,
            },
        )
        .expect("маска скрыта");
        let bytes = masked.image.as_bytes(0).expect("пиксели");
        assert_eq!(
            &bytes[0..4],
            &[0, 0, 0, 255],
            "скрытый класс не должен менять фон"
        );

        hidden.toggle(2);
        assert!(hidden.is_empty());
        let visible = render_preview(
            &item,
            PreviewOptions {
                boxes: false,
                masks: true,
                hidden_mask_classes: hidden,
            },
        )
        .expect("маска видна");
        let bytes = visible.image.as_bytes(0).expect("пиксели");
        assert!(bytes[1] > 100, "зелёный канал маски: {bytes:?}");
    }

    #[test]
    fn mask_scan_finds_classes_and_maps_binary_masks() {
        let dir = TempDir::new();
        fs::create_dir_all(dir.path().join("images")).unwrap();
        fs::create_dir_all(dir.path().join("labels")).unwrap();
        fs::create_dir_all(dir.path().join("semantic_masks")).unwrap();
        write_image(
            &dir.path().join("images").join("first.png"),
            4,
            4,
            [1, 2, 3, 255],
        );
        write_image(
            &dir.path().join("images").join("second.png"),
            4,
            4,
            [4, 5, 6, 255],
        );
        write_mask(
            &dir.path().join("semantic_masks").join("first.png"),
            4,
            4,
            &[1; 16],
        );
        write_mask(
            &dir.path().join("semantic_masks").join("second.png"),
            4,
            4,
            &[255; 16],
        );
        fs::write(dir.path().join("train.txt"), "./images/first.png\n./images/second.png\n")
            .unwrap();

        let dataset = load(dir.path()).expect("каталог датасета");
        assert_eq!(
            dataset.mask_classes,
            vec![1],
            "255 — бинарный объект первого класса"
        );

        write_mask(
            &dir.path().join("semantic_masks").join("second.png"),
            4,
            4,
            &[2; 16],
        );
        let dataset = load(dir.path()).expect("каталог датасета");
        assert_eq!(dataset.mask_classes, vec![1, 2]);
        assert_eq!(dataset.mask_class_label(1), "табак");
        assert_eq!(dataset.mask_class_label(2), "сорняк");
    }

    #[test]
    fn mask_class_labels_prefer_yaml_names() {
        let dir = TempDir::new();
        fs::create_dir_all(dir.path().join("images")).unwrap();
        fs::create_dir_all(dir.path().join("semantic_masks")).unwrap();
        write_image(&dir.path().join("images").join("a.png"), 2, 2, [0; 4]);
        write_mask(
            &dir.path().join("semantic_masks").join("a.png"),
            2,
            2,
            &[3; 4],
        );
        fs::write(dir.path().join("train.txt"), "./images/a.png\n").unwrap();
        fs::write(
            &dir.path().join("data.yaml"),
            format!(
                "path: {}\ntrain: train.txt\nnames: [tobacco, weed, tomato]\n",
                dir.path().display()
            ),
        )
        .unwrap();

        let dataset = load(&dir.path().join("data.yaml")).expect("датасет");
        assert_eq!(dataset.mask_class_label(1), "tobacco");
        assert_eq!(dataset.mask_class_label(2), "weed");
        assert_eq!(dataset.mask_class_label(3), "tomato");
        assert_eq!(dataset.mask_class_label(4), "класс 4");
    }

    #[test]
    fn preview_size_caps_the_long_side() {
        assert_eq!(scaled_size(640, 480, PREVIEW_MAX_SIDE), (640, 480));
        assert_eq!(scaled_size(2560, 1280, PREVIEW_MAX_SIDE), (1280, 640));
        assert_eq!(scaled_size(100, 2000, PREVIEW_MAX_SIDE), (64, 1280));
    }
}
