//! The two-page review shell.
//!
//! Page 1 is a virtualised vertical feed of dataset photographs. Each card has
//! the file name, the selected detection method with its result overlay, and two
//! mutually exclusive verdict checkboxes. Page 2 edits the detection methods
//! and shows the read-only run settings they are applied with.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures::FutureExt;
use futures::channel::oneshot;

use gpui::{
    AnyImageCache, App, Asset as _, AssetLogger, ClickEvent, Context, Deferred, ElementId, Entity,
    FocusHandle, ImageAssetLoader, ImageCache, ImageCacheError, ImageCacheItem, ImageCacheProvider,
    KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, Point,
    RenderImage, Resource, SharedString, UniformListScrollHandle, Window, anchored, canvas,
    deferred, div, hash, image_cache, img, point, prelude::*, px, relative, rgb, rgba,
    uniform_list,
};

use crate::dataset::{
    self, Counts, DetectionMethod, ImageItem, MethodKind, MethodStore, ReferenceSample,
    ReviewStore, RunConditions, Verdict,
};
use crate::edits::{self, EditRecord, EditStore};
use crate::export::{self, ExportInput, ExportRow};
use crate::folder_picker;
use crate::i18n::{self, Lang, t, tr};
use crate::results::{
    self, InstanceBox, ResultMetadata, Sam3Worker, VisibleClasses, WorkerResponse,
};
use crate::theme;

const FEED_WIDTH: f32 = 960.0;
const SCROLLBAR_WIDTH: f32 = 10.0;
const SCROLLBAR_GAP: f32 = 10.0;
const ROW_HEIGHT: f32 = 372.0;
const CARD_HEIGHT: f32 = 356.0;
const CARD_BORDER: f32 = 1.0;
const META_PANEL_WIDTH: f32 = 310.0;
/// Photo area of one card: the card interior left after the meta panel. The
/// overlay boxes are positioned from this fixed geometry, so it must match the
/// layout above exactly.
const PHOTO_WIDTH: f32 = FEED_WIDTH - 2.0 * CARD_BORDER - META_PANEL_WIDTH;
const PHOTO_HEIGHT: f32 = CARD_HEIGHT - 2.0 * CARD_BORDER;
const IMAGE_CACHE_SIZE: usize = 24;
const METHODS_CACHE_SIZE: usize = 32;
const PREVIEW_WIDTH: f32 = 600.0;
const PREVIEW_HEIGHT: f32 = 400.0;
const PICKER_ROW_HEIGHT: f32 = 54.0;
/// Height reserved above a detection box for its confidence label.
const BOX_LABEL_HEIGHT: f32 = 19.0;
/// SAM 3 is serial on one GPU, so only one visible card may occupy the worker.
const MAX_INFLIGHT: usize = 1;

type Rect = (f32, f32, f32, f32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Review,
    Conditions,
    Editor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelectTarget {
    /// The method dropdown of one card.
    Row(usize),
    /// The method dropdown that applies to every photograph.
    Global,
}

#[derive(Clone, Copy, Debug)]
struct OpenSelect {
    target: SelectTarget,
    position: Point<gpui::Pixels>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputTarget {
    NewMethodName,
    NewMethodPrompt,
    PickerSearch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NewMethodKind {
    Prompt,
    ReferenceBox,
}

#[derive(Clone, Debug)]
struct NewMethodDraft {
    kind: NewMethodKind,
    name: String,
    prompt: String,
}

/// What the right-hand photo currently shows for one image and method.
#[derive(Clone, Debug)]
enum ResultState {
    Loading {
        message: String,
    },
    Ready {
        path: PathBuf,
        instances: Option<usize>,
        score: Option<f64>,
        image_size: Option<[u32; 2]>,
        boxes: Vec<InstanceBox>,
        /// The overlay was rebuilt from a saved manual edit rather than from
        /// the detection method's own output.
        edited: bool,
    },
    Error {
        message: String,
    },
}

#[derive(Clone, Copy, Debug)]
struct ScrollbarDrag {
    grab: f32,
    thumb_height: f32,
    track_height: f32,
    max_offset: f32,
}

#[derive(Clone, Copy, Debug)]
struct DrawBox {
    start: [f32; 2],
    current: [f32; 2],
}

#[derive(Clone, Debug)]
struct ReferenceEditor {
    method_id: String,
    samples: Vec<ReferenceSample>,
    current: usize,
    picker_open: bool,
    picker_query: String,
    picker_selected: HashSet<usize>,
    draw: Option<DrawBox>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditTool {
    Tobacco,
    Weed,
    Erase,
    Boxes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoxDragKind {
    Move,
    ResizeTopLeft,
    ResizeTopRight,
    ResizeBottomLeft,
    ResizeBottomRight,
}

#[derive(Clone, Copy, Debug)]
struct BoxDrag {
    index: usize,
    kind: BoxDragKind,
    start: [f32; 2],
    original: [f32; 4],
}

/// In-memory state of the mask/box editor for one photograph and method.
struct MaskEditor {
    image_index: usize,
    image_name: String,
    method_id: String,
    method_name: String,
    image_size: [u32; 2],
    base: image::RgbImage,
    mask: image::GrayImage,
    boxes: Vec<InstanceBox>,
    selected_box: Option<usize>,
    tool: EditTool,
    brush_radius: f32,
    drag: Option<BoxDrag>,
    draw: Option<DrawBox>,
    last_paint: Option<[f32; 2]>,
    canvas_rect: Rc<Cell<Rect>>,
    preview: PathBuf,
    last_preview_at: Instant,
    dirty: bool,
    /// The editor started from a saved edit rather than from the method output.
    started_from_edit: bool,
    status: Option<String>,
    status_error: bool,
}

impl MaskEditor {
    fn visible(&self) -> VisibleClasses {
        VisibleClasses {
            tobacco: true,
            weed: true,
        }
    }
}

/// One photograph scheduled for the dataset export.
#[derive(Clone, Debug)]
struct ExportItem {
    image_name: String,
    method_id: String,
    method_name: String,
}

struct ExportJob {
    dir: PathBuf,
    items: Vec<ExportItem>,
    index: usize,
    rows: Vec<ExportRow>,
    errors: Vec<String>,
    status: String,
    finished: bool,
    cancelled: bool,
}

enum ExportMaskOutcome {
    Pending,
    Ready(image::GrayImage, bool),
    Failed(String),
}

pub struct ReviewApp {
    images: Vec<ImageItem>,
    store: ReviewStore,
    state_path: PathBuf,
    dataset_dir: PathBuf,
    dataset_key: String,
    default_variant: String,
    page: Page,
    open_select: Option<OpenSelect>,
    /// Method picked in the page-1 toolbar; **Применить** writes it to every
    /// photograph. It is independent from the per-card dropdowns.
    global_variant: String,
    /// Method applied by the toolbar, kept as an id so its label follows the
    /// current interface language.
    applied_global: Option<(String, usize)>,
    scroll_handle: UniformListScrollHandle,
    scrollbar_drag: Option<ScrollbarDrag>,
    scrollbar_rect: Rc<Cell<Rect>>,
    load_error: Option<String>,
    save_error: Option<String>,
    conditions: RunConditions,
    methods: MethodStore,
    methods_path: PathBuf,
    methods_error: Option<String>,
    edits: EditStore,
    edits_path: PathBuf,
    edits_dir: PathBuf,
    edits_error: Option<String>,
    editor: Option<MaskEditor>,
    /// Page-1 class filter for the dataset baseline overlay.
    show_tobacco: bool,
    show_weed: bool,
    bulk_status: Option<String>,
    export_root: PathBuf,
    export: Option<ExportJob>,
    export_error: Option<String>,
    language_error: Option<String>,
    input_focus: FocusHandle,
    active_input: Option<InputTarget>,
    new_method: Option<NewMethodDraft>,
    reference_editor: Option<ReferenceEditor>,
    preview_rect: Rc<Cell<Rect>>,
    picker_scroll: UniformListScrollHandle,
    results: HashMap<String, ResultState>,
    inflight: HashSet<String>,
    worker: Option<Sam3Worker>,
    worker_error: Option<String>,
    masks_dir: PathBuf,
    python_path: PathBuf,
    checkpoint_path: PathBuf,
    checkpoint_stamp: String,
    confidence: f64,
}

impl ReviewApp {
    pub fn new(cx: &mut Context<Self>) -> Self {
        let dataset_dir = dataset::default_dataset_dir();
        let dataset_dir = std::fs::canonicalize(&dataset_dir).unwrap_or(dataset_dir);
        let dataset_dir = PathBuf::from(
            dataset_dir
                .to_string_lossy()
                .trim_start_matches(r"\\?\")
                .to_string(),
        );
        let (images, load_error) = match dataset::scan_images(&dataset_dir) {
            Ok(images) => (images, None),
            Err(error) => (Vec::new(), Some(error)),
        };

        let state_path = dataset::default_state_path();
        let dataset_key = dataset_dir.display().to_string();
        let store = ReviewStore::load(&state_path, &dataset_key);
        let default_variant = dataset::default_variant_id();
        // The toolbar starts on the method of the first card, so pressing
        // "Применить" right away does not switch the feed to a random method.
        let global_variant = match images.first() {
            Some(item) => store.variant_for(&item.name, &default_variant),
            None => default_variant.clone(),
        };
        let conditions = RunConditions::load();
        let methods_path = dataset::default_methods_path();
        let methods = MethodStore::load(&methods_path, &conditions);
        let methods_error = methods.save(&methods_path).err();
        let edits_path = edits::default_store_path();
        let edits_dir = edits::default_masks_dir();
        let edits = EditStore::load(&edits_path);
        let masks_dir = results::default_masks_dir();
        let python_path = results::default_python();
        let checkpoint_path = conditions
            .checkpoint_path
            .as_deref()
            .map(PathBuf::from)
            .filter(|path| path.is_file())
            .unwrap_or_else(results::default_checkpoint);
        let checkpoint_stamp = results::file_stamp(&checkpoint_path);
        let confidence = conditions.confidence.unwrap_or(results::DEFAULT_CONFIDENCE);

        Self {
            images,
            store,
            state_path,
            dataset_dir,
            dataset_key,
            default_variant,
            page: Page::Review,
            open_select: None,
            global_variant,
            applied_global: None,
            scroll_handle: UniformListScrollHandle::new(),
            scrollbar_drag: None,
            scrollbar_rect: Rc::new(Cell::new((0.0, 0.0, 0.0, 0.0))),
            load_error,
            save_error: None,
            conditions,
            methods,
            methods_path,
            methods_error,
            edits,
            edits_path,
            edits_dir,
            edits_error: None,
            editor: None,
            show_tobacco: true,
            show_weed: true,
            bulk_status: None,
            export_root: export::default_root(),
            export: None,
            export_error: None,
            language_error: None,
            input_focus: cx.focus_handle(),
            active_input: None,
            new_method: None,
            reference_editor: None,
            preview_rect: Rc::new(Cell::new((0.0, 0.0, 0.0, 0.0))),
            picker_scroll: UniformListScrollHandle::new(),
            results: HashMap::new(),
            inflight: HashSet::new(),
            worker: None,
            worker_error: None,
            masks_dir,
            python_path,
            checkpoint_path,
            checkpoint_stamp,
            confidence,
        }
    }

    fn counts(&self) -> Counts {
        self.store
            .counts(self.images.iter().map(|item| item.name.as_str()))
    }

    fn method_label(&self, id: &str) -> (String, String) {
        if let Some(method) = self.methods.method(id) {
            return (method.name.clone(), method.hint());
        }
        if id == "original" {
            return (
                t("Исходная маска", "Original mask").to_string(),
                t(
                    "Разметка исходного датасета без SAM 3",
                    "Original dataset annotation without SAM 3",
                )
                .to_string(),
            );
        }
        if let Some(variant) = dataset::VARIANTS.iter().find(|variant| variant.id == id) {
            return (variant.title().to_string(), variant.hint().to_string());
        }
        (
            id.to_string(),
            t("Способ больше не существует", "This method no longer exists").to_string(),
        )
    }

    fn variant_usage(&self) -> Vec<(String, usize)> {
        let mut usage: Vec<(String, String, usize)> = self
            .methods
            .methods
            .iter()
            .map(|method| (method.id.clone(), method.name.clone(), 0))
            .collect();
        usage.push((
            "original".to_string(),
            t("Исходная маска", "Original mask").to_string(),
            0,
        ));

        for image in &self.images {
            let Some(entry) = self.store.entry(&image.name) else {
                continue;
            };
            if !entry.verdict.is_reviewed() {
                continue;
            }
            if let Some((_, _, count)) = usage.iter_mut().find(|(id, _, _)| id == &entry.variant) {
                *count += 1;
            } else {
                let (name, _) = self.method_label(&entry.variant);
                usage.push((entry.variant.clone(), name, 1));
            }
        }

        usage
            .into_iter()
            .map(|(_, name, count)| (name, count))
            .collect()
    }

    fn persist(&mut self) {
        self.store.dataset = self.dataset_key.clone();
        self.save_error = self.store.save(&self.state_path).err();
    }

    fn persist_methods(&mut self) {
        self.methods_error = self.methods.save(&self.methods_path).err();
    }

    fn persist_edits(&mut self) {
        self.edits_error = self.edits.save(&self.edits_path).err();
    }

    fn visible_classes(&self) -> VisibleClasses {
        VisibleClasses {
            tobacco: self.show_tobacco,
            weed: self.show_weed,
        }
    }

    fn set_page(&mut self, page: Page, cx: &mut Context<Self>) {
        if page != Page::Editor {
            self.take_editor();
        }
        if page != Page::Conditions {
            self.reference_editor = None;
            self.new_method = None;
            self.active_input = None;
        }
        self.page = page;
        self.open_select = None;
        cx.notify();
    }

    fn set_language(&mut self, lang: Lang, window: &mut Window, cx: &mut Context<Self>) {
        if i18n::lang() == lang {
            return;
        }
        i18n::set_lang(lang);
        window.set_window_title(i18n::window_title());
        self.language_error = i18n::remember(lang).err();
        cx.notify();
    }

    fn open_variant_menu(
        &mut self,
        target: SelectTarget,
        position: Point<gpui::Pixels>,
        cx: &mut Context<Self>,
    ) {
        let already_open = self
            .open_select
            .as_ref()
            .is_some_and(|open| open.target == target);

        self.open_select = if already_open {
            None
        } else {
            Some(OpenSelect { target, position })
        };
        cx.notify();
    }

    fn choose_variant(&mut self, image_index: usize, variant_id: String, cx: &mut Context<Self>) {
        if let Some(name) = self.images.get(image_index).map(|item| item.name.clone()) {
            self.store.set_variant(&name, &variant_id);
            self.persist();
            // Selecting a method again after a failure should retry it.
            let key = self.result_key_for(&name, &variant_id);
            if matches!(self.results.get(&key), Some(ResultState::Error { .. })) {
                self.results.remove(&key);
            }
            if self.worker_error.is_some() && self.worker.is_none() {
                self.worker_error = None;
            }
        }
        self.open_select = None;
        cx.notify();
    }

    /// Pick the method shown in the page-1 toolbar. Nothing changes on the
    /// photographs until **Применить** is pressed.
    fn choose_global_variant(&mut self, variant_id: String, cx: &mut Context<Self>) {
        self.global_variant = variant_id;
        self.open_select = None;
        cx.notify();
    }

    /// Write the toolbar method into every photograph and refresh the feed.
    ///
    /// Each card reads its method from the review store, so the per-card
    /// dropdowns switch to the applied method as well and the photos request
    /// its result (cached overlays appear immediately).
    fn apply_global_variant(&mut self, cx: &mut Context<Self>) {
        let variant_id = self.global_variant.clone();
        if self.images.is_empty() {
            self.open_select = None;
            return;
        }
        let names: Vec<String> = self.images.iter().map(|item| item.name.clone()).collect();
        let updated = self.store.set_variant_for_all(
            names.iter().map(std::string::String::as_str),
            &variant_id,
        );
        self.persist();

        for name in &names {
            let key = self.result_key_for(name, &variant_id);
            if matches!(self.results.get(&key), Some(ResultState::Error { .. })) {
                self.results.remove(&key);
            }
        }
        if self.worker_error.is_some() && self.worker.is_none() {
            self.worker_error = None;
        }

        self.applied_global = Some((variant_id, updated));
        self.open_select = None;
        cx.notify();
    }

    fn toggle_verdict(&mut self, image_index: usize, verdict: Verdict, cx: &mut Context<Self>) {
        let Some(name) = self.images.get(image_index).map(|item| item.name.clone()) else {
            return;
        };

        let current = self.store.verdict_for(&name);
        let next = if current == verdict {
            Verdict::None
        } else {
            verdict
        };

        let default_variant = self.default_variant.clone();
        self.store.set_verdict(&name, next, &default_variant);
        self.persist();
        cx.notify();
    }

    fn result_key_for(&self, image_name: &str, variant: &str) -> String {
        if variant == "original" {
            let signature =
                results::original_signature(&self.dataset_key, self.visible_classes());
            return results::result_key(&signature, image_name);
        }
        let signature = match self.methods.method(variant) {
            Some(method) => {
                results::method_signature(method, self.confidence, &self.checkpoint_stamp)
            }
            None => format!("missing|{variant}"),
        };
        results::result_key(&signature, image_name)
    }

    /// Resolve the photo shown on the right: a cached overlay, a local original
    /// mask overlay, or a request to the SAM 3 worker.
    fn result_state(
        &mut self,
        image_name: &str,
        variant: &str,
        cx: &mut Context<Self>,
    ) -> ResultState {
        // A saved manual edit takes priority over whatever the method produced.
        // A record whose mask file disappeared is dropped instead of hiding the
        // method result behind a permanent error.
        if let Some(record) = self.edits.get(variant, image_name).cloned() {
            if edits::mask_path(&self.edits_dir, &record).is_file() {
                let cache_key = format!(
                    "edit|{}|{}|{}",
                    edits::edit_key(variant, image_name),
                    record.updated,
                    self.visible_classes().tag()
                );
                if let Some(state) = self.results.get(&cache_key) {
                    return state.clone();
                }
                let state = self.edit_result_state(image_name, variant, &record);
                if matches!(state, ResultState::Ready { .. }) {
                    self.results.insert(cache_key, state.clone());
                }
                return state;
            }
            self.edits.remove(variant, image_name);
            self.persist_edits();
        }

        let key = self.result_key_for(image_name, variant);
        if let Some(state) = self.results.get(&key) {
            return state.clone();
        }

        let output = results::overlay_path(&self.masks_dir, &key);
        if output.is_file() {
            let metadata = results::read_metadata(&self.masks_dir, &key).unwrap_or_default();
            let state = ResultState::Ready {
                path: output,
                instances: metadata.instances,
                score: metadata.score,
                image_size: metadata.image_size,
                boxes: metadata.boxes,
                edited: false,
            };
            self.results.insert(key, state.clone());
            return state;
        }

        if variant == "original" {
            let state = self.build_original_result(image_name, &key);
            self.results.insert(key, state.clone());
            return state;
        }

        let Some(method) = self.methods.method(variant).cloned() else {
            let state = ResultState::Error {
                message: t(
                    "Способ больше не существует",
                    "This method no longer exists",
                )
                .to_string(),
            };
            self.results.insert(key, state.clone());
            return state;
        };
        if let Some(problem) = method_problem(&method) {
            let state = ResultState::Error { message: problem };
            self.results.insert(key, state.clone());
            return state;
        }
        if self.inflight.contains(&key) || self.inflight.len() >= MAX_INFLIGHT {
            return ResultState::Loading {
                message: t("В очереди на SAM 3", "Queued for SAM 3").to_string(),
            };
        }
        if !self.checkpoint_path.is_file() {
            let state = ResultState::Error {
                message: tr!(
                    "Чекпоинт SAM 3 не найден: {}",
                    "SAM 3 checkpoint not found: {}",
                    self.checkpoint_path.display()
                ),
            };
            self.results.insert(key, state.clone());
            return state;
        }
        if let Err(error) = self.ensure_worker() {
            let state = ResultState::Error { message: error };
            self.results.insert(key, state.clone());
            return state;
        }

        let payload = self.worker_payload(&method, image_name, &key, &output);
        let Some(worker) = self.worker.as_ref() else {
            let state = ResultState::Error {
                message: t(
                    "SAM 3 worker не запущен",
                    "SAM 3 worker is not running",
                )
                .to_string(),
            };
            self.results.insert(key, state.clone());
            return state;
        };
        let receiver = worker.request(payload);
        self.inflight.insert(key.clone());
        let state = ResultState::Loading {
            message: tr!(
                "SAM 3: применяем «{}»",
                "SAM 3: applying “{}”",
                method.name
            ),
        };
        self.results.insert(key.clone(), state.clone());

        cx.spawn(async move |this, cx| {
            let response = receiver.await;
            this.update(cx, |this, cx| this.finish_result(key, response, cx))
                .ok();
        })
        .detach();

        state
    }

    fn build_original_result(&self, image_name: &str, key: &str) -> ResultState {
        let Some(mask_path) = results::semantic_mask_path(&self.dataset_dir, image_name) else {
            return ResultState::Error {
                message: tr!(
                    "Нет исходной маски для {image_name}",
                    "No original mask for {image_name}"
                ),
            };
        };
        let image_path = self.dataset_dir.join(image_name);
        let output = results::overlay_path(&self.masks_dir, key);
        let visible = self.visible_classes();
        match results::write_original_overlay(&image_path, &mask_path, &output, visible) {
            Ok(overlay) => {
                let boxes = if visible.tobacco {
                    overlay.boxes.clone()
                } else {
                    Vec::new()
                };
                let instances = if visible.tobacco {
                    Some(boxes.len())
                } else {
                    None
                };
                let metadata = ResultMetadata {
                    instances,
                    score: None,
                    image_size: Some(overlay.image_size),
                    boxes: boxes.clone(),
                };
                let _ = results::write_metadata(&self.masks_dir, key, &metadata);
                ResultState::Ready {
                    path: output,
                    instances,
                    score: None,
                    image_size: metadata.image_size,
                    boxes,
                    edited: false,
                }
            }
            Err(error) => ResultState::Error { message: error },
        }
    }

    fn ensure_worker(&mut self) -> Result<(), String> {
        if self.worker.as_ref().is_some_and(Sam3Worker::is_alive) {
            return Ok(());
        }
        self.worker = None;
        if let Some(error) = self.worker_error.clone() {
            return Err(error);
        }
        match Sam3Worker::start(
            self.python_path.clone(),
            results::worker_script(),
            results::worker_log_path(&self.masks_dir),
        ) {
            Ok(worker) => {
                self.worker = Some(worker);
                Ok(())
            }
            Err(error) => {
                self.worker_error = Some(error.clone());
                Err(error)
            }
        }
    }

    fn worker_payload(
        &self,
        method: &DetectionMethod,
        image_name: &str,
        key: &str,
        output: &Path,
    ) -> serde_json::Value {
        // Reference prompts depend only on the samples and checkpoint, not on
        // the target image, so the worker can encode them once per method.
        let method_key = match method.kind {
            MethodKind::ReferenceBox => results::result_key(
                &results::method_signature(method, self.confidence, &self.checkpoint_stamp),
                "",
            ),
            MethodKind::Prompt => key.to_string(),
        };
        let samples: Vec<&ReferenceSample> = method
            .samples
            .iter()
            .filter(|sample| sample.box_xywh.is_some())
            .collect();
        serde_json::json!({
            "id": key,
            "image": self.dataset_dir.join(image_name).display().to_string(),
            "output": output.display().to_string(),
            "kind": method.kind.worker_kind(),
            "prompt": method.prompt,
            "samples": samples,
            "method_key": method_key,
            "dataset_dir": self.dataset_dir.display().to_string(),
            "checkpoint": self.checkpoint_path.display().to_string(),
            "confidence": self.confidence,
        })
    }

    fn finish_result(
        &mut self,
        key: String,
        response: Result<WorkerResponse, oneshot::Canceled>,
        cx: &mut Context<Self>,
    ) {
        self.inflight.remove(&key);
        let state = match response {
            Ok(response) if response.ok => {
                let expected_mask = results::mask_path(&self.masks_dir, &key);
                if !expected_mask.is_file()
                    && let Some(mask) = response.mask.as_ref().filter(|path| path.is_file())
                {
                    let _ = std::fs::copy(mask, &expected_mask);
                }
                let path = response
                    .output
                    .clone()
                    .filter(|path| path.is_file())
                    .unwrap_or_else(|| results::overlay_path(&self.masks_dir, &key));
                if path.is_file() {
                    let metadata = ResultMetadata {
                        instances: response.instances,
                        score: response.score,
                        image_size: response.image_size,
                        boxes: response.boxes.clone(),
                    };
                    let _ = results::write_metadata(&self.masks_dir, &key, &metadata);
                    ResultState::Ready {
                        path,
                        instances: response.instances,
                        score: response.score,
                        image_size: response.image_size,
                        boxes: response.boxes,
                        edited: false,
                    }
                } else {
                    ResultState::Error {
                        message: t(
                            "SAM 3 не записал файл результата",
                            "SAM 3 did not write the result file",
                        )
                        .to_string(),
                    }
                }
            }
            Ok(response) => ResultState::Error {
                message: response
                    .error
                    .unwrap_or_else(|| {
                        t("SAM 3 вернул ошибку", "SAM 3 returned an error").to_string()
                    }),
            },
            Err(_) => ResultState::Error {
                message: t("SAM 3 worker недоступен", "SAM 3 worker is unavailable").to_string(),
            },
        };
        self.results.insert(key, state);
        cx.notify();
        self.export_tick(cx);
    }

    /// Overlay for a saved manual edit. The class mask is the source of truth;
    /// this only regenerates the tinted PNG when it is missing.
    fn edit_result_state(
        &self,
        image_name: &str,
        variant: &str,
        record: &EditRecord,
    ) -> ResultState {
        let key = edits::edit_key(variant, image_name);
        let visible = self.visible_classes();
        let overlay = edits::overlay_path(&self.edits_dir, &key, record.updated, visible);
        let mask = match edits::read_mask(&self.edits_dir, record) {
            Ok(mask) => mask,
            Err(error) => return ResultState::Error { message: error },
        };

        if !overlay.is_file() {
            let image_path = self.dataset_dir.join(image_name);
            let image = match image::open(&image_path) {
                Ok(image) => image.to_rgb8(),
                Err(error) => {
                    return ResultState::Error {
                        message: tr!(
                            "Не удалось открыть {}: {error}",
                            "Could not open {}: {error}",
                            image_path.display()
                        ),
                    };
                }
            };
            if let Err(error) = results::write_class_overlay(&image, &mask, &overlay, visible) {
                return ResultState::Error { message: error };
            }
        }

        let boxes = if visible.tobacco {
            record.boxes.clone()
        } else {
            Vec::new()
        };
        let instances = if visible.tobacco {
            Some(boxes.len())
        } else {
            None
        };
        ResultState::Ready {
            path: overlay,
            instances,
            score: None,
            image_size: Some([mask.width(), mask.height()]),
            boxes,
            edited: true,
        }
    }

    /// Whether the active method of a photograph exposes a mask the editor can
    /// open. The dataset baseline always can; SAM 3 results need their binary
    /// mask file, which the worker writes next to the overlay.
    fn can_edit(&self, image_name: &str, variant: &str, result: &ResultState) -> bool {
        if let Some(record) = self.edits.get(variant, image_name) {
            return edits::mask_path(&self.edits_dir, record).is_file();
        }
        if variant == "original" {
            return results::semantic_mask_path(&self.dataset_dir, image_name).is_some();
        }
        if !matches!(result, ResultState::Ready { .. }) {
            return false;
        }
        let key = self.result_key_for(image_name, variant);
        results::mask_path(&self.masks_dir, &key).is_file()
    }

    fn open_editor(&mut self, image_index: usize, cx: &mut Context<Self>) {
        let Some(item) = self.images.get(image_index) else {
            return;
        };
        let image_name = item.name.clone();
        let variant = self.store.variant_for(&image_name, &self.default_variant);
        let (method_name, _) = self.method_label(&variant);

        let (mask, boxes, started_from_edit) =
            if let Some(record) = self.edits.get(&variant, &image_name).cloned() {
                match edits::read_mask(&self.edits_dir, &record) {
                    Ok(mask) => (mask, record.boxes.clone(), true),
                    Err(error) => {
                        self.edits_error = Some(error);
                        cx.notify();
                        return;
                    }
                }
            } else if variant == "original" {
                let Some(mask_path) = results::semantic_mask_path(&self.dataset_dir, &image_name)
                else {
                    self.edits_error = Some(tr!(
                        "Нет исходной маски для {image_name}",
                        "No original mask for {image_name}"
                    ));
                    cx.notify();
                    return;
                };
                match results::read_class_mask(&mask_path) {
                    Ok(mask) => {
                        let boxes = results::tobacco_boxes(&mask);
                        (mask, boxes, false)
                    }
                    Err(error) => {
                        self.edits_error = Some(error);
                        cx.notify();
                        return;
                    }
                }
            } else {
                let result = self.result_state(&image_name, &variant, cx);
                let boxes = match &result {
                    ResultState::Ready { boxes, .. } => boxes.clone(),
                    ResultState::Loading { .. } => {
                        self.edits_error = Some(t(
                            "Дождитесь результата SAM 3, затем повторите.",
                            "Wait for the SAM 3 result, then try again.",
                        )
                        .to_string());
                        cx.notify();
                        return;
                    }
                    ResultState::Error { message } => {
                        self.edits_error = Some(message.clone());
                        cx.notify();
                        return;
                    }
                };
                let key = self.result_key_for(&image_name, &variant);
                let mask_path = results::mask_path(&self.masks_dir, &key);
                match results::read_class_mask(&mask_path) {
                    Ok(mask) => {
                        // SAM 3 writes a binary mask; normalise it to class 1.
                        (results::binary_to_class(&mask, 1), boxes, false)
                    }
                    Err(error) => {
                        self.edits_error = Some(tr!(
                            "{error}. Пересчитайте результат способа (кэш масок устарел).",
                            "{error}. Recompute the method result (the mask cache is stale)."
                        ));
                        cx.notify();
                        return;
                    }
                }
            };

        let image_path = self.dataset_dir.join(&image_name);
        let base = match image::open(&image_path) {
            Ok(image) => image.to_rgb8(),
            Err(error) => {
                self.edits_error = Some(tr!(
                    "Не удалось открыть {}: {error}",
                    "Could not open {}: {error}",
                    image_path.display()
                ));
                cx.notify();
                return;
            }
        };
        if base.dimensions() != mask.dimensions() {
            self.edits_error = Some(tr!(
                "Маска {}x{} не совпадает с фотографией {}x{}",
                "Mask {}x{} does not match the photograph {}x{}",
                mask.width(),
                mask.height(),
                base.width(),
                base.height()
            ));
            cx.notify();
            return;
        }

        self.edits_error = None;
        self.editor = Some(MaskEditor {
            image_index,
            image_name,
            method_id: variant,
            method_name,
            image_size: [mask.width(), mask.height()],
            base,
            mask,
            boxes,
            selected_box: None,
            tool: EditTool::Tobacco,
            brush_radius: 14.0,
            drag: None,
            draw: None,
            last_paint: None,
            canvas_rect: Rc::new(Cell::new((0.0, 0.0, 0.0, 0.0))),
            preview: PathBuf::new(),
            last_preview_at: Instant::now(),
            dirty: false,
            started_from_edit,
            status: None,
            status_error: false,
        });
        self.page = Page::Editor;
        self.open_select = None;
        self.refresh_editor_preview();
        cx.notify();
    }

    fn close_editor(&mut self, cx: &mut Context<Self>) {
        self.take_editor();
        self.page = Page::Review;
        cx.notify();
    }

    fn take_editor(&mut self) -> Option<MaskEditor> {
        let editor = self.editor.take()?;
        if !editor.preview.as_os_str().is_empty() {
            let _ = std::fs::remove_file(&editor.preview);
        }
        Some(editor)
    }

    /// Rewrite the tinted preview PNG from the current class mask.
    fn refresh_editor_preview(&mut self) {
        let Some(editor) = self.editor.as_mut() else {
            return;
        };
        let key = edits::edit_key(&editor.method_id, &editor.image_name);
        // A unique file name per refresh defeats the image cache: GPUI keys
        // decoded images by path, so rewriting one path would show a stale PNG.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = self
            .edits_dir
            .join(format!("preview-{key}-{stamp}.png"));
        match results::write_class_overlay(&editor.base, &editor.mask, &path, editor.visible()) {
            Ok(_) => {
                let previous = std::mem::replace(&mut editor.preview, path.clone());
                editor.last_preview_at = Instant::now();
                if !previous.as_os_str().is_empty() && previous != path {
                    let _ = std::fs::remove_file(previous);
                }
            }
            Err(error) => {
                editor.status = Some(error);
                editor.status_error = true;
            }
        }
    }

    fn save_editor(&mut self, cx: &mut Context<Self>) {
        let Some(editor) = self.editor.as_ref() else {
            return;
        };
        let key = edits::edit_key(&editor.method_id, &editor.image_name);
        let file_name = edits::mask_file_name(&key);
        if let Err(error) = edits::write_mask(&self.edits_dir, &file_name, &editor.mask) {
            if let Some(editor) = self.editor.as_mut() {
                editor.status = Some(error);
                editor.status_error = true;
            }
            cx.notify();
            return;
        }

        let updated = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_millis() as u64)
            .unwrap_or(0);
        let record = EditRecord {
            mask: file_name,
            image_size: [editor.mask.width(), editor.mask.height()],
            boxes: editor.boxes.clone(),
            updated,
        };
        let method_id = editor.method_id.clone();
        let image_name = editor.image_name.clone();
        self.edits.insert(&method_id, &image_name, record);
        self.persist_edits();
        edits::clear_overlays(&self.edits_dir, &key);

        if let Some(editor) = self.editor.as_mut() {
            editor.dirty = false;
            editor.started_from_edit = true;
            editor.status = Some(tr!(
                "Сохранено для способа «{}» · {}",
                "Saved for method “{}” · {}",
                editor.method_name,
                editor.image_name
            ));
            editor.status_error = false;
        }
        cx.notify();
    }

    /// Delete the saved edit and reopen the editor from the method output.
    fn revert_editor(&mut self, cx: &mut Context<Self>) {
        let Some(editor) = self.editor.as_ref() else {
            return;
        };
        let image_index = editor.image_index;
        let method_id = editor.method_id.clone();
        let image_name = editor.image_name.clone();
        if let Some(record) = self.edits.remove(&method_id, &image_name) {
            edits::remove_mask(&self.edits_dir, &record);
        }
        edits::clear_overlays(&self.edits_dir, &edits::edit_key(&method_id, &image_name));
        self.persist_edits();
        self.take_editor();
        self.page = Page::Review;
        self.open_editor(image_index, cx);
    }

    fn editor_norm(&self, position: Point<gpui::Pixels>) -> Option<[f32; 2]> {
        let editor = self.editor.as_ref()?;
        let (origin_x, origin_y, width, height) = editor.canvas_rect.get();
        if width <= 1.0 || height <= 1.0 {
            return None;
        }
        let (left, top, fitted_width, fitted_height) =
            fit_rect(width, height, editor.image_size);
        let x = (f32::from(position.x) - origin_x - left) / fitted_width;
        let y = (f32::from(position.y) - origin_y - top) / fitted_height;
        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
            return None;
        }
        Some([x, y])
    }

    fn editor_mouse_down(&mut self, event: &MouseDownEvent, cx: &mut Context<Self>) {
        let Some(normalized) = self.editor_norm(event.position) else {
            return;
        };
        let Some(editor) = self.editor.as_mut() else {
            return;
        };
        if editor.tool == EditTool::Boxes {
            let (width, height) = (editor.image_size[0] as f32, editor.image_size[1] as f32);
            if let Some((index, kind)) = hit_box(&editor.boxes, normalized, 10.0 / width, 10.0 / height)
            {
                editor.selected_box = Some(index);
                editor.drag = Some(BoxDrag {
                    index,
                    kind,
                    start: normalized,
                    original: editor.boxes[index].box_xywh,
                });
                editor.draw = None;
            } else {
                editor.selected_box = None;
                editor.draw = Some(DrawBox {
                    start: normalized,
                    current: normalized,
                });
            }
        } else {
            editor.last_paint = Some(normalized);
            paint_editor_stroke(editor, normalized, normalized);
            self.refresh_editor_preview();
        }
        cx.notify();
    }

    fn editor_mouse_move(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        if event.pressed_button != Some(MouseButton::Left) {
            return;
        }
        let Some(normalized) = self.editor_norm(event.position) else {
            return;
        };
        let Some(editor) = self.editor.as_mut() else {
            return;
        };
        if editor.tool == EditTool::Boxes {
            if let Some(drag) = editor.drag {
                let (width, height) = (editor.image_size[0] as f32, editor.image_size[1] as f32);
                let dx = normalized[0] - drag.start[0];
                let dy = normalized[1] - drag.start[1];
                let tolerance = (10.0 / width, 10.0 / height);
                if let Some(instance) = editor.boxes.get_mut(drag.index) {
                    instance.box_xywh = drag_box(drag, dx, dy, tolerance);
                    editor.status = None;
                    editor.status_error = false;
                    editor.dirty = true;
                }
            } else if let Some(draw) = editor.draw.as_mut() {
                draw.current = normalized;
            }
        } else {
            let from = editor.last_paint.unwrap_or(normalized);
            paint_editor_stroke(editor, from, normalized);
            editor.last_paint = Some(normalized);
            let now = Instant::now();
            if now.duration_since(editor.last_preview_at) > Duration::from_millis(55) {
                self.refresh_editor_preview();
            }
        }
        cx.notify();
    }

    fn editor_mouse_up(&mut self, event: &MouseUpEvent, cx: &mut Context<Self>) {
        let Some(editor) = self.editor.as_mut() else {
            return;
        };
        if editor.tool == EditTool::Boxes {
            if editor.drag.take().is_some() {
                editor.dirty = true;
            } else if let Some(draw) = editor.draw.take() {
                let left = draw.start[0].min(draw.current[0]);
                let top = draw.start[1].min(draw.current[1]);
                let width = (draw.start[0] - draw.current[0]).abs();
                let height = (draw.start[1] - draw.current[1]).abs();
                if width >= 0.01 && height >= 0.01 {
                    editor.boxes.push(InstanceBox {
                        box_xywh: [left, top, width, height],
                        score: None,
                    });
                    editor.selected_box = Some(editor.boxes.len() - 1);
                    editor.dirty = true;
                    editor.status = None;
                    editor.status_error = false;
                }
            }
        } else {
            let _ = event;
            editor.last_paint = None;
            editor.dirty = true;
            self.refresh_editor_preview();
        }
        cx.notify();
    }

    fn delete_editor_box(&mut self, index: usize, cx: &mut Context<Self>) {
        if let Some(editor) = self.editor.as_mut()
            && index < editor.boxes.len()
        {
            editor.boxes.remove(index);
            editor.selected_box = None;
            editor.dirty = true;
            editor.status = None;
            editor.status_error = false;
        }
        cx.notify();
    }

    fn set_editor_tool(&mut self, tool: EditTool, cx: &mut Context<Self>) {
        if let Some(editor) = self.editor.as_mut() {
            editor.tool = tool;
            editor.drag = None;
            editor.draw = None;
            editor.last_paint = None;
        }
        cx.notify();
    }

    fn change_brush_radius(&mut self, delta: f32, cx: &mut Context<Self>) {
        if let Some(editor) = self.editor.as_mut() {
            editor.brush_radius = (editor.brush_radius + delta).clamp(4.0, 90.0);
        }
        cx.notify();
    }

    fn set_show_tobacco(&mut self, value: bool, cx: &mut Context<Self>) {
        self.show_tobacco = value;
        cx.notify();
    }

    fn set_show_weed(&mut self, value: bool, cx: &mut Context<Self>) {
        self.show_weed = value;
        cx.notify();
    }

    fn all_good(&self) -> bool {
        !self.images.is_empty()
            && self
                .images
                .iter()
                .all(|item| self.store.verdict_for(&item.name) == Verdict::Good)
    }

    /// The bulk button marks every photo good; when every photo is already
    /// good, the same button clears all verdicts again.
    fn toggle_all_good(&mut self, cx: &mut Context<Self>) {
        let clear = self.all_good();
        let verdict = if clear { Verdict::None } else { Verdict::Good };
        let names: Vec<String> = self.images.iter().map(|item| item.name.clone()).collect();
        let default_variant = self.default_variant.clone();
        let updated = self.store.set_verdict_for_all(
            names.iter().map(String::as_str),
            verdict,
            &default_variant,
        );
        self.persist();
        self.bulk_status = Some(if clear {
            tr!("Отметки сняты: {updated} фото", "Verdicts cleared: {updated} photos")
        } else {
            tr!("Отмечено: {updated} фото", "Marked: {updated} photos")
        });
        cx.notify();
    }

    fn choose_export_root(&mut self, cx: &mut Context<Self>) {
        let Some(folder) = folder_picker::pick_folder() else {
            return;
        };
        self.export_root = folder;
        self.export_error = None;
        if let Err(error) = export::remember_root(&self.export_root) {
            self.export_error = Some(error);
        }
        cx.notify();
    }

    fn start_export(&mut self, cx: &mut Context<Self>) {
        if self.export.as_ref().is_some_and(|job| !job.finished) {
            return;
        }
        let items: Vec<ExportItem> = self
            .images
            .iter()
            .enumerate()
            .filter(|(_, item)| self.store.verdict_for(&item.name) == Verdict::Good)
            .map(|(_, item)| {
                let method_id = self.store.variant_for(&item.name, &self.default_variant);
                let (method_name, _) = self.method_label(&method_id);
                ExportItem {
                    image_name: item.name.clone(),
                    method_id,
                    method_name,
                }
            })
            .collect();
        if items.is_empty() {
            self.export = None;
            self.export_error = Some(
                t(
                    "Нет фотографий с отметкой «пиздато» — сначала отметьте их.",
                    "No photographs are marked “good” — mark some first.",
                )
                .to_string(),
            );
            cx.notify();
            return;
        }

        let dir = match export::create_run_dir(&self.export_root) {
            Ok(dir) => dir,
            Err(error) => {
                self.export = None;
                self.export_error = Some(error);
                cx.notify();
                return;
            }
        };
        self.export_error = None;
        self.export = Some(ExportJob {
            dir,
            items,
            index: 0,
            rows: Vec::new(),
            errors: Vec::new(),
            status: t("Экспорт: готовим маски…", "Export: preparing masks…").to_string(),
            finished: false,
            cancelled: false,
        });
        self.export_tick(cx);
        cx.notify();
    }

    fn finish_export(&mut self) {
        let Some(job) = self.export.as_ref() else {
            return;
        };
        let dir = job.dir.clone();
        let rows = job.rows.clone();
        let errors = job.errors.clone();
        let total = job.items.len();
        let cancelled = job.cancelled;
        let dataset = self.dataset_key.clone();
        let result = export::finish(&dir, &dataset, rows, errors.clone(), cancelled);
        if let Some(job) = self.export.as_mut() {
            job.finished = true;
            match result {
                Ok(_) => {
                    let result_label = if cancelled {
                        t("Отменено", "Cancelled")
                    } else {
                        t("Готово", "Done")
                    };
                    job.status = tr!(
                        "{}: {}/{total} фото → {} (ошибок: {})",
                        "{}: {}/{total} photos → {} (errors: {})",
                        result_label,
                        job.index,
                        tail_path(&dir, 3),
                        errors.len()
                    );
                }
                Err(error) => {
                    job.status = tr!(
                        "Не удалось записать манифест: {error}",
                        "Could not write the manifest: {error}"
                    );
                }
            }
        }
    }

    fn cancel_export(&mut self, cx: &mut Context<Self>) {
        let Some(job) = self.export.as_mut() else {
            return;
        };
        if job.finished {
            return;
        }
        job.cancelled = true;
        self.finish_export();
        cx.notify();
    }

    /// Move the export forward until it needs a SAM 3 result that is not ready.
    fn export_tick(&mut self, cx: &mut Context<Self>) {
        const EXPORT_BATCH: usize = 4;
        let mut processed = 0;
        loop {
            let Some(job) = self.export.as_ref() else {
                return;
            };
            if job.finished {
                return;
            }
            if job.index >= job.items.len() {
                self.finish_export();
                cx.notify();
                return;
            }
            let total = job.items.len();
            let item = job.items[job.index].clone();

            if processed >= EXPORT_BATCH {
                // Writing masks and overlays is CPU work; yielding keeps the
                // window responsive while a large export is running.
                if let Some(job) = self.export.as_mut() {
                    job.status = tr!(
                        "Экспорт: {}/{total}…",
                        "Export: {}/{total}…",
                        job.index
                    );
                }
                cx.notify();
                let timer = cx
                    .background_executor()
                    .timer(Duration::from_millis(16));
                cx.spawn(async move |this, cx| {
                    timer.await;
                    this.update(cx, |this, cx| this.export_tick(cx)).ok();
                })
                .detach();
                return;
            }
            processed += 1;

            match self.export_tobacco_mask(&item, cx) {
                ExportMaskOutcome::Pending => {
                    if let Some(job) = self.export.as_mut() {
                        job.status = format!(
                            "SAM 3: {} ({}/{total})",
                            item.image_name,
                            job.index + 1
                        );
                    }
                    cx.notify();
                    return;
                }
                ExportMaskOutcome::Failed(error) => {
                    if let Some(job) = self.export.as_mut() {
                        job.errors.push(format!("{}: {error}", item.image_name));
                        job.index += 1;
                    }
                    continue;
                }
                ExportMaskOutcome::Ready(tobacco, edited) => {
                    let Some(mask_path) =
                        results::semantic_mask_path(&self.dataset_dir, &item.image_name)
                    else {
                        if let Some(job) = self.export.as_mut() {
                            job.errors.push(tr!(
                                "{}: нет исходной маски weed",
                                "{}: no original weed mask",
                                item.image_name
                            ));
                            job.index += 1;
                        }
                        continue;
                    };
                    let weed = match results::read_class_mask(&mask_path) {
                        Ok(mask) => results::class_binary(&mask, 2),
                        Err(error) => {
                            if let Some(job) = self.export.as_mut() {
                                job.errors.push(format!("{}: {error}", item.image_name));
                                job.index += 1;
                            }
                            continue;
                        }
                    };
                    let source = self.dataset_dir.join(&item.image_name);
                    let dir = self.export.as_ref().unwrap().dir.clone();
                    let result = export::write_item(
                        &dir,
                        ExportInput {
                            image_name: &item.image_name,
                            source_image: &source,
                            method_id: &item.method_id,
                            method_name: &item.method_name,
                            edited,
                            tobacco: &tobacco,
                            weed: &weed,
                        },
                    );
                    if let Some(job) = self.export.as_mut() {
                        match result {
                            Ok(row) => job.rows.push(row),
                            Err(error) => job
                                .errors
                                .push(format!("{}: {error}", item.image_name)),
                        }
                        job.index += 1;
                        job.status = tr!("Экспорт: {}/{total}", "Export: {}/{total}", job.index);
                    }
                    cx.notify();
                }
            }
        }
    }

    /// Tobacco mask that is active for an export item: manual edit first, then
    /// the selected method, then the dataset baseline.
    fn export_tobacco_mask(
        &mut self,
        item: &ExportItem,
        cx: &mut Context<Self>,
    ) -> ExportMaskOutcome {
        if let Some(record) = self
            .edits
            .get(&item.method_id, &item.image_name)
            .cloned()
        {
            return match edits::read_mask(&self.edits_dir, &record) {
                Ok(mask) => ExportMaskOutcome::Ready(results::class_binary(&mask, 1), true),
                Err(error) => ExportMaskOutcome::Failed(error),
            };
        }
        if item.method_id == "original" {
            let Some(mask_path) =
                results::semantic_mask_path(&self.dataset_dir, &item.image_name)
            else {
                return ExportMaskOutcome::Failed(t("Нет исходной маски", "No original mask").to_string());
            };
            return match results::read_class_mask(&mask_path) {
                Ok(mask) => ExportMaskOutcome::Ready(results::class_binary(&mask, 1), false),
                Err(error) => ExportMaskOutcome::Failed(error),
            };
        }

        let state = self.result_state(&item.image_name, &item.method_id, cx);
        match state {
            ResultState::Loading { .. } => ExportMaskOutcome::Pending,
            ResultState::Error { message } => ExportMaskOutcome::Failed(message),
            ResultState::Ready { edited, .. } => {
                let key = self.result_key_for(&item.image_name, &item.method_id);
                let path = results::mask_path(&self.masks_dir, &key);
                match results::read_class_mask(&path) {
                    Ok(mask) => {
                        ExportMaskOutcome::Ready(results::threshold_binary(&mask, 127), edited)
                    }
                    Err(error) => ExportMaskOutcome::Failed(error),
                }
            }
        }
    }

    fn scroll_metrics(&self) -> (f32, f32, f32) {
        let state = self.scroll_handle.0.borrow();
        let base = &state.base_handle;
        let viewport = f32::from(base.bounds().size.height).max(1.0);
        let max_offset = f32::from(base.max_offset().height).max(0.0);
        let offset = (-f32::from(base.offset().y)).clamp(0.0, max_offset);
        (viewport, max_offset, offset)
    }

    fn set_feed_offset(&self, offset: f32) {
        let state = self.scroll_handle.0.borrow();
        let max_offset = f32::from(state.base_handle.max_offset().height).max(0.0);
        let offset = offset.clamp(0.0, max_offset);
        state.base_handle.set_offset(point(px(0.0), px(-offset)));
    }

    fn scrollbar_track_down(&mut self, event: &MouseDownEvent, cx: &mut Context<Self>) {
        let (left, top, _, height) = self.scrollbar_rect.get();
        let _ = left;
        let (viewport, max_offset, _) = self.scroll_metrics();
        let track_height = if height > 0.0 { height } else { viewport };
        let thumb_height = self.scrollbar_thumb_height(viewport, max_offset, track_height);
        let travel = (track_height - thumb_height).max(1.0);
        let local = f32::from(event.position.y) - top;
        let thumb_top = (local - thumb_height / 2.0).clamp(0.0, travel);
        let offset = if max_offset > 0.0 {
            thumb_top / travel * max_offset
        } else {
            0.0
        };
        self.set_feed_offset(offset);
        self.scrollbar_drag = Some(ScrollbarDrag {
            grab: thumb_height / 2.0,
            thumb_height,
            track_height,
            max_offset,
        });
        cx.notify();
    }

    fn scrollbar_thumb_down(&mut self, event: &MouseDownEvent, cx: &mut Context<Self>) {
        let (_, top, _, height) = self.scrollbar_rect.get();
        let (viewport, max_offset, offset) = self.scroll_metrics();
        let track_height = if height > 0.0 { height } else { viewport };
        let thumb_height = self.scrollbar_thumb_height(viewport, max_offset, track_height);
        let travel = (track_height - thumb_height).max(1.0);
        let thumb_top = if max_offset > 0.0 {
            offset / max_offset * travel
        } else {
            0.0
        };
        self.scrollbar_drag = Some(ScrollbarDrag {
            grab: f32::from(event.position.y) - (top + thumb_top),
            thumb_height,
            track_height,
            max_offset,
        });
        cx.notify();
    }

    fn scrollbar_thumb_height(&self, viewport: f32, max_offset: f32, track_height: f32) -> f32 {
        if max_offset <= 0.0 || viewport <= 0.0 || track_height <= 0.0 {
            return track_height.max(0.0);
        }
        let content = viewport + max_offset;
        (track_height * viewport / content)
            .clamp(32.0, track_height)
            .min(track_height)
    }

    fn update_scrollbar_drag(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some(drag) = self.scrollbar_drag else {
            return;
        };
        let (_, top, _, _) = self.scrollbar_rect.get();
        let local = f32::from(event.position.y) - top;
        let travel = (drag.track_height - drag.thumb_height).max(1.0);
        let thumb_top = (local - drag.grab).clamp(0.0, travel);
        let offset = if drag.max_offset > 0.0 {
            thumb_top / travel * drag.max_offset
        } else {
            0.0
        };
        self.set_feed_offset(offset);
        cx.notify();
    }

    fn input_buffer_mut(&mut self, target: InputTarget) -> Option<&mut String> {
        match target {
            InputTarget::NewMethodName => self.new_method.as_mut().map(|draft| &mut draft.name),
            InputTarget::NewMethodPrompt => self.new_method.as_mut().map(|draft| &mut draft.prompt),
            InputTarget::PickerSearch => self
                .reference_editor
                .as_mut()
                .map(|editor| &mut editor.picker_query),
        }
    }

    fn on_input_key(
        &mut self,
        target: InputTarget,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match event.keystroke.key.as_str() {
            "backspace" => {
                if let Some(buffer) = self.input_buffer_mut(target) {
                    buffer.pop();
                }
                cx.notify();
                return;
            }
            "escape" => {
                if target == InputTarget::PickerSearch {
                    self.close_picker(window, cx);
                } else {
                    self.close_new_method(cx);
                }
                return;
            }
            "enter" => {
                match target {
                    InputTarget::NewMethodName => {
                        let is_reference = self
                            .new_method
                            .as_ref()
                            .is_some_and(|draft| draft.kind == NewMethodKind::ReferenceBox);
                        if is_reference {
                            self.submit_new_method(window, cx);
                        } else {
                            self.active_input = Some(InputTarget::NewMethodPrompt);
                            window.focus(&self.input_focus);
                            cx.notify();
                        }
                    }
                    InputTarget::NewMethodPrompt => self.submit_new_method(window, cx),
                    InputTarget::PickerSearch => {}
                }
                return;
            }
            _ => {}
        }

        let modifiers = &event.keystroke.modifiers;
        if modifiers.control || modifiers.alt || modifiers.platform {
            return;
        }
        // Synthetic key events on Windows sometimes carry the printable key only
        // in `key`, with an empty `key_char`; fall back to it for ASCII input.
        let text = event
            .keystroke
            .key_char
            .as_deref()
            .filter(|text| !text.is_empty())
            .or_else(|| {
                let key = event.keystroke.key.as_str();
                if key == "space" {
                    Some(" ")
                } else if key.chars().count() == 1
                    && key.chars().all(|character| !character.is_control())
                {
                    Some(key)
                } else {
                    None
                }
            });
        let Some(text) = text else {
            return;
        };
        if text.chars().any(char::is_control) {
            return;
        }
        if let Some(buffer) = self.input_buffer_mut(target)
            && buffer.chars().count() < 120
        {
            buffer.push_str(text);
        }
        cx.notify();
    }

    fn open_new_method(
        &mut self,
        kind: NewMethodKind,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (name, prompt) = match kind {
            NewMethodKind::Prompt => ("tobacco plant".to_string(), "tobacco plant".to_string()),
            NewMethodKind::ReferenceBox => ("Reference box".to_string(), String::new()),
        };
        self.new_method = Some(NewMethodDraft { kind, name, prompt });
        self.active_input = Some(InputTarget::NewMethodName);
        window.focus(&self.input_focus);
        cx.notify();
    }

    fn close_new_method(&mut self, cx: &mut Context<Self>) {
        self.new_method = None;
        self.active_input = None;
        cx.notify();
    }

    fn set_new_method_kind(
        &mut self,
        kind: NewMethodKind,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(draft) = self.new_method.as_mut() else {
            return;
        };
        draft.kind = kind;
        match kind {
            NewMethodKind::Prompt => {
                if draft.prompt.trim().is_empty() {
                    draft.prompt = "tobacco plant".to_string();
                }
                if draft.name.trim().is_empty() || draft.name == "Reference box" {
                    draft.name = draft.prompt.clone();
                }
            }
            NewMethodKind::ReferenceBox => {
                if draft.name.trim().is_empty() || draft.name == "tobacco plant" {
                    draft.name = "Reference box".to_string();
                }
            }
        }
        self.active_input = Some(InputTarget::NewMethodName);
        window.focus(&self.input_focus);
        cx.notify();
    }

    fn submit_new_method(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(draft) = self.new_method.clone() else {
            return;
        };
        let prompt = draft.prompt.trim().to_string();
        let name = draft.name.trim().to_string();
        if draft.kind == NewMethodKind::Prompt && prompt.is_empty() {
            self.active_input = Some(InputTarget::NewMethodPrompt);
            window.focus(&self.input_focus);
            cx.notify();
            return;
        }

        match draft.kind {
            NewMethodKind::Prompt => {
                self.methods.add_prompt(Some(name), prompt);
                self.new_method = None;
                self.active_input = None;
                self.persist_methods();
                cx.notify();
            }
            NewMethodKind::ReferenceBox => {
                let id = self.methods.add_reference(Some(name));
                self.new_method = None;
                self.persist_methods();
                self.open_reference_editor(&id, window, cx);
            }
        }
    }

    fn open_reference_editor(
        &mut self,
        method_id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(method) = self.methods.method(method_id) else {
            return;
        };
        let samples = method.samples.clone();
        let picker_open = samples.is_empty();
        self.reference_editor = Some(ReferenceEditor {
            method_id: method_id.to_string(),
            samples,
            current: 0,
            picker_open,
            picker_query: String::new(),
            picker_selected: HashSet::new(),
            draw: None,
        });
        self.picker_scroll = UniformListScrollHandle::new();
        self.active_input = picker_open.then_some(InputTarget::PickerSearch);
        if picker_open {
            window.focus(&self.input_focus);
        }
        cx.notify();
    }

    fn close_reference_editor(&mut self, cx: &mut Context<Self>) {
        self.reference_editor = None;
        self.active_input = None;
        cx.notify();
    }

    fn save_reference_samples(&mut self) {
        let Some(editor) = self.reference_editor.as_ref() else {
            return;
        };
        let id = editor.method_id.clone();
        let samples = editor.samples.clone();
        if let Some(method) = self.methods.method_mut(&id) {
            method.samples = samples;
        }
        self.persist_methods();
    }

    fn open_picker(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(editor) = self.reference_editor.as_mut() {
            editor.picker_open = true;
            editor.picker_query.clear();
            editor.picker_selected.clear();
        }
        self.picker_scroll = UniformListScrollHandle::new();
        self.active_input = Some(InputTarget::PickerSearch);
        window.focus(&self.input_focus);
        cx.notify();
    }

    fn close_picker(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        if let Some(editor) = self.reference_editor.as_mut() {
            editor.picker_open = false;
            editor.picker_selected.clear();
        }
        self.active_input = None;
        cx.notify();
    }

    fn toggle_picker_selection(&mut self, image_index: usize, cx: &mut Context<Self>) {
        if let Some(editor) = self.reference_editor.as_mut()
            && !editor.picker_selected.remove(&image_index)
        {
            editor.picker_selected.insert(image_index);
        }
        cx.notify();
    }

    fn add_picker_selection(&mut self, cx: &mut Context<Self>) {
        let Some(editor) = self.reference_editor.as_ref() else {
            return;
        };
        let mut selected: Vec<usize> = editor.picker_selected.iter().copied().collect();
        selected.sort_unstable();
        if selected.is_empty() {
            return;
        }

        let names: Vec<String> = selected
            .iter()
            .filter_map(|index| self.images.get(*index).map(|image| image.name.clone()))
            .collect();
        let Some(editor) = self.reference_editor.as_mut() else {
            return;
        };

        let mut first_new = None;
        for name in names {
            if editor.samples.iter().any(|sample| sample.image == name) {
                continue;
            }
            let path = self.dataset_dir.join(&name);
            let image_size = image::image_dimensions(&path)
                .map(|(width, height)| [width, height])
                .unwrap_or([0, 0]);
            if first_new.is_none() {
                first_new = Some(editor.samples.len());
            }
            editor.samples.push(ReferenceSample {
                image: name,
                image_size,
                box_xywh: None,
            });
        }

        editor.picker_open = false;
        editor.picker_selected.clear();
        if let Some(index) = first_new {
            editor.current = index;
        }
        self.active_input = None;
        self.save_reference_samples();
        cx.notify();
    }

    fn remove_reference_sample(&mut self, index: usize, cx: &mut Context<Self>) {
        let Some(editor) = self.reference_editor.as_mut() else {
            return;
        };
        if index >= editor.samples.len() {
            return;
        }
        editor.samples.remove(index);
        if editor.samples.is_empty() {
            editor.current = 0;
        } else if editor.current >= editor.samples.len() {
            editor.current = editor.samples.len() - 1;
        }
        self.save_reference_samples();
        cx.notify();
    }

    fn select_reference_sample(&mut self, index: usize, cx: &mut Context<Self>) {
        if let Some(editor) = self.reference_editor.as_mut()
            && index < editor.samples.len()
        {
            editor.current = index;
            editor.draw = None;
        }
        cx.notify();
    }

    fn clear_reference_box(&mut self, cx: &mut Context<Self>) {
        let current = self.reference_editor.as_mut().map(|editor| {
            if let Some(sample) = editor.samples.get_mut(editor.current) {
                sample.box_xywh = None;
            }
            editor.current
        });
        let _ = current;
        self.save_reference_samples();
        cx.notify();
    }

    fn preview_norm(&self, position: Point<gpui::Pixels>) -> Option<[f32; 2]> {
        let editor = self.reference_editor.as_ref()?;
        let sample = editor.samples.get(editor.current)?;
        let (left, top, width, height) = fit_rect(PREVIEW_WIDTH, PREVIEW_HEIGHT, sample.image_size);
        let (origin_x, origin_y, _, _) = self.preview_rect.get();
        if width <= 0.0 || height <= 0.0 {
            return None;
        }
        let x = (f32::from(position.x) - origin_x - left) / width;
        let y = (f32::from(position.y) - origin_y - top) / height;
        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
            return None;
        }
        Some([x, y])
    }

    fn preview_down(&mut self, event: &MouseDownEvent, cx: &mut Context<Self>) {
        let Some(point) = self.preview_norm(event.position) else {
            return;
        };
        if let Some(editor) = self.reference_editor.as_mut() {
            editor.draw = Some(DrawBox {
                start: point,
                current: point,
            });
        }
        cx.notify();
    }

    fn preview_move(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        if event.pressed_button != Some(MouseButton::Left) {
            return;
        }
        let Some(point) = self.preview_norm(event.position) else {
            return;
        };
        if let Some(editor) = self.reference_editor.as_mut()
            && let Some(draw) = editor.draw.as_mut()
        {
            draw.current = point;
        }
        cx.notify();
    }

    fn preview_up(&mut self, event: &MouseUpEvent, cx: &mut Context<Self>) {
        let point = self.preview_norm(event.position);
        let Some(editor) = self.reference_editor.as_mut() else {
            return;
        };
        let Some(draw) = editor.draw.take() else {
            return;
        };
        let current = point.unwrap_or(draw.current);
        let left = draw.start[0].min(current[0]);
        let top = draw.start[1].min(current[1]);
        let width = (draw.start[0] - current[0]).abs();
        let height = (draw.start[1] - current[1]).abs();
        if width >= 0.005 && height >= 0.005 {
            if let Some(sample) = editor.samples.get_mut(editor.current) {
                sample.box_xywh = Some([left, top, width, height]);
            }
            self.save_reference_samples();
        }
        cx.notify();
    }

    fn render_header(&self, counts: Counts, cx: &mut Context<Self>) -> gpui::Div {
        let total = self.images.len();
        let fraction = if total == 0 {
            0.0
        } else {
            counts.reviewed as f32 / total as f32
        };
        let dataset_label = dataset_label(&self.dataset_dir);

        div()
            .flex_shrink_0()
            .h(px(72.0))
            .px(px(24.0))
            .flex()
            .items_center()
            .gap(px(18.0))
            .bg(rgb(theme::SURFACE))
            .border_b_1()
            .border_color(rgb(theme::BORDER_SOFT))
            .child(
                div()
                    .size(px(34.0))
                    .flex_shrink_0()
                    .rounded(px(9.0))
                    .bg(rgb(theme::ACCENT))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .text_lg()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(theme::BG_DEEP))
                            .child("T"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(theme::TEXT))
                            .child(t("Разметка табака", "Tobacco annotation")),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(tr!(
                                "{dataset_label} · {total} фото",
                                "{dataset_label} · {total} photos"
                            )),
                    ),
            )
            .child(div().w(px(1.0)).h(px(30.0)).bg(rgb(theme::BORDER_SOFT)))
            .child(self.render_tabs(cx))
            .child(self.render_language_switch(cx))
            .child(div().flex_1())
            .child(
                div()
                    .w(px(178.0))
                    .flex_shrink_0()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(t("Проверено", "Reviewed"))
                            .child(
                                div()
                                    .text_color(rgb(theme::TEXT_SOFT))
                                    .child(format!("{} / {}", counts.reviewed, total)),
                            ),
                    )
                    .child(
                        div()
                            .h(px(4.0))
                            .w_full()
                            .rounded_full()
                            .bg(rgb(theme::BORDER))
                            .overflow_hidden()
                            .child(
                                div()
                                    .h_full()
                                    .rounded_full()
                                    .bg(rgb(theme::ACCENT))
                                    .w(relative(fraction)),
                            ),
                    ),
            )
            .child(div().w(px(1.0)).h(px(24.0)).bg(rgb(theme::BORDER_SOFT)))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .child(count_chip("✓", counts.good, theme::GOOD, theme::GOOD_DARK))
                    .child(count_chip("✕", counts.bad, theme::BAD, theme::BAD_DARK)),
            )
    }

    fn render_tabs(&self, cx: &mut Context<Self>) -> gpui::Div {
        div()
            .flex()
            .flex_shrink_0()
            .gap(px(3.0))
            .p(px(3.0))
            .rounded(px(10.0))
            .bg(rgb(theme::BG_DEEP))
            .border_1()
            .border_color(rgb(theme::BORDER_SOFT))
            .child(self.tab(t("Проверка", "Review"), Page::Review, cx))
            .child(self.tab(t("Условия", "Conditions"), Page::Conditions, cx))
    }

    fn render_language_switch(&self, cx: &mut Context<Self>) -> gpui::Div {
        let current = i18n::lang();
        let mut group = div()
            .flex()
            .flex_shrink_0()
            .items_center()
            .gap(px(2.0))
            .p(px(2.0))
            .rounded(px(8.0))
            .bg(rgb(theme::BG_DEEP))
            .border_1()
            .border_color(rgb(theme::BORDER_SOFT));

        for lang in Lang::ALL {
            let active = lang == current;
            group = group.child(
                div()
                    .id(ElementId::Name(format!("language-{}", lang.id()).into()))
                    .px(px(7.0))
                    .py(px(3.0))
                    .rounded(px(6.0))
                    .cursor_pointer()
                    .when(active, |this| this.bg(rgb(theme::SURFACE_RAISED)))
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                        this.set_language(lang, window, cx)
                    }))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(if active {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(rgb(if active {
                                theme::TEXT
                            } else {
                                theme::MUTED
                            }))
                            .child(lang.label()),
                    ),
            );
        }

        group
    }

    fn tab(&self, label: &'static str, page: Page, cx: &mut Context<Self>) -> gpui::AnyElement {
        let active = self.page == page;

        div()
            .id(ElementId::named_usize("tab", page as usize))
            .px(px(15.0))
            .py(px(6.0))
            .rounded(px(8.0))
            .cursor_pointer()
            .text_sm()
            .text_color(rgb(if active { theme::TEXT } else { theme::MUTED }))
            .when(active, |this| this.bg(rgb(theme::SURFACE_RAISED)))
            .hover(|this| {
                if active {
                    this
                } else {
                    this.bg(rgb(theme::SURFACE_HOVER))
                        .text_color(rgb(theme::TEXT))
                }
            })
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.set_page(page, cx)))
            .child(label)
            .into_any_element()
    }

    fn render_review(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let Some(error) = self.load_error.clone() else {
            let count = self.images.len();
            let processor = cx.processor(move |this, range: Range<usize>, _window, cx| {
                let mut rows = Vec::with_capacity(range.end.saturating_sub(range.start));
                for index in range {
                    let Some(item) = this.images.get(index) else {
                        continue;
                    };
                    let name = item.name.clone();
                    let path = item.path.clone();

                    let variant_id = this.store.variant_for(&name, &this.default_variant);
                    let (title, hint) = this.method_label(&variant_id);
                    let verdict = this.store.verdict_for(&name);
                    let result = this.result_state(&name, &variant_id, cx);
                    let can_edit = this.can_edit(&name, &variant_id, &result);
                    let edited = this.edits.has(&variant_id, &name);

                    rows.push(render_row(
                        index,
                        SharedString::from(name),
                        path,
                        title,
                        hint,
                        verdict,
                        result,
                        can_edit,
                        edited,
                        cx,
                    ));
                }
                rows
            });

            let scrollbar = self.render_scrollbar(cx);
            let toolbar = self.render_global_toolbar(cx);

            return div()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .child(toolbar)
                .child(
                    div()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .w_full()
                                .max_w(px(FEED_WIDTH + SCROLLBAR_WIDTH + SCROLLBAR_GAP))
                                .h_full()
                                .min_h_0()
                                .flex()
                                .justify_center()
                                .child(
                                    div().w(px(FEED_WIDTH)).h_full().min_h_0().child(
                                        image_cache(simple_lru_cache(
                                            "review-image-cache",
                                            IMAGE_CACHE_SIZE,
                                        ))
                                        .size_full()
                                        .child(
                                            uniform_list("review-list", count, processor)
                                                .size_full()
                                                .track_scroll(self.scroll_handle.clone()),
                                        ),
                                    ),
                                )
                                .child(
                                    div()
                                        .w(px(SCROLLBAR_WIDTH))
                                        .flex_shrink_0()
                                        .h_full()
                                        .ml(px(SCROLLBAR_GAP))
                                        .child(scrollbar),
                                ),
                        ),
                );
        };

        div()
            .flex_1()
            .min_h_0()
            .w_full()
            .flex()
            .items_center()
            .justify_center()
            .child(self.render_error(&error))
    }

    /// Toolbar above the feed: one method for every photograph and the button
    /// that applies it. The per-card dropdowns stay independent.
    fn render_global_toolbar(&self, cx: &mut Context<Self>) -> gpui::Div {
        let (title, hint) = self.method_label(&self.global_variant);
        let applied = self.applied_global.as_ref();
        let status = match applied {
            Some((variant_id, count)) => {
                let (label, _) = self.method_label(variant_id);
                tr!(
                    "Применено: {label} · {count} фото",
                    "Applied: {label} · {count} photos"
                )
            }
            None => t(
                "Выберите метод и примените его ко всем фотографиям",
                "Choose a method and apply it to every photo",
            )
            .to_string(),
        };
        let status_color = if applied.is_some() {
            theme::ACCENT
        } else {
            theme::FAINT
        };
        let show_classes = self.global_variant == "original";
        let all_good = self.all_good();
        let bulk_status = self.bulk_status.clone().unwrap_or_default();

        let mut second_row = div()
            .flex_shrink_0()
            .w_full()
            .flex()
            .items_center()
            .gap(px(10.0))
            .mt(px(8.0));

        if show_classes {
            second_row = second_row
                .child(section_label(t("МАСКА", "MASK")))
                .child(class_checkbox(
                    "weed",
                    "weed",
                    self.show_weed,
                    theme::WEED,
                    theme::WEED_DARK,
                    cx,
                    |this, cx| this.set_show_weed(!this.show_weed, cx),
                ))
                .child(class_checkbox(
                    "tabacco",
                    t("tabacco", "tobacco"),
                    self.show_tobacco,
                    theme::HIGHLIGHT,
                    theme::ACCENT_DARK,
                    cx,
                    |this, cx| this.set_show_tobacco(!this.show_tobacco, cx),
                ));
        } else {
            second_row = second_row.child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::FAINT))
                    .child(t(
                        "Классы маски доступны, когда для всех фото выбрана «Исходная маска»",
                        "Mask classes are available when “Original mask” is selected for all photos",
                    )),
            );
        }

        second_row = second_row
            .child(div().flex_1())
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::FAINT))
                    .child(bulk_status),
            )
            .child(
                div()
                    .id("mark-all-good")
                    .flex_shrink_0()
                    .h(px(32.0))
                    .px(px(12.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(px(7.0))
                    .bg(rgb(if all_good {
                        theme::BAD_DARK
                    } else {
                        theme::GOOD_DARK
                    }))
                    .border_1()
                    .border_color(rgb(if all_good {
                        theme::BAD
                    } else {
                        theme::GOOD
                    }))
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.toggle_all_good(cx)
                    }))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(if all_good {
                                theme::BAD
                            } else {
                                theme::GOOD
                            }))
                            .child(if all_good {
                                t("Снять все отметки", "Clear all verdicts")
                            } else {
                                t("Отметить все «пиздато»", "Mark all as “good”")
                            }),
                    ),
            );

        div()
            .flex_shrink_0()
            .w_full()
            .px(px(24.0))
            .py(px(10.0))
            .flex()
            .flex_col()
            .bg(rgb(theme::SURFACE))
            .border_b_1()
            .border_color(rgb(theme::BORDER_SOFT))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(14.0))
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .flex_col()
                            .gap(px(1.0))
                            .child(section_label(t(
                                "СПОСОБ ДЛЯ ВСЕХ ФОТОГРАФИЙ",
                                "METHOD FOR ALL PHOTOS",
                            )))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::FAINT))
                                    .child(t(
                                        "Применяется ко всему фиду сразу",
                                        "Applies to the whole feed at once",
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .id("global-variant-select")
                            .w(px(320.0))
                            .flex_shrink_0()
                            .h(px(38.0))
                            .px(px(12.0))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .rounded(px(8.0))
                            .bg(rgb(theme::SURFACE_RAISED))
                            .border_1()
                            .border_color(rgb(theme::BORDER))
                            .cursor_pointer()
                            .hover(|this| {
                                this.bg(rgb(theme::SURFACE_HOVER))
                                    .border_color(rgb(theme::MUTED))
                            })
                            .on_click(cx.listener(|this, event: &ClickEvent, _, cx| {
                                this.open_variant_menu(SelectTarget::Global, event.position(), cx)
                            }))
                            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                            .child(
                                div()
                                    .min_w_0()
                                    .text_sm()
                                    .text_color(rgb(theme::TEXT))
                                    .truncate()
                                    .child(title),
                            )
                            .child(div().text_sm().text_color(rgb(theme::MUTED)).child("⌄")),
                    )
                    .child(
                        div()
                            .id("global-variant-apply")
                            .flex_shrink_0()
                            .h(px(38.0))
                            .px(px(18.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .rounded(px(8.0))
                            .bg(rgb(theme::ACCENT))
                            .cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::GOOD)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.apply_global_variant(cx)
                            }))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(theme::BG_DEEP))
                                    .child(t("Применить", "Apply")),
                            ),
                    )
                    .child(div().flex_1())
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .flex_col()
                            .items_end()
                            .gap(px(2.0))
                            .child(div().text_xs().text_color(rgb(status_color)).child(status))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::FAINT))
                                    .truncate()
                                    .child(hint),
                            ),
                    ),
            )
            .child(second_row)
            .child(self.render_export_bar(cx))
    }

    /// Third toolbar row: destination, progress, cancel/export and the last
    /// export message.
    fn render_export_bar(&self, cx: &mut Context<Self>) -> gpui::Div {
        let running = self.export.as_ref().is_some_and(|job| !job.finished);
        let job = self.export.as_ref();
        let total = job.map(|job| job.items.len()).unwrap_or(0);
        let done = job.map(|job| job.index.min(total)).unwrap_or(0);
        let fraction = if total == 0 {
            0.0
        } else {
            done as f32 / total as f32
        };
        let status = if let Some(job) = job {
            job.status.clone()
        } else if let Some(error) = self.export_error.as_ref() {
            tr!("Ошибка: {error}", "Error: {error}")
        } else {
            t(
                "Выгружаются только фото с отметкой «пиздато»",
                "Only photos marked “good” are exported",
            )
            .to_string()
        };
        let status_color = if self.export_error.is_some() {
            theme::BAD
        } else if job.is_some_and(|job| job.finished) {
            if job.is_some_and(|job| job.cancelled) {
                theme::HIGHLIGHT
            } else {
                theme::GOOD
            }
        } else {
            theme::FAINT
        };
        let bar_color = if job.is_some_and(|job| job.cancelled) {
            theme::HIGHLIGHT
        } else if running {
            theme::ACCENT
        } else {
            theme::GOOD
        };

        let mut row = div()
            .flex_shrink_0()
            .w_full()
            .flex()
            .items_center()
            .gap(px(10.0))
            .mt(px(8.0))
            .child(section_label(t("ВЫГРУЗКА", "EXPORT")))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_xs()
                    .text_color(rgb(theme::TEXT_SOFT))
                    .child(tr!(
                        "Куда: {}",
                        "Destination: {}",
                        self.export_root.display()
                    )),
            )
            .child(
                div()
                    .id("choose-export-root")
                    .flex_shrink_0()
                    .h(px(30.0))
                    .px(px(10.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(px(7.0))
                    .bg(rgb(theme::SURFACE_RAISED))
                    .border_1()
                    .border_color(rgb(theme::BORDER))
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.choose_export_root(cx)
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_SOFT))
                            .child(t("Выбрать…", "Choose…")),
                    ),
            );

        if job.is_some() {
            row = row
                .child(
                    div()
                        .w(px(150.0))
                        .flex_shrink_0()
                        .h(px(6.0))
                        .rounded_full()
                        .bg(rgb(theme::BORDER))
                        .overflow_hidden()
                        .child(
                            div()
                                .h_full()
                                .rounded_full()
                                .bg(rgb(bar_color))
                                .w(relative(fraction)),
                        ),
                )
                .child(
                    div()
                        .w(px(88.0))
                        .flex_shrink_0()
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .child(format!("{done} / {total}")),
                );
        }

        if running {
            row = row.child(
                div()
                    .id("cancel-export")
                    .flex_shrink_0()
                    .h(px(30.0))
                    .px(px(11.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(px(7.0))
                    .bg(rgb(theme::BAD_DARK))
                    .border_1()
                    .border_color(rgb(theme::BAD))
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.cancel_export(cx)))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(theme::BAD))
                            .child(t("Отмена", "Cancel")),
                    ),
            );
        } else {
            row = row.child(
                div()
                    .id("export-dataset")
                    .flex_shrink_0()
                    .h(px(30.0))
                    .px(px(12.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(px(7.0))
                    .bg(rgb(theme::ACCENT_DARK))
                    .border_1()
                    .border_color(rgb(theme::ACCENT))
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.start_export(cx)))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(theme::ACCENT))
                            .child(t("Выгрузить датасет", "Export dataset")),
                    ),
            );
        }

        row.child(
            div()
                .min_w_0()
                .max_w(px(280.0))
                .truncate()
                .text_xs()
                .text_color(rgb(status_color))
                .child(status),
        )
    }

    fn render_scrollbar(&mut self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let (viewport, real_max, offset) = self.scroll_metrics();
        let estimated_viewport = 700.0;
        let viewport = if viewport > 1.0 {
            viewport
        } else {
            estimated_viewport
        };
        let max_offset = if real_max > 0.0 {
            real_max
        } else {
            (self.images.len() as f32 * ROW_HEIGHT - viewport).max(0.0)
        };
        let thumb_height = self.scrollbar_thumb_height(viewport, max_offset, viewport);
        let travel = (viewport - thumb_height).max(1.0);
        let thumb_top = if max_offset > 0.0 {
            offset / max_offset * travel
        } else {
            0.0
        };
        let dragging = self.scrollbar_drag.is_some();
        let rect = self.scrollbar_rect.clone();
        let thumb_color = if dragging {
            theme::ACCENT
        } else {
            theme::FAINT
        };

        div()
            .id(ElementId::Name("feed-scroll-track".into()))
            .w_full()
            .h_full()
            .rounded_full()
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER_SOFT))
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, _, cx| {
                    this.scrollbar_track_down(event, cx)
                }),
            )
            .child(
                canvas(
                    move |bounds, _, _| {
                        rect.set((
                            f32::from(bounds.origin.x),
                            f32::from(bounds.origin.y),
                            f32::from(bounds.size.width),
                            f32::from(bounds.size.height),
                        ));
                    },
                    |_, _, _, _| {},
                )
                .absolute()
                .top(px(0.0))
                .left(px(0.0))
                .size_full(),
            )
            .child(
                div()
                    .id(ElementId::Name("feed-scroll-thumb".into()))
                    .absolute()
                    .top(px(thumb_top))
                    .left(px(0.0))
                    .w_full()
                    .h(px(thumb_height))
                    .rounded_full()
                    .bg(rgb(thumb_color))
                    .hover(|this| this.bg(rgb(theme::TEXT_SOFT)))
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, event: &MouseDownEvent, _, cx| {
                            this.scrollbar_thumb_down(event, cx);
                            cx.stop_propagation();
                        }),
                    ),
            )
            .into_any_element()
    }

    fn render_error(&self, error: &str) -> gpui::Div {
        div()
            .w(px(560.0))
            .p(px(28.0))
            .rounded(px(14.0))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .flex()
            .flex_col()
            .gap(px(10.0))
            .child(
                div()
                    .text_lg()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(theme::TEXT))
                    .child(t(
                        "Не удалось загрузить фотографии",
                        "Could not load the photographs",
                    )),
            )
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(theme::BAD))
                    .child(error.to_string()),
            )
            .child(
                div()
                    .mt(px(6.0))
                    .text_sm()
                    .text_color(rgb(theme::MUTED))
                    .child(t(
                        "Укажите папку с изображениями одним из способов:",
                        "Point the app at an image folder in one of these ways:",
                    )),
            )
            .child(
                div()
                    .p(px(12.0))
                    .rounded(px(8.0))
                    .bg(rgb(theme::BG_DEEP))
                    .text_xs()
                    .text_color(rgb(theme::TEXT_SOFT))
                    .child("$env:DATASET_REVIEW_IMAGES = \"E:\\path\\to\\images\""),
            )
            .child(
                div()
                    .p(px(12.0))
                    .rounded(px(8.0))
                    .bg(rgb(theme::BG_DEEP))
                    .text_xs()
                    .text_color(rgb(theme::TEXT_SOFT))
                    .child("cargo run -- --images E:\\path\\to\\images"),
            )
    }

    fn render_footer(&self) -> gpui::Div {
        let status = match (
            &self.save_error,
            &self.methods_error,
            &self.edits_error,
            &self.language_error,
        ) {
            (Some(error), _, _, _) => div()
                .text_color(rgb(theme::BAD))
                .child(tr!(
                    "Ошибка проверок: {error}",
                    "Review state error: {error}"
                ))
                .into_any_element(),
            (None, Some(error), _, _) => div()
                .text_color(rgb(theme::BAD))
                .child(tr!("Ошибка способов: {error}", "Methods error: {error}"))
                .into_any_element(),
            (None, None, Some(error), _) => div()
                .text_color(rgb(theme::BAD))
                .child(tr!("Ошибка правок: {error}", "Edits error: {error}"))
                .into_any_element(),
            (None, None, None, Some(error)) => div()
                .text_color(rgb(theme::BAD))
                .child(tr!(
                    "Ошибка языка: {error}",
                    "Language error: {error}"
                ))
                .into_any_element(),
            (None, None, None, None) => div()
                .text_color(rgb(theme::FAINT))
                .child(tr!(
                    "Автосохранение · {} · {} · {}",
                    "Autosave · {} · {} · {}",
                    short_path(&self.state_path),
                    short_path(&self.methods_path),
                    short_path(&self.edits_path)
                ))
                .into_any_element(),
        };
        let (worker_text, worker_color) = if self.worker_error.is_some() {
            (
                t("SAM 3: ошибка запуска", "SAM 3: failed to start").to_string(),
                theme::BAD,
            )
        } else if let Some(worker) = self.worker.as_ref() {
            if worker.is_alive() {
                (
                    t("SAM 3: процесс запущен", "SAM 3: process running").to_string(),
                    theme::GOOD,
                )
            } else {
                (
                    t("SAM 3: процесс остановлен", "SAM 3: process stopped").to_string(),
                    theme::BAD,
                )
            }
        } else {
            (
                t("SAM 3: ожидает метода", "SAM 3: waiting for a method").to_string(),
                theme::FAINT,
            )
        };

        div()
            .flex_shrink_0()
            .h(px(34.0))
            .px(px(24.0))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(16.0))
            .bg(rgb(theme::BG_DEEP))
            .border_t_1()
            .border_color(rgb(theme::BORDER_SOFT))
            .text_xs()
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_color(rgb(theme::FAINT))
                    .child(tr!("Датасет: {}", "Dataset: {}", self.dataset_dir.display())),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .text_color(rgb(worker_color))
                    .child(worker_text),
            )
            .child(status)
    }

    fn render_editor(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let Some(editor) = self.editor.as_ref() else {
            return div();
        };
        let image_name = editor.image_name.clone();
        let method_name = editor.method_name.clone();
        let tool = editor.tool;
        let brush_radius = editor.brush_radius;
        let boxes = editor.boxes.clone();
        let status = editor.status.clone();
        let status_error = editor.status_error;
        let dirty = editor.dirty;
        let started_from_edit = editor.started_from_edit;
        let selected = editor.selected_box;
        // SAM 3 methods only detect tobacco; the weed class exists only in the
        // dataset baseline. Its mask is exported from the original mask anyway.
        let allow_weed = editor.method_id == "original";

        let mut specs = vec![
            (
                EditTool::Tobacco,
                t("Кисть: табак", "Brush: tobacco"),
                theme::HIGHLIGHT,
            ),
            (EditTool::Erase, t("Ластик", "Eraser"), theme::TEXT_SOFT),
            (EditTool::Boxes, t("Боксы", "Boxes"), theme::ACCENT),
        ];
        if allow_weed {
            specs.insert(
                1,
                (
                    EditTool::Weed,
                    t("Кисть: weed", "Brush: weed"),
                    theme::WEED,
                ),
            );
        }

        let mut tools = div().flex().flex_col().gap(px(5.0));
        for (tool_value, label, color) in specs {
            tools = tools.child(editor_tool_button(label, tool == tool_value, color, tool_value, cx));
        }
        let brush_row = div()
            .mt(px(6.0))
            .flex()
            .items_center()
            .gap(px(7.0))
            .child(
                div()
                    .id("brush-minus")
                    .size(px(26.0))
                    .rounded(px(6.0))
                    .bg(rgb(theme::BG_DEEP))
                    .border_1()
                    .border_color(rgb(theme::BORDER))
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.change_brush_radius(-4.0, cx)
                    }))
                    .child(div().text_sm().text_color(rgb(theme::TEXT_SOFT)).child("−")),
            )
            .child(
                div()
                    .flex_1()
                    .text_center()
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(tr!("Кисть: {:.0} px", "Brush: {:.0} px", brush_radius)),
            )
            .child(
                div()
                    .id("brush-plus")
                    .size(px(26.0))
                    .rounded(px(6.0))
                    .bg(rgb(theme::BG_DEEP))
                    .border_1()
                    .border_color(rgb(theme::BORDER))
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.change_brush_radius(4.0, cx)
                    }))
                    .child(div().text_sm().text_color(rgb(theme::TEXT_SOFT)).child("+")),
            );

        let mut box_rows = div().flex().flex_col().gap(px(5.0));
        for (index, instance) in boxes.iter().enumerate() {
            let [x, y, width, height] = instance.box_xywh;
            let is_selected = selected == Some(index);
            box_rows = box_rows.child(
                div()
                    .id(ElementId::Name(format!("editor-box-{index}").into()))
                    .px(px(7.0))
                    .py(px(5.0))
                    .rounded(px(6.0))
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .when(is_selected, |this| {
                        this.bg(rgb(theme::SURFACE_RAISED))
                            .border_1()
                            .border_color(rgb(theme::ACCENT))
                    })
                    .when(!is_selected, |this| {
                        this.border_1().border_color(rgb(theme::BORDER_SOFT))
                    })
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_SOFT))
                            .truncate()
                            .child(format!(
                                "#{} · {:.0}%, {:.0}% · {:.0}×{:.0}%",
                                index + 1,
                                x * 100.0,
                                y * 100.0,
                                width * 100.0,
                                height * 100.0
                            )),
                    )
                    .child(
                        div()
                            .id(ElementId::Name(
                                format!("delete-editor-box-{index}").into(),
                            ))
                            .size(px(20.0))
                            .rounded(px(4.0))
                            .cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::BAD_DARK)))
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.delete_editor_box(index, cx)
                            }))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child("×"),
                    ),
            );
        }

        let status_color = if status_error {
            theme::BAD
        } else {
            theme::GOOD
        };
        let has_status = status.is_some();
        let status_text = status.unwrap_or_else(|| {
            if dirty {
                t("Есть несохранённые изменения", "Unsaved changes").to_string()
            } else if started_from_edit {
                t("Сохранённая правка загружена", "Saved edit loaded").to_string()
            } else {
                t("Метод не изменялся", "Method output unchanged").to_string()
            }
        });
        let status_color = if has_status {
            status_color
        } else if dirty {
            theme::HIGHLIGHT
        } else {
            theme::FAINT
        };

        let left = div()
            .w(px(288.0))
            .flex_shrink_0()
            .h_full()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .child(
                div()
                    .p(px(12.0))
                    .rounded(px(10.0))
                    .bg(rgb(theme::SURFACE))
                    .border_1()
                    .border_color(rgb(theme::BORDER))
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(section_label(t("ИНСТРУМЕНТ", "TOOL")))
                    .child(tools)
                    .child(brush_row)
                    .child(
                        div()
                            .mt(px(4.0))
                            .text_xs()
                            .text_color(rgb(theme::FAINT))
                            .child(t(
                                "В режиме «Боксы» тяните внутри — двигать, за угол — менять размер, по пустому месту — новый бокс.",
                                "In “Boxes” mode drag inside to move, drag a corner to resize, and drag empty space to create a box.",
                            )),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .p(px(12.0))
                    .rounded(px(10.0))
                    .bg(rgb(theme::SURFACE))
                    .border_1()
                    .border_color(rgb(theme::BORDER))
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(section_label(t("БОКСЫ", "BOXES")))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .child(format!("{}", boxes.len())),
                            ),
                    )
                    .child(if boxes.is_empty() {
                        div()
                            .text_xs()
                            .text_color(rgb(theme::FAINT))
                            .child(t("Боксов нет.", "No boxes."))
                            .into_any_element()
                    } else {
                        div()
                            .id("editor-box-scroll")
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scroll()
                            .child(box_rows)
                            .into_any_element()
                    }),
            )
            .child(
                div()
                    .px(px(4.0))
                    .text_xs()
                    .text_color(rgb(status_color))
                    .child(status_text),
            );

        let top_bar = div()
            .flex_shrink_0()
            .px(px(20.0))
            .py(px(10.0))
            .border_b_1()
            .border_color(rgb(theme::BORDER_SOFT))
            .flex()
            .items_center()
            .gap(px(12.0))
            .child(
                div()
                    .id("editor-back")
                    .px(px(10.0))
                    .py(px(6.0))
                    .rounded(px(7.0))
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.close_editor(cx)))
                    .child(
                        div()
                            .text_sm()
                            .text_color(rgb(theme::TEXT_SOFT))
                            .child(t("← К фиду", "← Back to feed")),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(1.0))
                    .child(
                        div()
                            .text_base()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(theme::TEXT))
                            .child(tr!(
                                "Редактирование маски · {image_name}",
                                "Edit mask · {image_name}"
                            )),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(format!(
                                "{}{}{}",
                                tr!(
                                    "Активный способ: {method_name} · ",
                                    "Active method: {method_name} · "
                                ),
                                if allow_weed {
                                    t(
                                        "классы: табак оранжевый, weed синий",
                                        "classes: tobacco orange, weed blue",
                                    )
                                } else {
                                    t("класс: табак оранжевый", "class: tobacco orange")
                                },
                                if dirty {
                                    t(" · есть изменения", " · unsaved changes")
                                } else {
                                    ""
                                }
                            )),
                    ),
            )
            .child(div().flex_1())
            .child(if started_from_edit {
                div()
                    .id("editor-revert")
                    .px(px(11.0))
                    .py(px(7.0))
                    .rounded(px(7.0))
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::BAD_DARK)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.revert_editor(cx)))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::BAD))
                            .child(t("Удалить правку", "Delete edit")),
                    )
                    .into_any_element()
            } else {
                div().into_any_element()
            })
            .child(
                div()
                    .id("editor-save")
                    .px(px(16.0))
                    .py(px(8.0))
                    .rounded(px(8.0))
                    .bg(rgb(theme::ACCENT))
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::GOOD)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.save_editor(cx)))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(theme::BG_DEEP))
                            .child(t("Сохранить", "Save")),
                    ),
            );

        let canvas = self.render_editor_canvas(cx);

        div()
            .flex_1()
            .min_h_0()
            .w_full()
            .child(
                image_cache(simple_lru_cache("editor-image-cache", IMAGE_CACHE_SIZE))
                    .size_full()
                    .flex()
                    .flex_col()
                    .child(top_bar)
                    .child(
                        div()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .flex()
                            .gap(px(16.0))
                            .p(px(16.0))
                            .child(left)
                            .child(canvas),
                    ),
            )
    }

    fn render_editor_canvas(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let Some(editor) = self.editor.as_ref() else {
            return div();
        };
        let preview = editor.preview.clone();
        let image_size = editor.image_size;
        let boxes = editor.boxes.clone();
        let selected = editor.selected_box;
        let draw = editor.draw;
        let tool = editor.tool;
        let rect = editor.canvas_rect.clone();

        let (width, height) = {
            let (_, _, width, height) = rect.get();
            if width > 1.0 && height > 1.0 {
                (width, height)
            } else {
                (820.0, 590.0)
            }
        };
        let (left, top, fitted_width, fitted_height) = fit_rect(width, height, image_size);

        let mut picture = div()
            .relative()
            .flex_1()
            .min_w_0()
            .h_full()
            .rounded(px(12.0))
            .bg(rgb(theme::BG_DEEP))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .overflow_hidden()
            .cursor_crosshair()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, _, cx| this.editor_mouse_down(event, cx)),
            )
            .on_mouse_move(
                cx.listener(|this, event: &MouseMoveEvent, _, cx| this.editor_mouse_move(event, cx)),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| this.editor_mouse_up(event, cx)),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| this.editor_mouse_up(event, cx)),
            )
            .child(
                canvas(
                    move |bounds, _, _| {
                        rect.set((
                            f32::from(bounds.origin.x),
                            f32::from(bounds.origin.y),
                            f32::from(bounds.size.width),
                            f32::from(bounds.size.height),
                        ));
                    },
                    |_, _, _, _| {},
                )
                .absolute()
                .top(px(0.0))
                .left(px(0.0))
                .size_full(),
            );

        if !preview.as_os_str().is_empty() {
            picture = picture.child(
                img(preview)
                    .absolute()
                    .left(px(left))
                    .top(px(top))
                    .w(px(fitted_width))
                    .h(px(fitted_height))
                    .object_fit(ObjectFit::Fill),
            );
        } else {
            picture = picture.child(
                div()
                    .absolute()
                    .left(px(12.0))
                    .top(px(12.0))
                    .text_xs()
                    .text_color(rgb(theme::BAD))
                    .child(t(
                        "Не удалось построить предпросмотр маски",
                        "Could not build the mask preview",
                    )),
            );
        }

        for (index, instance) in boxes.iter().enumerate() {
            let [x, y, box_width, box_height] = instance.box_xywh;
            let box_left = left + x * fitted_width;
            let box_top = top + y * fitted_height;
            let box_pixel_width = box_width * fitted_width;
            let box_pixel_height = box_height * fitted_height;
            let color = if selected == Some(index) {
                theme::ACCENT
            } else {
                theme::HIGHLIGHT
            };
            picture = picture.child(positioned_box(
                box_left,
                box_top,
                box_pixel_width,
                box_pixel_height,
                color,
            ));
            if tool == EditTool::Boxes {
                for (handle_left, handle_top) in [
                    (box_left, box_top),
                    (box_left + box_pixel_width, box_top),
                    (box_left, box_top + box_pixel_height),
                    (box_left + box_pixel_width, box_top + box_pixel_height),
                ] {
                    picture = picture.child(box_handle(handle_left, handle_top, color));
                }
            }
        }

        if let Some(draw) = draw {
            let draw_left = draw.start[0].min(draw.current[0]);
            let draw_top = draw.start[1].min(draw.current[1]);
            let draw_width = (draw.start[0] - draw.current[0]).abs();
            let draw_height = (draw.start[1] - draw.current[1]).abs();
            picture = picture.child(positioned_box(
                left + draw_left * fitted_width,
                top + draw_top * fitted_height,
                draw_width * fitted_width,
                draw_height * fitted_height,
                theme::GOOD,
            ));
        }

        picture = picture.child(
            div()
                .absolute()
                .left(px(10.0))
                .bottom(px(10.0))
                .px(px(9.0))
                .py(px(5.0))
                .rounded(px(6.0))
                .bg(rgba(0x090a0de0))
                .text_xs()
                .text_color(rgb(theme::TEXT_SOFT))
                .child(match tool {
                    EditTool::Boxes => t(
                        "Тяните бокс, угол или пустое место",
                        "Drag a box, a corner or empty space",
                    ),
                    EditTool::Erase => {
                        t("Проведите мышью, чтобы стереть маску", "Drag to erase the mask")
                    }
                    EditTool::Weed => {
                        t("Проведите мышью, чтобы добавить weed", "Drag to paint weed")
                    }
                    EditTool::Tobacco => {
                        t("Проведите мышью, чтобы добавить табак", "Drag to paint tobacco")
                    }
                }),
        );

        picture
    }

    fn render_conditions(&mut self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let body = if self.reference_editor.is_some() {
            self.render_reference_editor(cx).into_any_element()
        } else {
            self.render_methods_page(cx)
        };

        div()
            .flex_1()
            .min_h_0()
            .w_full()
            .child(
                image_cache(simple_lru_cache("methods-image-cache", METHODS_CACHE_SIZE))
                    .size_full()
                    .flex()
                    .flex_col()
                    .child(body),
            )
            .into_any_element()
    }

    fn render_methods_page(&mut self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let methods = self.methods.methods.clone();
        let counts = self.counts();
        let usage = self.variant_usage();
        let conditions = self.conditions.clone();
        let prompt_mode = conditions
            .prompt_mode
            .as_deref()
            .map(|mode| {
                let (name, _) = self.method_label(mode);
                name
            })
            .unwrap_or_else(|| "—".to_string());

        let mut cards = div().flex().flex_col().gap(px(10.0));
        for method in &methods {
            cards = cards.child(self.render_method_card(method, cx));
        }

        div()
            .flex_1()
            .min_h_0()
            .w_full()
            .id("conditions-scroll")
            .overflow_y_scroll()
            .child(
                div().w_full().flex().justify_center().child(
                    div()
                        .w_full()
                        .max_w(px(980.0))
                        .px(px(24.0))
                        .py(px(24.0))
                        .flex()
                        .flex_col()
                        .gap(px(14.0))
                        .child(
                            div()
                                .flex()
                                .items_end()
                                .justify_between()
                                .gap(px(16.0))
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .flex()
                                        .flex_col()
                                        .gap(px(6.0))
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(theme::ACCENT))
                                                .child(t("ВТОРОЙ ЭКРАН", "SECOND SCREEN")),
                                        )
                                        .child(
                                            div()
                                                .text_2xl()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(theme::TEXT))
                                                .child(t(
                                                    "Способы детекции табака",
                                                    "Tobacco detection methods",
                                                )),
                                        )
                                        .child(
                                            div()
                                                .text_sm()
                                                .text_color(rgb(theme::MUTED))
                                                .child(t(
                                                    "Список способов, которыми выделяется табак. \
                                                     Промпт задаёт текст для SAM 3, reference box \
                                                     использует ваши изображения и нарисованные \
                                                     боксы-образцы.",
                                                    "Methods that highlight tobacco. A prompt supplies \
                                                     text for SAM 3, and a reference box uses your images \
                                                     and drawn sample boxes.",
                                                )),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("add-method")
                                        .flex_shrink_0()
                                        .flex()
                                        .items_center()
                                        .gap(px(7.0))
                                        .px(px(14.0))
                                        .py(px(9.0))
                                        .rounded(px(9.0))
                                        .bg(rgb(theme::ACCENT))
                                        .cursor_pointer()
                                        .hover(|this| this.bg(rgb(theme::GOOD)))
                                        .on_click(cx.listener(
                                            |this, _: &ClickEvent, window, cx| {
                                                this.open_new_method(
                                                    NewMethodKind::Prompt,
                                                    window,
                                                    cx,
                                                )
                                            },
                                        ))
                                        .child(
                                            div()
                                                .text_base()
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(rgb(theme::BG_DEEP))
                                                .child("+"),
                                        )
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(theme::BG_DEEP))
                                                .child(t("Добавить способ", "Add method")),
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .p(px(13.0))
                                .rounded(px(11.0))
                                .bg(rgb(theme::SURFACE))
                                .border_1()
                                .border_color(rgb(theme::BORDER))
                                .flex()
                                .items_center()
                                .gap(px(10.0))
                                .child(
                                    div()
                                        .px(px(8.0))
                                        .py(px(3.0))
                                        .rounded_full()
                                        .bg(rgb(if conditions.available {
                                            theme::ACCENT_DARK
                                        } else {
                                            theme::BAD_DARK
                                        }))
                                        .text_xs()
                                        .text_color(rgb(if conditions.available {
                                            theme::ACCENT
                                        } else {
                                            theme::BAD
                                        }))
                                        .child(if conditions.available {
                                            t("config.json найден", "config.json found")
                                        } else {
                                            t("config.json не найден", "config.json not found")
                                        }),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap(px(2.0))
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(theme::TEXT_SOFT))
                                                .child(tr!(
                                                    "Текущий прогон: {prompt_mode} · уверенность {} · {} px",
                                                    "Current run: {prompt_mode} · confidence {} · {} px",
                                                    conditions
                                                        .confidence
                                                        .map(|value| format!("{value:.2}"))
                                                        .unwrap_or_else(|| "—".to_string()),
                                                    conditions
                                                        .resolution
                                                        .map(|value| value.to_string())
                                                        .unwrap_or_else(|| "—".to_string()),
                                                )),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(theme::FAINT))
                                                .child(tr!(
                                                    "Сорняк: {} · чекпоинт: {}",
                                                    "Weed: {} · checkpoint: {}",
                                                    conditions
                                                        .weed_prompt
                                                        .clone()
                                                        .unwrap_or_else(|| "—".to_string()),
                                                    conditions
                                                        .checkpoint
                                                        .clone()
                                                        .unwrap_or_else(|| "—".to_string()),
                                                )),
                                        ),
                                )
                                .child(div().flex_1())
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(theme::FAINT))
                                        .child(tail_path(&conditions.path, 3)),
                                ),
                        )
                        .child(cards)
                        .child(
                            div()
                                .id("add-method-card")
                                .p(px(16.0))
                                .rounded(px(12.0))
                                .border_1()
                                .border_dashed()
                                .border_color(rgb(theme::BORDER))
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .gap(px(12.0))
                                .hover(|this| this.bg(rgb(theme::SURFACE)))
                                .on_click(cx.listener(
                                    |this, _: &ClickEvent, window, cx| {
                                        this.open_new_method(
                                            NewMethodKind::ReferenceBox,
                                            window,
                                            cx,
                                        )
                                    },
                                ))
                                .child(
                                    div()
                                        .size(px(32.0))
                                        .rounded(px(8.0))
                                        .bg(rgb(theme::SURFACE_RAISED))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_lg()
                                        .text_color(rgb(theme::ACCENT))
                                        .child("+"),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap(px(2.0))
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(theme::TEXT))
                                                .child(t(
                                                    "Добавить ещё один способ",
                                                    "Add another method",
                                                )),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(rgb(theme::MUTED))
                                                .child(t(
                                                    "Новый текстовый промпт или reference box \
                                                     с ручной разметкой боксов.",
                                                    "A new text prompt or a reference box with \
                                                     hand-drawn boxes.",
                                                )),
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .p(px(20.0))
                                .rounded(px(14.0))
                                .bg(rgb(theme::SURFACE))
                                .border_1()
                                .border_color(rgb(theme::BORDER))
                                .flex()
                                .flex_col()
                                .gap(px(14.0))
                                .child(
                                    div()
                                        .text_sm()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(theme::TEXT))
                                        .child(t("Сводка проверки", "Review summary")),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .gap(px(12.0))
                                        .child(stat_card(
                                            t("Проверено", "Reviewed"),
                                            counts.reviewed,
                                            theme::TEXT,
                                            t(
                                                "из всех фотографий",
                                                "out of all photographs",
                                            ),
                                        ))
                                        .child(stat_card(
                                            t("Пиздато", "Good"),
                                            counts.good,
                                            theme::GOOD,
                                            t("выделение удачное", "the segmentation is good"),
                                        ))
                                        .child(stat_card(
                                            t("Хуево", "Bad"),
                                            counts.bad,
                                            theme::BAD,
                                            t("выделение неудачное", "the segmentation is bad"),
                                        )),
                                )
                                .child(
                                    div()
                                        .flex().flex_wrap().gap(px(8.0))
                                        .children(usage.into_iter().map(|(name, count)| {
                                            div()
                                                .px(px(9.0))
                                                .py(px(4.0))
                                                .rounded_full()
                                                .bg(rgb(theme::BG_DEEP))
                                                .border_1()
                                                .border_color(rgb(theme::BORDER_SOFT))
                                                .text_xs()
                                                .text_color(rgb(theme::TEXT_SOFT))
                                                .child(format!("{name} · {count}"))
                                        })),
                                ),
                        ),
                ),
            )
            .into_any_element()
    }

    fn render_method_card(&self, method: &DetectionMethod, cx: &mut Context<Self>) -> gpui::Div {
        let (symbol, color, background) = match method.kind {
            MethodKind::Prompt => ("Aa", theme::ACCENT, theme::ACCENT_DARK),
            MethodKind::ReferenceBox => ("▭", theme::GOOD, theme::GOOD_DARK),
        };

        let details = match method.kind {
            MethodKind::Prompt => div()
                .flex()
                .flex_wrap()
                .gap(px(6.0))
                .child(chip("SAM 3"))
                .child(chip(tr!("промпт «{}»", "prompt “{}”", method
                    .prompt
                    .as_deref()
                    .unwrap_or("tobacco plant"))))
                .into_any_element(),
            MethodKind::ReferenceBox => {
                if method.samples.is_empty() {
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .child(chip(t(
                            "Изображения не выбраны",
                            "No images selected",
                        )))
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::MUTED))
                                .child(t(
                                    "Настройте способ, чтобы добавить боксы-образцы.",
                                    "Configure the method to add sample boxes.",
                                )),
                        )
                        .into_any_element()
                } else {
                    let mut thumbs = div().flex().gap(px(8.0));
                    for sample in method.samples.iter().take(4) {
                        thumbs = thumbs.child(sample_thumb(&self.dataset_dir, sample, 84.0, 62.0));
                    }
                    let boxes = method
                        .samples
                        .iter()
                        .filter(|sample| sample.box_xywh.is_some())
                        .count();
                    thumbs
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .justify_center()
                                .gap(px(2.0))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(theme::TEXT_SOFT))
                                        .child(format!(
                                            "{} {}",
                                            method.samples.len(),
                                            i18n::plural(
                                                method.samples.len(),
                                                "изображ.",
                                                "изображ.",
                                                "изображ.",
                                                "image",
                                                "images"
                                            )
                                        )),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(theme::MUTED))
                                        .child(tr!(
                                            "{boxes} с боксом",
                                            "{boxes} with a box"
                                        )),
                                ),
                        )
                        .into_any_element()
                }
            }
        };

        let method_id = method.id.clone();
        let mut actions = div().flex().items_center().gap(px(6.0));
        if method.kind == MethodKind::ReferenceBox {
            let id = method_id.clone();
            actions = actions.child(
                div()
                    .id(ElementId::Name(format!("configure-{id}").into()))
                    .px(px(11.0))
                    .py(px(7.0))
                    .rounded(px(7.0))
                    .bg(rgb(theme::ACCENT_DARK))
                    .border_1()
                    .border_color(rgb(theme::ACCENT))
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                        this.open_reference_editor(&id, window, cx)
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::ACCENT))
                            .child(t("Настроить", "Configure")),
                    ),
            );
        }
        let remove_id = method_id.clone();
        actions = actions.child(
            div()
                .id(ElementId::Name(format!("remove-{remove_id}").into()))
                .px(px(9.0))
                .py(px(7.0))
                .rounded(px(7.0))
                .cursor_pointer()
                .hover(|this| this.bg(rgb(theme::BAD_DARK)))
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.remove_method(&remove_id, cx)
                }))
                .child(div().text_xs().text_color(rgb(theme::BAD)).child(t("Удалить", "Delete"))),
        );

        div()
            .p(px(16.0))
            .rounded(px(12.0))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .flex()
            .items_start()
            .gap(px(14.0))
            .child(
                div()
                    .size(px(42.0))
                    .flex_shrink_0()
                    .rounded(px(10.0))
                    .bg(rgb(background))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_base()
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(rgb(color))
                    .child(symbol),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(theme::TEXT))
                                    .truncate()
                                    .child(method.name.clone()),
                            )
                            .child(
                                div()
                                    .px(px(7.0))
                                    .py(px(2.0))
                                    .rounded_full()
                                    .bg(rgb(theme::BG_DEEP))
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .child(method.kind.id()),
                            ),
                    )
                    .child(details)
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::FAINT))
                            .child(method.hint()),
                    ),
            )
            .child(actions)
    }

    fn remove_method(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.methods.remove(id) {
            if self
                .reference_editor
                .as_ref()
                .is_some_and(|editor| editor.method_id == id)
            {
                self.reference_editor = None;
            }
            self.persist_methods();
        }
        cx.notify();
    }

    fn render_reference_editor(&mut self, cx: &mut Context<Self>) -> gpui::Div {
        let Some(editor) = self.reference_editor.clone() else {
            return div();
        };
        let method_name = self
            .methods
            .method(&editor.method_id)
            .map(|method| method.name.clone())
            .unwrap_or_else(|| "Reference box".to_string());

        let left = if editor.picker_open {
            self.render_picker(&editor, cx)
        } else {
            self.render_sample_list(&editor, cx)
        };

        div()
            .flex_1()
            .min_h_0()
            .w_full()
            .flex()
            .flex_col()
            .child(
                div()
                    .flex_shrink_0()
                    .px(px(20.0))
                    .py(px(12.0))
                    .border_b_1()
                    .border_color(rgb(theme::BORDER_SOFT))
                    .flex()
                    .items_center()
                    .gap(px(12.0))
                    .child(
                        div()
                            .id("reference-back")
                            .px(px(10.0))
                            .py(px(6.0))
                            .rounded(px(7.0))
                            .cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.close_reference_editor(cx)
                            }))
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(rgb(theme::TEXT_SOFT))
                                    .child(t("← К способам", "← Back to methods")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(1.0))
                            .child(
                                div()
                                    .text_base()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(theme::TEXT))
                                    .child(format!("Reference box · {method_name}")),
                            )
                            .child(div().text_xs().text_color(rgb(theme::MUTED)).child(t(
                                "Выберите одну или несколько картинок и нарисуйте \
                                 бокс-образец табака на каждой.",
                                "Select one or more images and draw a tobacco \
                                 sample box on each.",
                            ))),
                    )
                    .child(div().flex_1())
                    .child(
                        div()
                            .id("reference-add-images")
                            .px(px(12.0))
                            .py(px(7.0))
                            .rounded(px(8.0))
                            .bg(rgb(theme::ACCENT_DARK))
                            .border_1()
                            .border_color(rgb(theme::ACCENT))
                            .cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                            .on_click(
                                cx.listener(|this, _, window, cx| this.open_picker(window, cx)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::ACCENT))
                                    .child(t("+ Добавить изображения", "+ Add images")),
                            ),
                    )
                    .child(
                        div()
                            .id("reference-done")
                            .px(px(12.0))
                            .py(px(7.0))
                            .rounded(px(8.0))
                            .bg(rgb(theme::SURFACE_RAISED))
                            .border_1()
                            .border_color(rgb(theme::BORDER))
                            .cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.close_reference_editor(cx)
                            }))
                            .child(div().text_xs().text_color(rgb(theme::TEXT)).child(t("Готово", "Done"))),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .gap(px(16.0))
                    .p(px(18.0))
                    .child(left)
                    .child(self.render_reference_preview(&editor, cx)),
            )
    }

    fn render_sample_list(
        &mut self,
        editor: &ReferenceEditor,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let mut rows = div().flex().flex_col().gap(px(6.0));
        for (index, sample) in editor.samples.iter().enumerate() {
            let selected = index == editor.current;
            let sample_index = index;
            let remove_index = index;
            rows = rows.child(
                div()
                    .id(ElementId::Name(format!("reference-sample-{index}").into()))
                    .p(px(7.0))
                    .rounded(px(8.0))
                    .cursor_pointer()
                    .when(selected, |this| {
                        this.bg(rgb(theme::SURFACE_RAISED))
                            .border_1()
                            .border_color(rgb(theme::ACCENT))
                    })
                    .when(!selected, |this| {
                        this.border_1().border_color(rgb(theme::BORDER_SOFT))
                    })
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.select_reference_sample(sample_index, cx)
                    }))
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .child(sample_thumb(&self.dataset_dir, sample, 64.0, 48.0))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::TEXT))
                                    .truncate()
                                    .child(sample.image.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(if sample.box_xywh.is_some() {
                                        theme::ACCENT
                                    } else {
                                        theme::MUTED
                                    }))
                                    .child(if sample.box_xywh.is_some() {
                                        t("бокс задан", "box set")
                                    } else {
                                        t("бокс не нарисован", "no box drawn")
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .id(ElementId::Name(
                                format!("remove-sample-{remove_index}").into(),
                            ))
                            .size(px(22.0))
                            .rounded(px(5.0))
                            .cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::BAD_DARK)))
                            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.remove_reference_sample(remove_index, cx)
                            }))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child("×"),
                    ),
            );
        }

        div()
            .w(px(300.0))
            .flex_shrink_0()
            .h_full()
            .min_h_0()
            .rounded(px(12.0))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .flex()
            .flex_col()
            .child(
                div()
                    .p(px(10.0))
                    .border_b_1()
                    .border_color(rgb(theme::BORDER_SOFT))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(tr!("Изображения · {}", "Images · {}", editor.samples.len())),
                    )
                    .child(div().text_xs().text_color(rgb(theme::FAINT)).child(tr!(
                        "{} с боксом",
                        "{} with a box",
                        editor
                            .samples
                            .iter()
                            .filter(|sample| sample.box_xywh.is_some())
                            .count()
                    ))),
            )
            .child(if editor.samples.is_empty() {
                div()
                    .flex_1()
                    .p(px(16.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_sm()
                    .text_color(rgb(theme::MUTED))
                    .child(t(
                        "Добавьте изображения, чтобы нарисовать бокс.",
                        "Add images to draw a box.",
                    ))
                    .into_any_element()
            } else {
                div()
                    .id("sample-list-scroll")
                    .flex_1()
                    .min_h_0()
                    .p(px(8.0))
                    .overflow_y_scroll()
                    .child(rows)
                    .into_any_element()
            })
            .child(
                div()
                    .p(px(10.0))
                    .border_t_1()
                    .border_color(rgb(theme::BORDER_SOFT))
                    .child(
                        div()
                            .id("sample-add-images")
                            .w_full()
                            .py(px(8.0))
                            .rounded(px(7.0))
                            .bg(rgb(theme::SURFACE_RAISED))
                            .border_1()
                            .border_color(rgb(theme::BORDER))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                            .on_click(
                                cx.listener(|this, _, window, cx| this.open_picker(window, cx)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::TEXT))
                                    .child(t("Выбрать изображения", "Select images")),
                            ),
                    ),
            )
    }

    fn render_picker(&mut self, editor: &ReferenceEditor, cx: &mut Context<Self>) -> gpui::Div {
        let filtered = Arc::new(self.filtered_image_indices(&editor.picker_query));
        let count = filtered.len();
        let selected_count = editor.picker_selected.len();
        let processor = cx.processor(move |this, range: Range<usize>, _window, cx| {
            let mut rows = Vec::with_capacity(range.end.saturating_sub(range.start));
            for row_index in range {
                let Some(image_index) = filtered.get(row_index).copied() else {
                    continue;
                };
                let Some(image) = this.images.get(image_index) else {
                    continue;
                };
                let selected = this
                    .reference_editor
                    .as_ref()
                    .is_some_and(|editor| editor.picker_selected.contains(&image_index));
                rows.push(render_picker_row(
                    image_index,
                    image.name.clone(),
                    image.path.clone(),
                    selected,
                    cx,
                ));
            }
            rows
        });

        div()
            .w(px(300.0))
            .flex_shrink_0()
            .h_full()
            .min_h_0()
            .rounded(px(12.0))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .flex()
            .flex_col()
            .child(
                div()
                    .p(px(10.0))
                    .border_b_1()
                    .border_color(rgb(theme::BORDER_SOFT))
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::TEXT_SOFT))
                                    .child(t("Выбор изображений", "Select images")),
                            )
                            .child(
                                div()
                                    .id("picker-cancel")
                                    .px(px(6.0))
                                    .cursor_pointer()
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .hover(|this| this.text_color(rgb(theme::TEXT)))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.close_picker(window, cx)
                                    }))
                                    .child(t("Отмена", "Cancel")),
                            ),
                    )
                    .child(self.text_field(
                        InputTarget::PickerSearch,
                        t("Поиск", "Search"),
                        &editor.picker_query,
                        t("часть имени файла", "part of the file name"),
                        cx,
                    )),
            )
            .child(
                div().flex_1().min_h_0().child(
                    uniform_list("reference-picker", count, processor)
                        .size_full()
                        .track_scroll(self.picker_scroll.clone()),
                ),
            )
            .child(
                div()
                    .p(px(10.0))
                    .border_t_1()
                    .border_color(rgb(theme::BORDER_SOFT))
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(tr!(
                                "Найдено {count} · выбрано {selected_count}",
                                "Found {count} · selected {selected_count}"
                            )),
                    )
                    .child(
                        div()
                            .id("picker-add")
                            .w_full()
                            .py(px(8.0))
                            .rounded(px(7.0))
                            .bg(rgb(if selected_count > 0 {
                                theme::ACCENT
                            } else {
                                theme::SURFACE_RAISED
                            }))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .on_click(cx.listener(|this, _, _, cx| this.add_picker_selection(cx)))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(if selected_count > 0 {
                                        theme::BG_DEEP
                                    } else {
                                        theme::MUTED
                                    }))
                                    .child(tr!(
                                        "Добавить ({selected_count})",
                                        "Add ({selected_count})"
                                    )),
                            ),
                    ),
            )
    }

    fn filtered_image_indices(&self, query: &str) -> Vec<usize> {
        let query = query.trim().to_lowercase();
        self.images
            .iter()
            .enumerate()
            .filter(|(_, image)| query.is_empty() || image.name.to_lowercase().contains(&query))
            .map(|(index, _)| index)
            .collect()
    }

    fn render_reference_preview(
        &mut self,
        editor: &ReferenceEditor,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let Some(sample) = editor.samples.get(editor.current) else {
            return div()
                .flex_1()
                .min_w_0()
                .h_full()
                .rounded(px(12.0))
                .border_1()
                .border_dashed()
                .border_color(rgb(theme::BORDER))
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .text_sm()
                        .text_color(rgb(theme::MUTED))
                        .child(t(
                            "Выберите изображения слева, затем нарисуйте бокс.",
                            "Select images on the left, then draw a box.",
                        )),
                );
        };

        let path = sample.path(&self.dataset_dir);
        let (left, top, width, height) = fit_rect(PREVIEW_WIDTH, PREVIEW_HEIGHT, sample.image_size);
        let rect = self.preview_rect.clone();

        let mut picture = div()
            .relative()
            .w(px(PREVIEW_WIDTH))
            .h(px(PREVIEW_HEIGHT))
            .flex_shrink_0()
            .rounded(px(12.0))
            .bg(rgb(theme::BG_DEEP))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .overflow_hidden()
            .cursor_crosshair()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, _, cx| this.preview_down(event, cx)),
            )
            .on_mouse_move(
                cx.listener(|this, event: &MouseMoveEvent, _, cx| this.preview_move(event, cx)),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| this.preview_up(event, cx)),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| this.preview_up(event, cx)),
            )
            .child(
                canvas(
                    move |bounds, _, _| {
                        rect.set((
                            f32::from(bounds.origin.x),
                            f32::from(bounds.origin.y),
                            f32::from(bounds.size.width),
                            f32::from(bounds.size.height),
                        ));
                    },
                    |_, _, _, _| {},
                )
                .absolute()
                .top(px(0.0))
                .left(px(0.0))
                .size_full(),
            )
            .child(
                img(path)
                    .absolute()
                    .left(px(left))
                    .top(px(top))
                    .w(px(width))
                    .h(px(height))
                    .object_fit(ObjectFit::Fill),
            );

        if let Some(box_xywh) = sample.box_xywh {
            picture = picture.child(positioned_box(
                left + box_xywh[0] * width,
                top + box_xywh[1] * height,
                box_xywh[2] * width,
                box_xywh[3] * height,
                theme::ACCENT,
            ));
        }

        if let Some(draw) = editor.draw {
            let box_left = draw.start[0].min(draw.current[0]);
            let box_top = draw.start[1].min(draw.current[1]);
            let box_width = (draw.start[0] - draw.current[0]).abs();
            let box_height = (draw.start[1] - draw.current[1]).abs();
            picture = picture.child(positioned_box(
                left + box_left * width,
                top + box_top * height,
                box_width * width,
                box_height * height,
                theme::GOOD,
            ));
        }

        picture = picture.child(
            div()
                .absolute()
                .left(px(10.0))
                .bottom(px(10.0))
                .px(px(9.0))
                .py(px(5.0))
                .rounded(px(6.0))
                .bg(rgba(0x090a0de0))
                .text_xs()
                .text_color(rgb(theme::TEXT_SOFT))
                .child(if sample.box_xywh.is_some() {
                    t(
                        "Проведите мышью, чтобы заменить бокс",
                        "Drag to replace the box",
                    )
                } else {
                    t(
                        "Проведите мышью по табаку, чтобы нарисовать бокс",
                        "Drag over the tobacco to draw a box",
                    )
                }),
        );

        div()
            .flex_1()
            .min_w_0()
            .h_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(10.0))
            .child(picture)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .child(
                        div()
                            .id("clear-box")
                            .px(px(10.0))
                            .py(px(6.0))
                            .rounded(px(7.0))
                            .bg(rgb(theme::SURFACE))
                            .border_1()
                            .border_color(rgb(theme::BORDER))
                            .cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.clear_reference_box(cx)
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .child(t("Очистить бокс", "Clear box")),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::FAINT))
                            .child(t(
                                "Изменения сохраняются сразу",
                                "Changes are saved immediately",
                            )),
                    ),
            )
    }

    fn render_new_method_modal(&self, cx: &mut Context<Self>) -> gpui::AnyElement {
        let Some(draft) = self.new_method.clone() else {
            return div().into_any_element();
        };

        let prompt_selected = draft.kind == NewMethodKind::Prompt;
        let reference_selected = draft.kind == NewMethodKind::ReferenceBox;

        let mut presets = div().flex().flex_wrap().gap(px(6.0));
        for preset in ["tobacco", "leaf", "plant", "tobacco plant"] {
            presets = presets.child(
                div()
                    .id(ElementId::Name(format!("prompt-preset-{preset}").into()))
                    .px(px(8.0))
                    .py(px(4.0))
                    .rounded_full()
                    .bg(rgb(theme::BG_DEEP))
                    .border_1()
                    .border_color(rgb(theme::BORDER_SOFT))
                    .cursor_pointer()
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                        this.set_prompt_preset(preset, window, cx)
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::TEXT_SOFT))
                            .child(preset),
                    ),
            );
        }

        let fields = if prompt_selected {
            div()
                .flex()
                .flex_col()
                .gap(px(9.0))
                .child(self.text_field(
                    InputTarget::NewMethodName,
                    t("Название", "Name"),
                    &draft.name,
                    t("например, tobacco", "e.g. tobacco"),
                    cx,
                ))
                .child(self.text_field(
                    InputTarget::NewMethodPrompt,
                    t("Промпт для SAM 3", "Prompt for SAM 3"),
                    &draft.prompt,
                    "tobacco / leaf / plant",
                    cx,
                ))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(5.0))
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::FAINT))
                                .child(t("Быстрый выбор", "Quick pick")),
                        )
                        .child(presets),
                )
                .into_any_element()
        } else {
            div()
                .flex()
                .flex_col()
                .gap(px(9.0))
                .child(self.text_field(
                    InputTarget::NewMethodName,
                    t("Название", "Name"),
                    &draft.name,
                    t("например, Reference box", "e.g. Reference box"),
                    cx,
                ))
                .child(
                    div()
                        .p(px(12.0))
                        .rounded(px(8.0))
                        .bg(rgb(theme::BG_DEEP))
                        .border_1()
                        .border_color(rgb(theme::BORDER_SOFT))
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .child(t(
                            "После создания откроется выбор изображений: отметьте одну или \
                             несколько картинок и проведите мышью бокс-образец на каждой.",
                            "After creation the image picker opens: select one or more \
                             images and drag a sample box on each.",
                        )),
                )
                .into_any_element()
        };

        let panel = div()
            .w(px(520.0))
            .p(px(22.0))
            .rounded(px(16.0))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .flex()
            .flex_col()
            .gap(px(12.0))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .child(
                        div()
                            .text_lg()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(theme::TEXT))
                            .child(t("Новый способ детекции", "New detection method")),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(t(
                                "Выберите тип и задайте название.",
                                "Choose a type and give it a name.",
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .child(
                        div()
                            .id("new-method-prompt")
                            .flex_1()
                            .p(px(12.0))
                            .rounded(px(9.0))
                            .bg(rgb(if prompt_selected {
                                theme::ACCENT_DARK
                            } else {
                                theme::BG_DEEP
                            }))
                            .border_1()
                            .border_color(rgb(if prompt_selected {
                                theme::ACCENT
                            } else {
                                theme::BORDER_SOFT
                            }))
                            .cursor_pointer()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.set_new_method_kind(NewMethodKind::Prompt, window, cx)
                            }))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(theme::TEXT))
                                    .child(t("Текстовый промпт", "Text prompt")),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .child("tobacco, leaf, plant, …"),
                            ),
                    )
                    .child(
                        div()
                            .id("new-method-reference")
                            .flex_1()
                            .p(px(12.0))
                            .rounded(px(9.0))
                            .bg(rgb(if reference_selected {
                                theme::ACCENT_DARK
                            } else {
                                theme::BG_DEEP
                            }))
                            .border_1()
                            .border_color(rgb(if reference_selected {
                                theme::ACCENT
                            } else {
                                theme::BORDER_SOFT
                            }))
                            .cursor_pointer()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.set_new_method_kind(NewMethodKind::ReferenceBox, window, cx)
                            }))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(theme::TEXT))
                                    .child("Reference box"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .child(t("свои изображения и боксы", "your own images and boxes")),
                            ),
                    ),
            )
            .child(fields)
            .child(
                div()
                    .mt(px(4.0))
                    .flex()
                    .justify_end()
                    .gap(px(8.0))
                    .child(
                        div()
                            .id("new-method-cancel")
                            .px(px(12.0))
                            .py(px(7.0))
                            .rounded(px(8.0))
                            .cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                            .on_click(
                                cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.close_new_method(cx)
                                }),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(rgb(theme::MUTED))
                                    .child(t("Отмена", "Cancel")),
                            ),
                    )
                    .child(
                        div()
                            .id("new-method-add")
                            .px(px(14.0))
                            .py(px(7.0))
                            .rounded(px(8.0))
                            .bg(rgb(theme::ACCENT))
                            .cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::GOOD)))
                            .on_click(
                                cx.listener(|this, _, window, cx| {
                                    this.submit_new_method(window, cx)
                                }),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(theme::BG_DEEP))
                                    .child(t("Добавить", "Add")),
                            ),
                    ),
            );

        deferred(
            div()
                .absolute()
                .top(px(0.0))
                .left(px(0.0))
                .size_full()
                .bg(rgba(0x090a0de6))
                .flex()
                .items_center()
                .justify_center()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| this.close_new_method(cx)),
                )
                .child(panel),
        )
        .with_priority(20)
        .into_any_element()
    }

    fn text_field(
        &self,
        target: InputTarget,
        label: &'static str,
        value: &str,
        placeholder: &'static str,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let focused = self.active_input == Some(target);
        let display = if value.is_empty() {
            placeholder.to_string()
        } else {
            format!("{value}{}", if focused { "▏" } else { "" })
        };
        let display_color = if value.is_empty() {
            theme::FAINT
        } else {
            theme::TEXT
        };

        let mut field = div()
            .id(ElementId::Name(format!("input-{}", target as usize).into()))
            .p(px(8.0))
            .rounded(px(7.0))
            .bg(rgb(theme::BG_DEEP))
            .border_1()
            .border_color(rgb(if focused {
                theme::ACCENT
            } else {
                theme::BORDER_SOFT
            }))
            .cursor_text()
            .flex()
            .flex_col()
            .gap(px(2.0))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, window, cx| {
                    this.active_input = Some(target);
                    window.focus(&this.input_focus);
                    cx.notify();
                }),
            )
            .child(div().text_xs().text_color(rgb(theme::FAINT)).child(label))
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(display_color))
                    .truncate()
                    .child(display),
            );

        if focused {
            field = field
                .track_focus(&self.input_focus)
                .on_key_down(cx.listener(move |this, event: &KeyDownEvent, window, cx| {
                    this.on_input_key(target, event, window, cx)
                }));
        }

        field.into_any_element()
    }

    fn set_prompt_preset(&mut self, preset: &str, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(draft) = self.new_method.as_mut() {
            draft.prompt = preset.to_string();
            if draft.name.trim().is_empty() || draft.name == "tobacco plant" {
                draft.name = preset.to_string();
            }
        }
        self.active_input = Some(InputTarget::NewMethodPrompt);
        window.focus(&self.input_focus);
        cx.notify();
    }
}

impl Render for ReviewApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let counts = self.counts();

        let mut root = div()
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(theme::BG))
            .text_color(rgb(theme::TEXT))
            .font_family("Segoe UI")
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                    if this.open_select.is_some() {
                        this.open_select = None;
                        cx.notify();
                    }
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                if event.pressed_button == Some(MouseButton::Left) {
                    this.update_scrollbar_drag(event, cx);
                } else if this.scrollbar_drag.take().is_some() {
                    cx.notify();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    if this.scrollbar_drag.take().is_some() {
                        cx.notify();
                    }
                }),
            );

        let header = self.render_header(counts, cx);
        root = root.child(header);

        match self.page {
            Page::Review => {
                let page = self.render_review(cx);
                root = root.child(page);
            }
            Page::Conditions => {
                let page = self.render_conditions(cx);
                root = root.child(page);
            }
            Page::Editor => {
                let page = self.render_editor(cx);
                root = root.child(page);
            }
        }

        let footer = self.render_footer();
        root = root.child(footer);

        if let Some(open) = self.open_select {
            let menu = self.render_menu(open, cx);
            root = root.child(menu);
        }

        if self.new_method.is_some() {
            let modal = self.render_new_method_modal(cx);
            root = root.child(modal);
        }

        root
    }
}

impl ReviewApp {
    fn render_menu(&self, open: OpenSelect, cx: &mut Context<Self>) -> Deferred {
        let (name, selected) = match open.target {
            SelectTarget::Row(image_index) => {
                let Some(item) = self.images.get(image_index) else {
                    return deferred(div());
                };
                (
                    item.name.clone(),
                    self.store.variant_for(&item.name, &self.default_variant),
                )
            }
            SelectTarget::Global => (
                t("Все фотографии", "All photographs").to_string(),
                self.global_variant.clone(),
            ),
        };
        let target = open.target;

        let mut options = div().flex().flex_col().gap(px(1.0));
        let mut choices: Vec<(String, String, String)> = self
            .methods
            .methods
            .iter()
            .map(|method| (method.id.clone(), method.name.clone(), method.hint()))
            .collect();
        choices.push((
            "original".to_string(),
            t("Исходная маска", "Original mask").to_string(),
            t(
                "Разметка исходного датасета без SAM 3",
                "Original dataset annotation without SAM 3",
            )
            .to_string(),
        ));

        for (id, title, hint) in choices {
            let is_selected = id == selected;
            let option_id = match target {
                SelectTarget::Row(image_index) => {
                    format!("variant-option-{image_index}-{id}")
                }
                SelectTarget::Global => format!("global-variant-option-{id}"),
            };
            options = options.child(
                div()
                    .id(ElementId::Name(option_id.into()))
                    .flex()
                    .items_start()
                    .gap(px(10.0))
                    .px(px(10.0))
                    .py(px(8.0))
                    .rounded(px(8.0))
                    .cursor_pointer()
                    .when(is_selected, |this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| match target {
                        SelectTarget::Row(image_index) => {
                            this.choose_variant(image_index, id.clone(), cx)
                        }
                        SelectTarget::Global => this.choose_global_variant(id.clone(), cx),
                    }))
                    .child(
                        div()
                            .mt(px(2.0))
                            .size(px(14.0))
                            .flex_shrink_0()
                            .rounded_full()
                            .border_1()
                            .border_color(rgb(if is_selected {
                                theme::ACCENT
                            } else {
                                theme::BORDER
                            }))
                            .flex()
                            .items_center()
                            .justify_center()
                            .when(is_selected, |this| {
                                this.child(
                                    div().size(px(6.0)).rounded_full().bg(rgb(theme::ACCENT)),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(1.0))
                            .child(div().text_sm().text_color(rgb(theme::TEXT)).child(title))
                            .child(div().text_xs().text_color(rgb(theme::MUTED)).child(hint)),
                    )
                    .when(is_selected, |this| {
                        this.child(div().flex_1()).child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::ACCENT))
                                .child(t("выбрано", "selected")),
                        )
                    }),
            );
        }

        let caption = match target {
            SelectTarget::Row(_) => t("СПОСОБ ДЕТЕКЦИИ", "DETECTION METHOD"),
            SelectTarget::Global => t("СПОСОБ ДЛЯ ВСЕХ ФОТОГРАФИЙ", "METHOD FOR ALL PHOTOS"),
        };
        let mut panel = div()
            .w(px(390.0))
            .p(px(6.0))
            .rounded(px(12.0))
            .bg(rgb(theme::SURFACE_RAISED))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .px(px(10.0))
                    .pt(px(8.0))
                    .pb(px(6.0))
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(div().text_xs().text_color(rgb(theme::FAINT)).child(caption))
                    .child(
                        div()
                            .text_sm()
                            .text_color(rgb(theme::TEXT_SOFT))
                            .truncate()
                            .child(name),
                    ),
            )
            .child(options);

        if matches!(target, SelectTarget::Global) {
            let apply_panel = div()
                .px(px(10.0))
                .py(px(8.0))
                .mt(px(4.0))
                .border_t_1()
                .border_color(rgb(theme::BORDER_SOFT))
                .flex()
                .items_center()
                .gap(px(10.0))
                .child(
                    div()
                        .id("global-menu-apply")
                        .px(px(14.0))
                        .py(px(6.0))
                        .rounded(px(7.0))
                        .bg(rgb(theme::ACCENT))
                        .cursor_pointer()
                        .hover(|this| this.bg(rgb(theme::GOOD)))
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                            this.apply_global_variant(cx)
                        }))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(theme::BG_DEEP))
                                .child(t("Применить ко всем", "Apply to all")),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(theme::FAINT))
                        .child(t("обновит все карточки", "updates every card")),
                );
            panel = panel.child(apply_panel);
        }

        deferred(
            anchored()
                .position(open.position + point(px(4.0), px(32.0)))
                .snap_to_window()
                .child(panel),
        )
        .with_priority(11)
    }
}

/// Paint one brush stroke between two normalized points. Interpolating in image
/// pixels keeps fast mouse moves from leaving gaps in the mask.
fn paint_editor_stroke(editor: &mut MaskEditor, from: [f32; 2], to: [f32; 2]) {
    let class = match editor.tool {
        EditTool::Tobacco => 1,
        EditTool::Weed => 2,
        EditTool::Erase => 0,
        EditTool::Boxes => return,
    };
    let width = editor.mask.width() as f32;
    let height = editor.mask.height() as f32;
    if width <= 0.0 || height <= 0.0 {
        return;
    }
    let radius = editor.brush_radius;
    let distance = (((to[0] - from[0]) * width).powi(2)
        + ((to[1] - from[1]) * height).powi(2))
    .sqrt();
    let steps = ((distance / (radius * 0.35)).ceil() as usize).max(1);
    for step in 0..=steps {
        let t = step as f32 / steps as f32;
        let x = (from[0] + (to[0] - from[0]) * t) * width;
        let y = (from[1] + (to[1] - from[1]) * t) * height;
        stamp_brush(&mut editor.mask, x, y, radius, class);
    }
    editor.dirty = true;
    editor.status = None;
    editor.status_error = false;
}

fn stamp_brush(mask: &mut image::GrayImage, center_x: f32, center_y: f32, radius: f32, class: u8) {
    let (width, height) = mask.dimensions();
    if width == 0 || height == 0 {
        return;
    }
    let radius = radius.max(1.0);
    let min_x = (center_x - radius).floor().max(0.0) as u32;
    let max_x = (center_x + radius).ceil().min(width as f32 - 1.0) as u32;
    let min_y = (center_y - radius).floor().max(0.0) as u32;
    let max_y = (center_y + radius).ceil().min(height as f32 - 1.0) as u32;
    let radius_squared = radius * radius;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let dx = x as f32 + 0.5 - center_x;
            let dy = y as f32 + 0.5 - center_y;
            if dx * dx + dy * dy <= radius_squared {
                mask.put_pixel(x, y, image::Luma([class]));
            }
        }
    }
}

/// Topmost box under a normalized point, and which handle was grabbed.
fn hit_box(
    boxes: &[InstanceBox],
    point: [f32; 2],
    tolerance_x: f32,
    tolerance_y: f32,
) -> Option<(usize, BoxDragKind)> {
    for (index, instance) in boxes.iter().enumerate().rev() {
        let [x, y, width, height] = instance.box_xywh;
        let left = (point[0] - x).abs() <= tolerance_x;
        let right = (point[0] - (x + width)).abs() <= tolerance_x;
        let top = (point[1] - y).abs() <= tolerance_y;
        let bottom = (point[1] - (y + height)).abs() <= tolerance_y;
        let inside = point[0] >= x && point[0] <= x + width
            && point[1] >= y && point[1] <= y + height;

        let kind = match (left, right, top, bottom) {
            (true, _, true, _) => Some(BoxDragKind::ResizeTopLeft),
            (_, true, true, _) => Some(BoxDragKind::ResizeTopRight),
            (true, _, _, true) => Some(BoxDragKind::ResizeBottomLeft),
            (_, true, _, true) => Some(BoxDragKind::ResizeBottomRight),
            _ if inside => Some(BoxDragKind::Move),
            _ => None,
        };
        if let Some(kind) = kind {
            return Some((index, kind));
        }
    }
    None
}

fn clamp01(value: f32) -> f32 {
    value.clamp(0.0, 1.0)
}

/// Apply a drag to a box, keeping it inside the image and above the minimum size.
fn drag_box(drag: BoxDrag, dx: f32, dy: f32, minimum: (f32, f32)) -> [f32; 4] {
    let [x, y, width, height] = drag.original;
    let min_width = minimum.0.max(0.005);
    let min_height = minimum.1.max(0.005);
    match drag.kind {
        BoxDragKind::Move => [
            clamp01(x + dx).min(1.0 - width),
            clamp01(y + dy).min(1.0 - height),
            width,
            height,
        ],
        BoxDragKind::ResizeTopLeft => {
            let left = clamp01(x + dx).min(x + width - min_width);
            let top = clamp01(y + dy).min(y + height - min_height);
            [left, top, x + width - left, y + height - top]
        }
        BoxDragKind::ResizeTopRight => {
            let new_width = clamp01(width + dx).max(min_width).min(1.0 - x);
            let top = clamp01(y + dy).min(y + height - min_height);
            [x, top, new_width, y + height - top]
        }
        BoxDragKind::ResizeBottomLeft => {
            let left = clamp01(x + dx).min(x + width - min_width);
            let new_height = clamp01(height + dy).max(min_height).min(1.0 - y);
            [left, y, x + width - left, new_height]
        }
        BoxDragKind::ResizeBottomRight => [
            x,
            y,
            clamp01(width + dx).max(min_width).min(1.0 - x),
            clamp01(height + dy).max(min_height).min(1.0 - y),
        ],
    }
}

fn method_problem(method: &DetectionMethod) -> Option<String> {
    match method.kind {
        MethodKind::Prompt => {
            let prompt = method.prompt.as_deref().unwrap_or("").trim();
            if prompt.is_empty() {
                Some(
                    t(
                        "У способа не задан текстовый промпт",
                        "The method has no text prompt",
                    )
                    .to_string(),
                )
            } else {
                None
            }
        }
        MethodKind::ReferenceBox => {
            let boxes = method
                .samples
                .iter()
                .filter(|sample| sample.box_xywh.is_some())
                .count();
            if boxes == 0 {
                Some(
                    t(
                        "В способе нет боксов-образцов — настройте его на второй странице",
                        "The method has no sample boxes — configure it on the second page",
                    )
                    .to_string(),
                )
            } else {
                None
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_row(
    index: usize,
    name: SharedString,
    path: PathBuf,
    title: String,
    hint: String,
    verdict: Verdict,
    result: ResultState,
    can_edit: bool,
    edited: bool,
    cx: &mut Context<ReviewApp>,
) -> gpui::Div {
    let photo_title = title.clone();
    div()
        .h(px(ROW_HEIGHT))
        .w_full()
        .py(px(8.0))
        .flex()
        .justify_center()
        .child(
            div()
                .w_full()
                .h(px(CARD_HEIGHT))
                .flex()
                .rounded(px(12.0))
                .bg(rgb(theme::SURFACE))
                .border_1()
                .border_color(rgb(theme::BORDER))
                .overflow_hidden()
                .child(render_meta_panel(
                    index, &name, title, hint, verdict, can_edit, edited, cx,
                ))
                .child(render_photo(path, name, photo_title, result)),
        )
}

#[allow(clippy::too_many_arguments)]
fn render_meta_panel(
    index: usize,
    name: &SharedString,
    title: String,
    hint: String,
    verdict: Verdict,
    can_edit: bool,
    edited: bool,
    cx: &mut Context<ReviewApp>,
) -> gpui::Div {
    div()
        .w(px(META_PANEL_WIDTH))
        .flex_shrink_0()
        .h_full()
        .border_r_1()
        .border_color(rgb(theme::BORDER_SOFT))
        .p(px(20.0))
        .flex()
        .flex_col()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .child(
                    div()
                        .px(px(7.0))
                        .py(px(2.0))
                        .rounded(px(5.0))
                        .bg(rgb(theme::BG_DEEP))
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .child(format!("#{:04}", index + 1)),
                )
                .child(div().text_xs().text_color(rgb(theme::FAINT)).child(t("фото", "photo"))),
        )
        .child(
            div()
                .mt(px(8.0))
                .text_base()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(theme::TEXT))
                .truncate()
                .child(name.clone()),
        )
        .child(div().flex_1())
        .child(
            div()
                .h(px(1.0))
                .w_full()
                .bg(rgb(theme::BORDER_SOFT))
                .mb(px(12.0)),
        )
        .child(section_label(t("СПОСОБ ДЕТЕКЦИИ", "DETECTION METHOD")))
        .child(
            div()
                .mt(px(7.0))
                .id(ElementId::named_usize("variant-select", index))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .h(px(42.0))
                .px(px(12.0))
                .rounded(px(8.0))
                .bg(rgb(theme::SURFACE_RAISED))
                .border_1()
                .border_color(rgb(theme::BORDER))
                .cursor_pointer()
                .hover(|this| {
                    this.bg(rgb(theme::SURFACE_HOVER))
                        .border_color(rgb(theme::MUTED))
                })
                .on_click(cx.listener(move |this, event: &ClickEvent, _, cx| {
                    this.open_variant_menu(SelectTarget::Row(index), event.position(), cx)
                }))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(
                    div()
                        .text_sm()
                        .text_color(rgb(theme::TEXT))
                        .truncate()
                        .child(title),
                )
                .child(div().text_sm().text_color(rgb(theme::MUTED)).child("⌄")),
        )
        .child(
            div()
                .mt(px(6.0))
                .text_xs()
                .text_color(rgb(if edited {
                    theme::HIGHLIGHT
                } else {
                    theme::FAINT
                }))
                .child(if edited {
                    tr!(
                        "{hint} · сохранена ручная правка",
                        "{hint} · manual edit saved"
                    )
                } else {
                    hint
                }),
        )
        .child(
            div().mt(px(9.0)).child(
                div()
                    .id(ElementId::named_usize("edit-mask", index))
                    .h(px(29.0))
                    .w_full()
                    .rounded(px(7.0))
                    .border_1()
                    .border_color(rgb(if can_edit {
                        theme::ACCENT
                    } else {
                        theme::BORDER
                    }))
                    .bg(rgb(if can_edit {
                        theme::ACCENT_DARK
                    } else {
                        theme::BG_DEEP
                    }))
                    .flex()
                    .items_center()
                    .justify_center()
                    .when(can_edit, |this| {
                        this.cursor_pointer()
                            .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.open_editor(index, cx)
                            }))
                    })
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(if can_edit {
                                theme::ACCENT
                            } else {
                                theme::FAINT
                            }))
                            .child(if !can_edit {
                                t("Маска ещё не готова", "Mask is not ready yet")
                            } else if edited {
                                t("Редактировать правку", "Edit correction")
                            } else {
                                t(
                                    "Редактировать маску и боксы",
                                    "Edit mask and boxes",
                                )
                            }),
                    ),
            ),
        )
        .child(div().mt(px(10.0)).child(section_label(t("ОЦЕНКА", "VERDICT"))))
        .child(
            div()
                .mt(px(4.0))
                .child(verdict_row(
                    index,
                    Verdict::Good,
                    t("пиздато", "good"),
                    verdict == Verdict::Good,
                    theme::GOOD,
                    theme::GOOD_DARK,
                    cx,
                ))
                .child(verdict_row(
                    index,
                    Verdict::Bad,
                    t("хуево", "bad"),
                    verdict == Verdict::Bad,
                    theme::BAD,
                    theme::BAD_DARK,
                    cx,
                )),
        )
}

fn render_photo(
    path: PathBuf,
    name: SharedString,
    title: String,
    result: ResultState,
) -> gpui::Div {
    let fallback_name = name.clone();
    let display_path = match &result {
        ResultState::Ready { path, .. } => path.clone(),
        ResultState::Loading { .. } | ResultState::Error { .. } => path,
    };
    let (badge, color, background) = match &result {
        ResultState::Loading { message } => (message.clone(), theme::ACCENT, theme::ACCENT_DARK),
        ResultState::Error { message } => (
            tr!(
                "Ошибка: {}",
                "Error: {}",
                message.lines().next().unwrap_or(message.as_str())
            ),
            theme::BAD,
            theme::BAD_DARK,
        ),
        ResultState::Ready {
            instances: Some(0), ..
        } => (
            tr!("{title} · ничего не найдено", "{title} · nothing found"),
            theme::TEXT_SOFT,
            theme::BORDER_SOFT,
        ),
        ResultState::Ready {
            instances: Some(count),
            score,
            edited: true,
            ..
        } => (
            tr!(
                "{title} · ручная правка · объектов: {count}{}",
                "{title} · manual edit · objects: {count}{}",
                score
                    .map(|value| format!(" · {value:.2}"))
                    .unwrap_or_default()
            ),
            theme::HIGHLIGHT,
            theme::WEED_DARK,
        ),
        ResultState::Ready {
            instances: Some(count),
            score,
            ..
        } => (
            tr!(
                "{title} · объектов: {count}{}",
                "{title} · objects: {count}{}",
                score
                    .map(|value| format!(" · {value:.2}"))
                    .unwrap_or_default()
            ),
            theme::GOOD,
            theme::GOOD_DARK,
        ),
        ResultState::Ready {
            instances: None, ..
        } => (title.clone(), theme::ACCENT, theme::ACCENT_DARK),
    };

    let edited = matches!(&result, ResultState::Ready { edited: true, .. });

    let (image_size, boxes) = match &result {
        ResultState::Ready {
            image_size, boxes, ..
        } => (*image_size, boxes.clone()),
        ResultState::Loading { .. } | ResultState::Error { .. } => (None, Vec::new()),
    };
    // The photograph is letterboxed inside the fixed photo area, so the boxes
    // are mapped onto it with the same fit calculation the image uses. Without
    // a recorded size the image falls back to a normal "contain" fit.
    let fitted = image_size.map(|size| fit_rect(PHOTO_WIDTH, PHOTO_HEIGHT, size));
    let (image_left, image_top, image_width, image_height) =
        fitted.unwrap_or((0.0, 0.0, PHOTO_WIDTH, PHOTO_HEIGHT));

    let picture = match fitted {
        Some((left, top, width, height)) => img(display_path)
            .absolute()
            .left(px(left))
            .top(px(top))
            .w(px(width))
            .h(px(height))
            .object_fit(ObjectFit::Fill),
        None => img(display_path)
            .absolute()
            .left(px(0.0))
            .top(px(0.0))
            .w_full()
            .h_full()
            .object_fit(ObjectFit::Contain),
    };

    let mut photo = div()
        .relative()
        .w(px(PHOTO_WIDTH))
        .flex_shrink_0()
        .h_full()
        .bg(rgb(theme::BG_DEEP))
        .overflow_hidden()
        .child(
            picture
                .with_loading(|| {
                    div()
                        .text_sm()
                        .text_color(rgb(theme::FAINT))
                        .child(t("Загрузка…", "Loading…"))
                        .into_any_element()
                })
                .with_fallback(move || {
                    div()
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .text_sm()
                                .text_color(rgb(theme::MUTED))
                                .child(t("Не удалось загрузить", "Could not load")),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::FAINT))
                                .child(fallback_name.clone()),
                        )
                        .into_any_element()
                }),
        );

    let mut placed_labels: Vec<(f32, f32, f32)> = Vec::new();
    for instance in &boxes {
        if !instance.box_xywh.iter().all(|value| value.is_finite()) {
            continue;
        }
        let left = image_left + instance.box_xywh[0] * image_width;
        let top = image_top + instance.box_xywh[1] * image_height;
        let width = (instance.box_xywh[2] * image_width).max(1.0);
        let height = (instance.box_xywh[3] * image_height).max(1.0);
        let text = confidence_text(instance.score, edited);
        let (label_left, label_top, label_width) =
            place_confidence_label(left, top, height, &text, &placed_labels);
        placed_labels.push((label_left, label_top, label_width));
        photo = photo
            .child(positioned_box(left, top, width, height, theme::HIGHLIGHT))
            .child(confidence_label(label_left, label_top, text));
    }

    photo = photo.child(
        div()
            .absolute()
            .left(px(12.0))
            .top(px(12.0))
            .max_w(px(520.0))
            .px(px(9.0))
            .py(px(5.0))
            .rounded(px(6.0))
            .bg(rgb(background))
            .border_1()
            .border_color(rgb(color))
            .text_xs()
            .text_color(rgb(color))
            .truncate()
            .child(badge),
    );

    if !matches!(result, ResultState::Ready { .. }) {
        photo = photo.child(
            div()
                .absolute()
                .left(px(12.0))
                .bottom(px(12.0))
                .px(px(8.0))
                .py(px(4.0))
                .rounded(px(5.0))
                .bg(rgba(0x090a0de0))
                .text_xs()
                .text_color(rgb(theme::FAINT))
                .child(t("показано исходное фото", "showing the source photo")),
        );
    }

    photo
}

/// Text of one confidence badge; the dataset baseline has no score.
fn confidence_text(score: Option<f64>, edited: bool) -> String {
    match score {
        Some(score) => format!(
            "Confidence level: {:.0}%",
            (score * 100.0).clamp(0.0, 100.0)
        ),
        None if edited => t("Ручная правка", "Manual edit").to_string(),
        None => t("Исходная маска", "Original mask").to_string(),
    }
}

/// Rough width of a confidence badge, used to keep neighbouring labels apart.
fn confidence_width(text: &str) -> f32 {
    (text.chars().count() as f32 * 6.6 + 12.0).min(PHOTO_WIDTH - 4.0)
}

/// Place the badge above its box, lifting it until it no longer overlaps a
/// badge that is already drawn. Adjacent plants otherwise hide each other's
/// confidence in the crowded part of a photograph.
fn place_confidence_label(
    box_left: f32,
    box_top: f32,
    box_height: f32,
    text: &str,
    placed: &[(f32, f32, f32)],
) -> (f32, f32, f32) {
    let width = confidence_width(text);
    let left = box_left
        .min((PHOTO_WIDTH - width - 2.0).max(0.0))
        .max(0.0);
    let mut top = if box_top - BOX_LABEL_HEIGHT >= 2.0 {
        box_top - BOX_LABEL_HEIGHT
    } else {
        box_top + 2.0
    };

    for _ in 0..6 {
        let overlaps = placed.iter().any(|&(other_left, other_top, other_width)| {
            left < other_left + other_width + 4.0
                && other_left < left + width + 4.0
                && top < other_top + BOX_LABEL_HEIGHT + 2.0
                && other_top < top + BOX_LABEL_HEIGHT + 2.0
        });
        if !overlaps {
            break;
        }
        top -= BOX_LABEL_HEIGHT + 2.0;
        if top < 2.0 {
            top = box_top + box_height + 2.0;
            break;
        }
    }

    let top = top.clamp(2.0, (PHOTO_HEIGHT - BOX_LABEL_HEIGHT).max(2.0));
    (left, top, width)
}

/// Confidence badge drawn directly above one detection box.
fn confidence_label(left: f32, top: f32, text: String) -> gpui::Div {
    div()
        .absolute()
        .left(px(left))
        .top(px(top))
        .px(px(5.0))
        .py(px(1.0))
        .rounded(px(4.0))
        .bg(rgba(0x0b0c10dd))
        .border_1()
        .border_color(rgb(theme::HIGHLIGHT))
        .text_xs()
        .text_color(rgb(theme::HIGHLIGHT))
        .child(text)
}

fn editor_tool_button(
    label: &'static str,
    active: bool,
    color: u32,
    tool: EditTool,
    cx: &mut Context<ReviewApp>,
) -> gpui::AnyElement {
    div()
        .id(ElementId::Name(
            format!("editor-tool-{}", tool as usize).into(),
        ))
        .h(px(31.0))
        .px(px(9.0))
        .rounded(px(6.0))
        .flex()
        .items_center()
        .gap(px(8.0))
        .cursor_pointer()
        .border_1()
        .border_color(rgb(if active {
            color
        } else {
            theme::BORDER_SOFT
        }))
        .bg(rgb(if active {
            theme::SURFACE_RAISED
        } else {
            theme::BG_DEEP
        }))
        .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
            this.set_editor_tool(tool, cx)
        }))
        .child(div().size(px(10.0)).rounded_full().bg(rgb(color)))
        .child(
            div()
                .text_xs()
                .text_color(rgb(if active {
                    theme::TEXT
                } else {
                    theme::TEXT_SOFT
                }))
                .child(label),
        )
        .into_any_element()
}

fn box_handle(left: f32, top: f32, color: u32) -> gpui::Div {
    div()
        .absolute()
        .left(px(left - 4.0))
        .top(px(top - 4.0))
        .size(px(8.0))
        .rounded(px(2.0))
        .bg(rgb(color))
        .border_1()
        .border_color(rgb(theme::BG_DEEP))
}

fn class_checkbox(
    id: &'static str,
    label: &'static str,
    checked: bool,
    accent: u32,
    accent_dark: u32,
    cx: &mut Context<ReviewApp>,
    on_toggle: impl Fn(&mut ReviewApp, &mut Context<ReviewApp>) + 'static,
) -> gpui::AnyElement {
    div()
        .id(ElementId::Name(format!("class-toggle-{id}").into()))
        .h(px(30.0))
        .px(px(9.0))
        .rounded(px(7.0))
        .flex()
        .items_center()
        .gap(px(7.0))
        .cursor_pointer()
        .when(checked, |this| this.bg(rgb(accent_dark)))
        .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| on_toggle(this, cx)))
        .child(
            div()
                .size(px(16.0))
                .flex_shrink_0()
                .rounded(px(4.0))
                .border_1()
                .border_color(rgb(if checked { accent } else { theme::BORDER }))
                .bg(rgb(if checked { accent } else { theme::BG_DEEP }))
                .flex()
                .items_center()
                .justify_center()
                .when(checked, |this| {
                    this.child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(theme::BG_DEEP))
                            .child("✓"),
                    )
                }),
        )
        .child(
            div()
                .text_xs()
                .text_color(rgb(if checked {
                    theme::TEXT
                } else {
                    theme::TEXT_SOFT
                }))
                .child(label),
        )
        .into_any_element()
}

fn verdict_row(
    index: usize,
    verdict: Verdict,
    label: &'static str,
    checked: bool,
    accent: u32,
    accent_dark: u32,
    cx: &mut Context<ReviewApp>,
) -> gpui::AnyElement {
    let row_id = match verdict {
        Verdict::Good => ElementId::named_usize("verdict-good", index),
        Verdict::Bad => ElementId::named_usize("verdict-bad", index),
        Verdict::None => ElementId::named_usize("verdict-none", index),
    };

    div()
        .id(row_id)
        .h(px(30.0))
        .mx(px(-6.0))
        .px(px(6.0))
        .rounded(px(7.0))
        .flex()
        .items_center()
        .gap(px(9.0))
        .cursor_pointer()
        .when(checked, |this| this.bg(rgb(accent_dark)))
        .hover(|this| this.bg(rgb(theme::SURFACE_RAISED)))
        .on_click(
            cx.listener(move |this, _: &ClickEvent, _, cx| this.toggle_verdict(index, verdict, cx)),
        )
        .child(
            div()
                .size(px(18.0))
                .flex_shrink_0()
                .rounded(px(5.0))
                .border_1()
                .border_color(rgb(if checked { accent } else { theme::BORDER }))
                .bg(rgb(if checked { accent } else { theme::BG_DEEP }))
                .flex()
                .items_center()
                .justify_center()
                .when(checked, |this| {
                    this.child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(theme::BG_DEEP))
                            .child("✓"),
                    )
                }),
        )
        .child(
            div()
                .text_sm()
                .text_color(rgb(if checked {
                    theme::TEXT
                } else {
                    theme::TEXT_SOFT
                }))
                .child(label),
        )
        .when(checked, |this| {
            this.child(div().flex_1())
                .child(div().text_xs().text_color(rgb(accent)).child(t("выбрано", "selected")))
        })
        .into_any_element()
}

fn fit_rect(container_width: f32, container_height: f32, image_size: [u32; 2]) -> Rect {
    let image_width = image_size[0] as f32;
    let image_height = image_size[1] as f32;
    if image_width <= 0.0 || image_height <= 0.0 {
        return (0.0, 0.0, container_width, container_height);
    }
    let scale = (container_width / image_width).min(container_height / image_height);
    let width = image_width * scale;
    let height = image_height * scale;
    (
        (container_width - width) / 2.0,
        (container_height - height) / 2.0,
        width,
        height,
    )
}

fn chip(text: impl Into<String>) -> gpui::Div {
    div()
        .px(px(8.0))
        .py(px(3.0))
        .rounded_full()
        .bg(rgb(theme::BG_DEEP))
        .border_1()
        .border_color(rgb(theme::BORDER_SOFT))
        .text_xs()
        .text_color(rgb(theme::TEXT_SOFT))
        .child(text.into())
}

fn positioned_box(left: f32, top: f32, width: f32, height: f32, color: u32) -> gpui::Div {
    div()
        .absolute()
        .left(px(left))
        .top(px(top))
        .w(px(width.max(1.0)))
        .h(px(height.max(1.0)))
        .rounded(px(2.0))
        .border_2()
        .border_color(rgb(color))
        .bg(rgba((color << 8) | 0x30))
}

fn sample_thumb(
    dataset_dir: &Path,
    sample: &ReferenceSample,
    width: f32,
    height: f32,
) -> gpui::Div {
    let (left, top, image_width, image_height) = fit_rect(width, height, sample.image_size);
    let mut thumb = div()
        .relative()
        .w(px(width))
        .h(px(height))
        .flex_shrink_0()
        .rounded(px(6.0))
        .bg(rgb(theme::BG_DEEP))
        .border_1()
        .border_color(rgb(theme::BORDER_SOFT))
        .overflow_hidden()
        .child(
            img(sample.path(dataset_dir))
                .absolute()
                .left(px(left))
                .top(px(top))
                .w(px(image_width))
                .h(px(image_height))
                .object_fit(ObjectFit::Fill),
        );

    if let Some(box_xywh) = sample.box_xywh {
        thumb = thumb.child(positioned_box(
            left + box_xywh[0] * image_width,
            top + box_xywh[1] * image_height,
            box_xywh[2] * image_width,
            box_xywh[3] * image_height,
            theme::ACCENT,
        ));
    }

    thumb
}

fn render_picker_row(
    image_index: usize,
    name: String,
    path: PathBuf,
    selected: bool,
    cx: &mut Context<ReviewApp>,
) -> gpui::AnyElement {
    div()
        .id(ElementId::Name(format!("picker-row-{image_index}").into()))
        .h(px(PICKER_ROW_HEIGHT))
        .px(px(8.0))
        .flex()
        .items_center()
        .gap(px(8.0))
        .cursor_pointer()
        .when(selected, |this| this.bg(rgb(theme::SURFACE_RAISED)))
        .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
            this.toggle_picker_selection(image_index, cx)
        }))
        .child(
            div()
                .size(px(16.0))
                .flex_shrink_0()
                .rounded(px(4.0))
                .border_1()
                .border_color(rgb(if selected {
                    theme::ACCENT
                } else {
                    theme::BORDER
                }))
                .bg(rgb(if selected {
                    theme::ACCENT
                } else {
                    theme::BG_DEEP
                }))
                .flex()
                .items_center()
                .justify_center()
                .when(selected, |this| {
                    this.child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(theme::BG_DEEP))
                            .child("✓"),
                    )
                }),
        )
        .child(
            div()
                .size(px(50.0))
                .h(px(36.0))
                .flex_shrink_0()
                .rounded(px(4.0))
                .overflow_hidden()
                .bg(rgb(theme::BG_DEEP))
                .child(img(path).size_full().object_fit(ObjectFit::Cover)),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_xs()
                .text_color(rgb(if selected {
                    theme::TEXT
                } else {
                    theme::TEXT_SOFT
                }))
                .truncate()
                .child(name),
        )
        .into_any_element()
}

fn section_label(label: &'static str) -> gpui::Div {
    div().text_xs().text_color(rgb(theme::FAINT)).child(label)
}

fn count_chip(symbol: &'static str, value: usize, color: u32, background: u32) -> gpui::Div {
    div()
        .flex()
        .items_center()
        .gap(px(5.0))
        .px(px(7.0))
        .py(px(4.0))
        .rounded(px(6.0))
        .bg(rgb(background))
        .child(div().text_xs().text_color(rgb(color)).child(symbol))
        .child(
            div()
                .text_xs()
                .text_color(rgb(theme::TEXT_SOFT))
                .child(value.to_string()),
        )
}

fn stat_card(label: &'static str, value: usize, color: u32, hint: &'static str) -> gpui::Div {
    div()
        .flex_1()
        .p(px(14.0))
        .rounded(px(10.0))
        .bg(rgb(theme::BG_DEEP))
        .border_1()
        .border_color(rgb(theme::BORDER_SOFT))
        .flex()
        .flex_col()
        .gap(px(3.0))
        .child(div().text_xs().text_color(rgb(theme::MUTED)).child(label))
        .child(
            div()
                .text_2xl()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(color))
                .child(value.to_string()),
        )
        .child(div().text_xs().text_color(rgb(theme::FAINT)).child(hint))
}

fn dataset_label(dir: &Path) -> String {
    let name = dir
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| dir.display().to_string());

    if name == "images"
        && let Some(parent) = dir.parent().and_then(|path| path.file_name())
    {
        return format!("{}/images", parent.to_string_lossy());
    }

    name
}

fn short_path(path: &Path) -> String {
    let text = path.display().to_string();
    if let Some(index) = text.rfind("dataset_review\\") {
        return text[index..].replace('\\', "/");
    }
    if let Some(index) = text.rfind("dataset_review/") {
        return text[index..].to_string();
    }
    text
}

fn tail_path(path: &Path, components: usize) -> String {
    let parts: Vec<String> = path
        .components()
        .rev()
        .take(components)
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect();
    parts.into_iter().rev().collect::<Vec<_>>().join("/")
}

fn simple_lru_cache(id: impl Into<ElementId>, max_items: usize) -> SimpleLruCacheProvider {
    SimpleLruCacheProvider {
        id: id.into(),
        max_items,
    }
}

struct SimpleLruCacheProvider {
    id: ElementId,
    max_items: usize,
}

impl ImageCacheProvider for SimpleLruCacheProvider {
    fn provide(&mut self, window: &mut Window, cx: &mut App) -> AnyImageCache {
        window
            .with_global_id(self.id.clone(), |global_id, window| {
                window.with_element_state::<Entity<SimpleLruCache>, _>(
                    global_id,
                    |cache, _window| {
                        let mut cache = cache.unwrap_or_else(|| {
                            cx.new(|cx| SimpleLruCache::new(self.max_items, cx))
                        });
                        if cache.read(cx).max_items != self.max_items {
                            cache = cx.new(|cx| SimpleLruCache::new(self.max_items, cx));
                        }
                        (cache.clone(), cache)
                    },
                )
            })
            .into()
    }
}

struct SimpleLruCache {
    max_items: usize,
    usages: Vec<u64>,
    cache: HashMap<u64, ImageCacheItem>,
}

impl SimpleLruCache {
    fn new(max_items: usize, cx: &mut Context<Self>) -> Self {
        cx.on_release(|cache, cx| {
            for (_, mut item) in std::mem::take(&mut cache.cache) {
                if let Some(Ok(image)) = item.get() {
                    cx.drop_image(image, None);
                }
            }
        })
        .detach();

        Self {
            max_items,
            usages: Vec::with_capacity(max_items),
            cache: HashMap::with_capacity(max_items),
        }
    }
}

impl ImageCache for SimpleLruCache {
    fn load(
        &mut self,
        resource: &Resource,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<Result<Arc<RenderImage>, ImageCacheError>> {
        let hash = hash(resource);

        if let Some(item) = self.cache.get_mut(&hash) {
            if let Some(index) = self.usages.iter().position(|value| *value == hash) {
                self.usages.remove(index);
                self.usages.insert(0, hash);
            }
            return item.get();
        }

        let future = AssetLogger::<ImageAssetLoader>::load(resource.clone(), cx);
        let task = cx.background_executor().spawn(future).shared();

        if self.usages.len() == self.max_items {
            let oldest = self.usages.pop().unwrap();
            let mut item = self.cache.remove(&oldest).unwrap();
            if let Some(Ok(image)) = item.get() {
                cx.drop_image(image, Some(window));
            }
        }

        self.cache
            .insert(hash, ImageCacheItem::Loading(task.clone()));
        self.usages.insert(0, hash);

        let entity = window.current_view();
        window
            .spawn(cx, {
                async move |cx| {
                    _ = task.await;
                    cx.on_next_frame(move |_, cx| {
                        cx.notify(entity);
                    });
                }
            })
            .detach();

        None
    }
}
