//! The two-page review shell.
//!
//! Page 1 is a virtualised vertical feed of dataset photographs. Each card has
//! the file name, the detection variant used for that photograph, and two
//! mutually exclusive verdict checkboxes. Page 2 is the future conditions
//! editor; for now it shows the run settings that the editor will operate on.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::FutureExt;

use gpui::{
    AnyImageCache, App, Asset as _, AssetLogger, ClickEvent, Context, Deferred, ElementId, Entity,
    ImageAssetLoader, ImageCache, ImageCacheError, ImageCacheItem, ImageCacheProvider, MouseButton,
    MouseDownEvent, ObjectFit, Point, RenderImage, Resource, SharedString, UniformListScrollHandle,
    Window, anchored, deferred, div, hash, image_cache, img, point, prelude::*, px, relative, rgb,
    uniform_list,
};

use crate::dataset::{self, Counts, ImageItem, ReviewStore, RunConditions, Variant, Verdict};
use crate::theme;

const FEED_WIDTH: f32 = 960.0;
const ROW_HEIGHT: f32 = 372.0;
const CARD_HEIGHT: f32 = 356.0;
const IMAGE_CACHE_SIZE: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    Review,
    Conditions,
}

#[derive(Clone, Copy, Debug)]
struct OpenSelect {
    image_index: usize,
    position: Point<gpui::Pixels>,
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
    scroll_handle: UniformListScrollHandle,
    load_error: Option<String>,
    save_error: Option<String>,
    conditions: RunConditions,
}

impl ReviewApp {
    pub fn new(_cx: &mut Context<Self>) -> Self {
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

        Self {
            images,
            store,
            state_path,
            dataset_dir,
            dataset_key,
            default_variant,
            page: Page::Review,
            open_select: None,
            scroll_handle: UniformListScrollHandle::new(),
            load_error,
            save_error: None,
            conditions: RunConditions::load(),
        }
    }

    fn counts(&self) -> Counts {
        self.store
            .counts(self.images.iter().map(|item| item.name.as_str()))
    }

    fn variant_usage(&self) -> Vec<(Variant, usize)> {
        let mut usage: Vec<(Variant, usize)> = dataset::VARIANTS
            .iter()
            .map(|variant| (*variant, 0))
            .collect();

        for image in &self.images {
            let Some(entry) = self.store.entry(&image.name) else {
                continue;
            };
            if !entry.verdict.is_reviewed() {
                continue;
            }
            if let Some((_, count)) = usage
                .iter_mut()
                .find(|(variant, _)| variant.id == entry.variant)
            {
                *count += 1;
            }
        }

        usage
    }

    fn persist(&mut self) {
        self.store.dataset = self.dataset_key.clone();
        self.save_error = self.store.save(&self.state_path).err();
    }

    fn set_page(&mut self, page: Page, cx: &mut Context<Self>) {
        self.page = page;
        self.open_select = None;
        cx.notify();
    }

    fn open_variant_menu(
        &mut self,
        image_index: usize,
        position: Point<gpui::Pixels>,
        cx: &mut Context<Self>,
    ) {
        let already_open = self
            .open_select
            .as_ref()
            .is_some_and(|open| open.image_index == image_index);

        self.open_select = if already_open {
            None
        } else {
            Some(OpenSelect {
                image_index,
                position,
            })
        };
        cx.notify();
    }

    fn choose_variant(
        &mut self,
        image_index: usize,
        variant_id: &'static str,
        cx: &mut Context<Self>,
    ) {
        if let Some(name) = self.images.get(image_index).map(|item| item.name.clone()) {
            self.store.set_variant(&name, variant_id);
            self.persist();
        }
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
                            .child("Разметка табака"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(format!("{dataset_label} · {total} фото")),
                    ),
            )
            .child(div().w(px(1.0)).h(px(30.0)).bg(rgb(theme::BORDER_SOFT)))
            .child(self.render_tabs(cx))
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
                            .child("Проверено")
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
            .child(self.tab("Проверка", Page::Review, cx))
            .child(self.tab("Условия", Page::Conditions, cx))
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

                    let variant_id = this.store.variant_for(&item.name, &this.default_variant);
                    let variant = dataset::variant_by_id(&variant_id);
                    let verdict = this.store.verdict_for(&item.name);

                    rows.push(render_row(
                        index,
                        SharedString::from(item.name.clone()),
                        item.path.clone(),
                        variant,
                        verdict,
                        cx,
                    ));
                }
                rows
            });

            return div()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .justify_center()
                .child(
                    div()
                        .w_full()
                        .max_w(px(FEED_WIDTH))
                        .h_full()
                        .min_h_0()
                        .child(
                            image_cache(simple_lru_cache("review-image-cache", IMAGE_CACHE_SIZE))
                                .size_full()
                                .child(
                                    uniform_list("review-list", count, processor)
                                        .size_full()
                                        .track_scroll(self.scroll_handle.clone()),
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
                    .child("Не удалось загрузить фотографии"),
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
                    .child("Укажите папку с изображениями одним из способов:"),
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
        let status = match &self.save_error {
            Some(error) => div()
                .text_color(rgb(theme::BAD))
                .child(format!("Ошибка сохранения: {error}"))
                .into_any_element(),
            None => div()
                .text_color(rgb(theme::FAINT))
                .child(format!("Автосохранение · {}", short_path(&self.state_path)))
                .into_any_element(),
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
                    .child(format!("Датасет: {}", self.dataset_dir.display())),
            )
            .child(status)
    }

    fn render_conditions(&mut self, _cx: &mut Context<Self>) -> gpui::AnyElement {
        let counts = self.counts();
        let usage = self.variant_usage();
        let conditions = self.conditions.clone();
        let prompt_title = conditions
            .prompt_mode
            .as_deref()
            .map(|mode| dataset::variant_by_id(mode).title.to_string())
            .unwrap_or_else(|| "—".to_string());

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
                        .max_w(px(FEED_WIDTH))
                        .px(px(24.0))
                        .py(px(24.0))
                        .flex()
                        .flex_col()
                        .gap(px(14.0))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(theme::ACCENT))
                                        .child("ВТОРОЙ ЭКРАН"),
                                )
                                .child(
                                    div()
                                        .text_2xl()
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(theme::TEXT))
                                        .child("Условия выделения"),
                                )
                                .child(
                                    div()
                                        .text_sm()
                                        .text_color(rgb(theme::MUTED))
                                        .child(
                                            "Здесь появится редактор условий. Пока экран показывает \
                                             настройки текущего прогона разметки.",
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .p(px(16.0))
                                .rounded(px(14.0))
                                .bg(rgb(theme::SURFACE))
                                .border_1()
                                .border_color(rgb(theme::BORDER))
                                .flex()
                                .flex_col()
                                .gap(px(14.0))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(theme::TEXT))
                                                .child("Текущий прогон псевдоразметки"),
                                        )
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
                                                    "config.json найден"
                                                } else {
                                                    "config.json не найден"
                                                }),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .gap(px(12.0))
                                        .child(field(
                                            "Способ детекции",
                                            prompt_title,
                                            conditions
                                                .prompt_mode
                                                .clone()
                                                .unwrap_or_else(|| "tobacco_prompt_mode".to_string()),
                                        ))
                                        .child(field(
                                            "Уверенность",
                                            conditions
                                                .confidence
                                                .map(|value| format!("{value:.2}"))
                                                .unwrap_or_else(|| "—".to_string()),
                                            "confidence",
                                        ))
                                        .child(field(
                                            "Разрешение",
                                            conditions
                                                .resolution
                                                .map(|value| format!("{value} px"))
                                                .unwrap_or_else(|| "—".to_string()),
                                            "resolution",
                                        ))
                                        .child(field(
                                            "Промпт сорняка",
                                            conditions
                                                .weed_prompt
                                                .clone()
                                                .unwrap_or_else(|| "—".to_string()),
                                            "weed_prompt",
                                        )),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(theme::FAINT))
                                        .child(format!(
                                            "Чекпоинт: {} · {}",
                                            conditions
                                                .checkpoint
                                                .clone()
                                                .unwrap_or_else(|| "—".to_string()),
                                            tail_path(&conditions.path, 4),
                                        )),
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
                                        .child("Сводка проверки"),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .gap(px(12.0))
                                        .child(stat_card(
                                            "Проверено",
                                            counts.reviewed,
                                            theme::TEXT,
                                            "из всех фотографий",
                                        ))
                                        .child(stat_card(
                                            "Пиздато",
                                            counts.good,
                                            theme::GOOD,
                                            "выделение удачное",
                                        ))
                                        .child(stat_card(
                                            "Хуево",
                                            counts.bad,
                                            theme::BAD,
                                            "выделение неудачное",
                                        )),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_wrap()
                                        .gap(px(8.0))
                                        .children(usage.into_iter().map(|(variant, count)| {
                                            div()
                                                .px(px(9.0))
                                                .py(px(4.0))
                                                .rounded_full()
                                                .bg(rgb(theme::BG_DEEP))
                                                .border_1()
                                                .border_color(rgb(theme::BORDER_SOFT))
                                                .text_xs()
                                                .text_color(rgb(theme::TEXT_SOFT))
                                                .child(format!("{} · {count}", variant.title))
                                        })),
                                ),
                        )
                        .child(
                            div()
                                .p(px(18.0))
                                .rounded(px(14.0))
                                .border_1()
                                .border_dashed()
                                .border_color(rgb(theme::BORDER))
                                .flex()
                                .items_center()
                                .gap(px(16.0))
                                .child(
                                    div()
                                        .size(px(38.0))
                                        .flex_shrink_0()
                                        .rounded(px(10.0))
                                        .bg(rgb(theme::SURFACE_RAISED))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_lg()
                                        .text_color(rgb(theme::MUTED))
                                        .child("✎"),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap(px(3.0))
                                        .child(
                                            div()
                                                .text_sm()
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(rgb(theme::TEXT))
                                                .child("Редактор условий — следующий шаг"),
                                        )
                                        .child(
                                            div()
                                                .text_sm()
                                                .text_color(rgb(theme::MUTED))
                                                .child(
                                                    "Опишите, какие условия нужно менять и как они \
                                                     должны влиять на выделение, — форма появится здесь.",
                                                ),
                                        ),
                                ),
                        ),
                ),
            )
            )
            .into_any_element()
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
        }

        let footer = self.render_footer();
        root = root.child(footer);

        if let Some(open) = self.open_select {
            let menu = self.render_menu(open, cx);
            root = root.child(menu);
        }

        root
    }
}

impl ReviewApp {
    fn render_menu(&self, open: OpenSelect, cx: &mut Context<Self>) -> Deferred {
        let Some(item) = self.images.get(open.image_index) else {
            return deferred(div());
        };
        let name = item.name.clone();
        let selected = self.store.variant_for(&name, &self.default_variant);
        let image_index = open.image_index;

        let mut options = div().flex().flex_col().gap(px(1.0));
        for variant in dataset::VARIANTS {
            let is_selected = variant.id == selected;
            options = options.child(
                div()
                    .id(ElementId::Name(
                        format!("variant-option-{image_index}-{}", variant.id).into(),
                    ))
                    .flex()
                    .items_start()
                    .gap(px(10.0))
                    .px(px(10.0))
                    .py(px(8.0))
                    .rounded(px(8.0))
                    .cursor_pointer()
                    .when(is_selected, |this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .hover(|this| this.bg(rgb(theme::SURFACE_HOVER)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.choose_variant(image_index, variant.id, cx)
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
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(rgb(theme::TEXT))
                                    .child(variant.title),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .child(variant.hint),
                            ),
                    )
                    .when(is_selected, |this| {
                        this.child(div().flex_1()).child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::ACCENT))
                                .child("выбрано"),
                        )
                    }),
            );
        }

        let panel = div()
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
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::FAINT))
                            .child("СПОСОБ ДЕТЕКЦИИ"),
                    )
                    .child(
                        div()
                            .text_sm()
                            .text_color(rgb(theme::TEXT_SOFT))
                            .truncate()
                            .child(name),
                    ),
            )
            .child(options);

        deferred(
            anchored()
                .position(open.position + point(px(4.0), px(32.0)))
                .snap_to_window()
                .child(panel),
        )
        .with_priority(11)
    }
}

fn render_row(
    index: usize,
    name: SharedString,
    path: PathBuf,
    variant: Variant,
    verdict: Verdict,
    cx: &mut Context<ReviewApp>,
) -> gpui::Div {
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
                .child(render_meta_panel(index, &name, variant, verdict, cx))
                .child(render_photo(path, name)),
        )
}

fn render_meta_panel(
    index: usize,
    name: &SharedString,
    variant: Variant,
    verdict: Verdict,
    cx: &mut Context<ReviewApp>,
) -> gpui::Div {
    div()
        .w(px(310.0))
        .flex_shrink_0()
        .h_full()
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
                .child(div().text_xs().text_color(rgb(theme::FAINT)).child("фото")),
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
        .child(section_label("СПОСОБ ДЕТЕКЦИИ"))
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
                    this.open_variant_menu(index, event.position(), cx)
                }))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(
                    div()
                        .text_sm()
                        .text_color(rgb(theme::TEXT))
                        .truncate()
                        .child(variant.title),
                )
                .child(div().text_sm().text_color(rgb(theme::MUTED)).child("⌄")),
        )
        .child(
            div()
                .mt(px(6.0))
                .text_xs()
                .text_color(rgb(theme::FAINT))
                .child(variant.hint),
        )
        .child(div().mt(px(14.0)).child(section_label("ОЦЕНКА")))
        .child(
            div()
                .mt(px(4.0))
                .child(verdict_row(
                    index,
                    Verdict::Good,
                    "пиздато",
                    verdict == Verdict::Good,
                    theme::GOOD,
                    theme::GOOD_DARK,
                    cx,
                ))
                .child(verdict_row(
                    index,
                    Verdict::Bad,
                    "хуево",
                    verdict == Verdict::Bad,
                    theme::BAD,
                    theme::BAD_DARK,
                    cx,
                )),
        )
}

fn render_photo(path: PathBuf, name: SharedString) -> gpui::Div {
    let fallback_name = name.clone();

    div()
        .flex_1()
        .min_w_0()
        .h_full()
        .bg(rgb(theme::BG_DEEP))
        .border_l_1()
        .border_color(rgb(theme::BORDER_SOFT))
        .flex()
        .items_center()
        .justify_center()
        .overflow_hidden()
        .child(
            img(path)
                .size_full()
                .object_fit(ObjectFit::Contain)
                .with_loading(|| {
                    div()
                        .text_sm()
                        .text_color(rgb(theme::FAINT))
                        .child("Загрузка…")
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
                                .child("Не удалось загрузить"),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::FAINT))
                                .child(fallback_name.clone()),
                        )
                        .into_any_element()
                }),
        )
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
                .child(div().text_xs().text_color(rgb(accent)).child("выбрано"))
        })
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

fn field(label: &'static str, value: String, hint: impl Into<String>) -> gpui::Div {
    let hint = hint.into();

    div()
        .flex_1()
        .min_w_0()
        .p(px(14.0))
        .rounded(px(10.0))
        .bg(rgb(theme::BG_DEEP))
        .border_1()
        .border_color(rgb(theme::BORDER_SOFT))
        .flex()
        .flex_col()
        .gap(px(4.0))
        .child(div().text_xs().text_color(rgb(theme::FAINT)).child(label))
        .child(
            div()
                .text_base()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(theme::TEXT))
                .truncate()
                .child(value),
        )
        .child(
            div()
                .text_xs()
                .text_color(rgb(theme::MUTED))
                .truncate()
                .child(hint),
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
