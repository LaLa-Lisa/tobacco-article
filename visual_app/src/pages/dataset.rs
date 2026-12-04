//! Страница «Датасет»: выбор пути и прокручиваемая галерея кадров
//! с переключателями боксов и масок.

use std::collections::HashMap;

use gpui::{
    AnyElement, Context, Div, MouseButton, ObjectFit, ParentElement, SharedString, Stateful,
    Styled, div, img, prelude::*, px, relative, uniform_list,
};

use crate::app::VisualApp;
use crate::dataset::{
    DatasetData, DatasetImage, GALLERY_COLUMNS, GALLERY_ROW_HEIGHT, LoadState, PreviewKey,
    PreviewOptions, PreviewSlot, SplitData, mask_color, scroll_metrics,
};
use crate::pages::warnings;
use crate::state::short_path;
use crate::theme;
use crate::widgets::{self, ButtonKind};

pub fn dataset_page(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let page = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .gap_3()
        .child(path_bar(app, cx));

    match &app.browser.state {
        LoadState::Empty => page.child(empty_state(cx)),
        LoadState::Loading => page.child(loading_state(app)),
        LoadState::Failed(message) => page.child(failed_state(message, cx)),
        LoadState::Ready(data) => {
            let mut page = page;
            if !data.warnings.is_empty() {
                page = page.child(warnings(&data.warnings));
            }
            page.child(gallery(app, cx))
        }
    }
}

fn path_bar(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let selected_path = app.settings.viewer_dataset_path().map(str::to_string);
    let label = selected_path
        .as_deref()
        .map(short_path)
        .unwrap_or_else(|| "не выбран".into());

    let mut bar = div()
        .flex()
        .items_center()
        .gap_5()
        .flex_wrap()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .flex_1()
                .min_w(px(320.))
                .child(widgets::faint(
                    "data.yaml, каталог датасета или список изображений",
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(widgets::mono(label))
                        .child(
                            widgets::button("Файл…", ButtonKind::Ghost, true)
                                .id("pick-viewer-dataset-file")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_viewer_dataset_file(cx)
                                })),
                        )
                        .child(
                            widgets::button("Каталог…", ButtonKind::Ghost, true)
                                .id("pick-viewer-dataset-directory")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_viewer_dataset_directory(cx)
                                })),
                        )
                        .child(
                            widgets::button(
                                "Обновить",
                                ButtonKind::Ghost,
                                selected_path.is_some(),
                            )
                            .id("reload-viewer-dataset")
                            .when(selected_path.is_some(), |element| {
                                element.on_click(
                                    cx.listener(|this, _, _, cx| this.load_viewer_dataset(cx)),
                                )
                            }),
                        ),
                )
                .when_some(selected_path, |element, path| {
                    element.child(widgets::faint(path).truncate())
                })
                .when_some(app.browser.data(), |element, data| {
                    element.child(
                        widgets::faint(format!(
                            "корень: {}",
                            short_path(&data.root.display().to_string())
                        ))
                        .truncate(),
                    )
                })
                .when_some(
                    app.browser
                        .data()
                        .filter(|data| !data.class_names.is_empty()),
                    |element, data| {
                        element.child(
                            widgets::faint(format!(
                                "классы: {}",
                                data.class_names.join(", ")
                            ))
                            .truncate(),
                        )
                    },
                ),
        );

    if let Some(data) = app.browser.data() {
        bar = bar.child(splits_block(app, data, cx)).child(toggles(app, cx));
    }
    bar
}

pub(crate) fn splits_block(
    app: &VisualApp,
    data: &DatasetData,
    cx: &mut Context<VisualApp>,
) -> Div {
    let mut block = div().flex().items_center().gap_2().flex_wrap();
    block = block.child(widgets::faint("Выборка"));
    for (index, split) in data.splits.iter().enumerate() {
        block = block.child(split_chip(index, split, index == app.browser.split, cx));
    }
    block.child(widgets::faint(format!("всего {}", data.total_images())))
}

fn split_chip(
    index: usize,
    split: &SplitData,
    active: bool,
    cx: &mut Context<VisualApp>,
) -> Stateful<Div> {
    let base = div()
        .id(SharedString::from(format!("dataset-split-{index}")))
        .flex()
        .items_center()
        .h(px(26.))
        .px_2()
        .rounded(px(6.))
        .border_1()
        .text_xs()
        .cursor_pointer()
        .bg(if active {
            theme::accent_soft()
        } else {
            theme::panel_soft()
        })
        .text_color(if active {
            theme::accent()
        } else {
            theme::muted()
        })
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click(cx.listener(move |this, _, _, cx| this.select_dataset_split(index, cx)));
    base.child(format!("{} · {}", split.name, split.count()))
}

fn toggles(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let mut block = div()
        .flex()
        .items_center()
        .gap_2()
        .flex_wrap()
        .child(toggle(
            "Боксы",
            app.browser.show_boxes,
            "toggle-dataset-boxes",
            cx.listener(|this, _, _, cx| this.toggle_dataset_boxes(cx)),
        ))
        .child(toggle(
            "Маски",
            app.browser.show_masks,
            "toggle-dataset-masks",
            cx.listener(|this, _, _, cx| this.toggle_dataset_masks(cx)),
        ));

    let Some(data) = app.browser.data() else {
        return block;
    };
    if !app.browser.show_masks || data.mask_classes.is_empty() {
        return block;
    }

    block = block
        .child(div().w(px(1.)).h(px(16.)).bg(theme::border()))
        .child(widgets::faint("классы масок"));
    for class in data.mask_classes.iter().copied() {
        block = block.child(mask_class_chip(app, data, class, cx));
    }
    if !app.browser.hidden_mask_classes.is_empty() {
        block = block.child(
            widgets::button("Показать все", ButtonKind::Ghost, true)
                .id("show-all-mask-classes")
                .on_click(cx.listener(|this, _, _, cx| this.show_all_mask_classes(cx))),
        );
    }
    block
}

/// Переключатель одного класса маски: скрывает только его, остальные остаются.
fn mask_class_chip(
    app: &VisualApp,
    data: &DatasetData,
    class: u8,
    cx: &mut Context<VisualApp>,
) -> Stateful<Div> {
    let visible = app.browser.mask_class_visible(class);
    let label = data.mask_class_label(class);
    let text = if label == format!("класс {class}") {
        label
    } else {
        format!("{label} · {class}")
    };
    div()
        .id(SharedString::from(format!("mask-class-{class}")))
        .flex()
        .items_center()
        .gap_2()
        .h(px(28.))
        .px_2()
        .rounded(px(6.))
        .border_1()
        .cursor_pointer()
        .bg(if visible {
            theme::selected()
        } else {
            theme::panel_soft()
        })
        .border_color(if visible {
            theme::accent()
        } else {
            theme::border()
        })
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click(cx.listener(move |this, _, _, cx| this.toggle_mask_class(class, cx)))
        .child(widgets::checkbox(visible))
        .child(widgets::dot(gpui::rgb(rgb(mask_color(class as usize)))))
        .child(
            div()
                .text_xs()
                .text_color(if visible { theme::text() } else { theme::faint() })
                .child(text),
        )
}

fn rgb(value: [u8; 3]) -> u32 {
    u32::from_be_bytes([0, value[0], value[1], value[2]])
}

fn toggle(
    label: &'static str,
    active: bool,
    id: &'static str,
    handler: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .items_center()
        .gap_2()
        .h(px(28.))
        .px_2()
        .rounded(px(6.))
        .border_1()
        .cursor_pointer()
        .bg(if active {
            theme::selected()
        } else {
            theme::panel_soft()
        })
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click(handler)
        .child(widgets::checkbox(active))
        .child(
            div()
                .text_xs()
                .text_color(if active { theme::text() } else { theme::muted() })
                .child(label),
        )
}

fn gallery(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let Some(split) = app.browser.split() else {
        return empty_hint("Нет выбранной выборки");
    };
    let images = split.images.clone();
    let count = images.len();
    if count == 0 {
        return empty_hint("В выборке нет изображений");
    }
    let rows = (count + GALLERY_COLUMNS - 1) / GALLERY_COLUMNS;
    let options = app.browser.options();
    let previews = app.browser.previews.clone();
    let visible = app.browser.visible_shared.clone();

    let list = uniform_list(
        SharedString::from(format!("dataset-gallery-{}", app.browser.split)),
        rows,
        move |range, _window, _cx| {
            if let Ok(mut current) = visible.lock() {
                *current = range.clone();
            }
            range
                .map(|row| gallery_row(&images, &previews, options, row))
                .collect()
        },
    )
    .flex_1()
    .min_h_0()
    .track_scroll(app.browser.gallery_scroll.clone());

    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .gap_2()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .px_1()
                .child(widgets::muted(format!("Изображения · {count}")))
                .child(widgets::faint("прокрутите выборку целиком")),
        )
        .child(
            div()
                .flex()
                .flex_1()
                .min_h_0()
                .gap_1()
                .on_scroll_wheel(cx.listener(|_, _, _, cx| cx.notify()))
                .child(list)
                .child(scrollbar(app, cx)),
        )
}

pub(crate) fn scrollbar(app: &VisualApp, cx: &mut Context<VisualApp>) -> Stateful<Div> {
    let metrics = scroll_metrics(&app.browser.gallery_scroll);
    let mut track = div()
        .id("dataset-scrollbar")
        .relative()
        .flex_none()
        .w(px(18.))
        .h_full()
        .cursor_pointer()
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(
                |this: &mut VisualApp,
                 event: &gpui::MouseDownEvent,
                 _: &mut gpui::Window,
                 cx: &mut Context<VisualApp>| {
                    if let Some(fraction) = this.browser.scroll_fraction_at(event.position.y) {
                        this.scroll_gallery_to(fraction, cx);
                    }
                },
            ),
        )
        .on_mouse_move(cx.listener(
            |this: &mut VisualApp,
             event: &gpui::MouseMoveEvent,
             _: &mut gpui::Window,
             cx: &mut Context<VisualApp>| {
                if event.dragging()
                    && let Some(fraction) = this.browser.scroll_fraction_at(event.position.y)
                {
                    this.scroll_gallery_to(fraction, cx);
                }
            },
        ))
        .child(
            div()
                .absolute()
                .left(px(6.))
                .top(px(0.))
                .w(px(6.))
                .h_full()
                .rounded(px(3.))
                .bg(theme::border()),
        );

    if let Some((fraction, thumb)) = metrics {
        track = track.child(
            div()
                .absolute()
                .left(px(4.))
                .w(px(10.))
                .top(relative(fraction * (1.0 - thumb)))
                .h(relative(thumb))
                .rounded(px(5.))
                .bg(theme::accent())
                .hover(|style| style.bg(theme::text())),
        );
    }
    track
}

fn gallery_row(
    images: &[DatasetImage],
    previews: &HashMap<PreviewKey, PreviewSlot>,
    options: PreviewOptions,
    row: usize,
) -> AnyElement {
    let mut line = div().flex().gap_2().h(px(GALLERY_ROW_HEIGHT)).w_full();
    for column in 0..GALLERY_COLUMNS {
        let index = row * GALLERY_COLUMNS + column;
        if index < images.len() {
            line = line.child(gallery_card(images, previews, options, index));
        } else {
            line = line.child(div().flex_1());
        }
    }
    line.into_any_element()
}

fn gallery_card(
    images: &[DatasetImage],
    previews: &HashMap<PreviewKey, PreviewSlot>,
    options: PreviewOptions,
    index: usize,
) -> AnyElement {
    let item = &images[index];
    let key = PreviewKey {
        image: item.image.clone(),
        options,
    };
    let mask = if item.mask.is_some() {
        "маска есть"
    } else {
        "без маски"
    };

    let area = div()
        .flex_1()
        .min_h_0()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(6.))
        .bg(theme::bg())
        .border_1()
        .border_color(theme::border())
        .overflow_hidden();

    let (area, dimensions) = match previews.get(&key) {
        Some(PreviewSlot::Ready {
            image,
            source_width,
            source_height,
        }) => (
            area.child(
                img(image.clone())
                    .object_fit(ObjectFit::Contain)
                    .w_full()
                    .h_full(),
            ),
            format!(" · {source_width}×{source_height}"),
        ),
        Some(PreviewSlot::Failed(message)) => (area.child(widgets::faint(message.clone())), String::new()),
        Some(PreviewSlot::Loading) | None => {
            (area.child(widgets::faint("Загрузка…")), String::new())
        }
    };

    div()
        .id(SharedString::from(format!("dataset-card-{index}")))
        .flex()
        .flex_col()
        .gap_1()
        .flex_1()
        .min_w_0()
        .h_full()
        .p_2()
        .rounded(px(8.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .flex_1()
                        .min_w_0()
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme::text())
                                .truncate()
                                .child(item.name()),
                        )
                        .child(
                            widgets::faint(format!(
                                "#{} · боксов {} · полигонов {} · {mask}{dimensions}",
                                index + 1,
                                item.boxes,
                                item.polygons
                            ))
                            .truncate(),
                        ),
                )
                .when(item.mask.is_some(), |element| {
                    element.child(widgets::dot(theme::ok()))
                }),
        )
        .child(area)
        .into_any_element()
}

fn empty_hint(text: &'static str) -> Div {
    div()
        .flex()
        .flex_1()
        .min_h_0()
        .items_center()
        .justify_center()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(widgets::faint(text))
}

fn empty_state(cx: &mut Context<VisualApp>) -> Div {
    div()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap_3()
        .h(px(320.))
        .child(widgets::heading("Укажите датасет"))
        .child(widgets::faint(
            "Можно выбрать data.yaml, каталог датасета или txt-список изображений",
        ))
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    widgets::button("Выбрать каталог", ButtonKind::Primary, true)
                        .id("empty-pick-viewer-directory")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.pick_viewer_dataset_directory(cx)
                        })),
                )
                .child(
                    widgets::button("Выбрать файл", ButtonKind::Ghost, true)
                        .id("empty-pick-viewer-file")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.pick_viewer_dataset_file(cx)
                        })),
                ),
        )
}

fn loading_state(app: &VisualApp) -> Div {
    let path = app
        .settings
        .viewer_dataset_path()
        .map(short_path)
        .unwrap_or_else(|| "—".into());
    div()
        .flex()
        .flex_col()
        .gap_2()
        .p_4()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(widgets::muted("Читаю изображения, разметку и маски…"))
        .child(widgets::faint(path))
}

fn failed_state(message: &str, cx: &mut Context<VisualApp>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_2()
        .p_4()
        .rounded(px(10.))
        .bg(theme::bad_soft())
        .border_1()
        .border_color(theme::bad())
        .child(
            div()
                .text_sm()
                .text_color(theme::bad())
                .child("Не удалось прочитать датасет"),
        )
        .child(widgets::faint(message.to_string()))
        .child(
            widgets::button("Повторить", ButtonKind::Ghost, true)
                .id("retry-viewer-dataset")
                .on_click(cx.listener(|this, _, _, cx| this.load_viewer_dataset(cx))),
        )
}
