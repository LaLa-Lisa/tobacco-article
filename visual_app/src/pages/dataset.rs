//! Страница «Датасет»: выбор пути, разбиения, список кадров и предпросмотр
//! с переключателями боксов и масок.

use gpui::{
    AnyElement, Context, Div, ObjectFit, ParentElement, SharedString, Stateful, Styled,
    WeakEntity, div, img, prelude::*, px, uniform_list,
};

use crate::app::VisualApp;
use crate::dataset::{
    DatasetData, DatasetImage, LoadState, PreviewState, SplitData, TOBACCO_RGB, WEED_RGB,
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
            page.child(body(app, cx))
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

fn splits_block(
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
    let mask_legend = app.browser.show_masks
        && app
            .browser
            .current_image()
            .map(|image| image.mask.is_some())
            .unwrap_or(false);
    div()
        .flex()
        .items_center()
        .gap_2()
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
        ))
        .when(mask_legend, |element| {
            element
                .child(widgets::dot(gpui::rgb(rgb(TOBACCO_RGB))))
                .child(widgets::faint("1"))
                .child(widgets::dot(gpui::rgb(rgb(WEED_RGB))))
                .child(widgets::faint("2"))
        })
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

fn body(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    div()
        .flex()
        .flex_1()
        .min_h_0()
        .gap_3()
        .child(image_list(app, cx))
        .child(preview_pane(app, cx))
}

fn image_list(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let Some(split) = app.browser.split() else {
        return div()
            .w(px(310.))
            .flex_none()
            .flex()
            .items_center()
            .justify_center()
            .child(widgets::faint("Выберите выборку"));
    };
    let images = split.images.clone();
    let count = images.len();
    let selected = app.browser.selected;
    let entity = cx.entity().downgrade();

    let list = uniform_list(
        SharedString::from(format!("dataset-image-list-{}", app.browser.split)),
        count,
        move |range, _window, _cx| {
            range
                .map(|index| image_row(&images, index, selected, &entity))
                .collect()
        },
    )
    .flex_1()
    .min_h_0();

    div()
        .w(px(310.))
        .flex_none()
        .flex()
        .flex_col()
        .gap_2()
        .p_2()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .px_1()
                .child(widgets::muted(format!("Изображения · {count}")))
                .child(widgets::faint("объектов")),
        )
        .child(list)
}

fn image_row(
    images: &[DatasetImage],
    index: usize,
    selected: usize,
    entity: &WeakEntity<VisualApp>,
) -> AnyElement {
    let item = &images[index];
    let active = index == selected;
    let mut row = div()
        .id(SharedString::from(format!("dataset-image-{index}")))
        .flex()
        .items_center()
        .gap_2()
        .h(px(32.))
        .w_full()
        .px_2()
        .rounded(px(6.))
        .cursor_pointer()
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click({
            let entity = entity.clone();
            move |_, _, cx| {
                let _ = entity.update(cx, |this, cx| this.select_dataset_image(index, cx));
            }
        })
        .child(
            div()
                .w(px(28.))
                .flex_none()
                .child(widgets::faint(format!("{:04}", index + 1))),
        )
        .child(
            div().flex_1().min_w_0().child(
                div()
                    .text_xs()
                    .text_color(theme::text())
                    .truncate()
                    .child(item.name()),
            ),
        )
        .child(widgets::faint(format!("{}", item.annotations())))
        .when(item.mask.is_some(), |element| {
            element.child(widgets::dot(theme::ok()))
        });
    if active {
        row = row.bg(theme::selected());
    }
    row.into_any_element()
}

fn preview_pane(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let Some(split) = app.browser.split() else {
        return div()
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .rounded(px(10.))
            .bg(theme::panel())
            .border_1()
            .border_color(theme::border())
            .child(widgets::faint("Нет выбранной выборки"));
    };
    let total = split.count();
    let Some(item) = split.images.get(app.browser.selected.min(total.saturating_sub(1))) else {
        return div()
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .rounded(px(10.))
            .bg(theme::panel())
            .border_1()
            .border_color(theme::border())
            .child(widgets::faint("В выборке нет изображений"));
    };
    let index = app.browser.selected.min(total.saturating_sub(1));

    let header = div()
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .text_sm()
                        .text_color(theme::text())
                        .truncate()
                        .child(item.name()),
                )
                .child(widgets::mono(item.image.display().to_string())),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::faint(format!("{} / {}", index + 1, total)))
                .child(
                    widgets::button("←", ButtonKind::Ghost, index > 0)
                        .id("dataset-prev")
                        .when(index > 0, |element| {
                            element.on_click(
                                cx.listener(|this, _, _, cx| this.step_dataset_image(-1, cx)),
                            )
                        }),
                )
                .child(
                    widgets::button("→", ButtonKind::Ghost, index + 1 < total)
                        .id("dataset-next")
                        .when(index + 1 < total, |element| {
                            element.on_click(
                                cx.listener(|this, _, _, cx| this.step_dataset_image(1, cx)),
                            )
                        }),
                ),
        );

    let body = div()
        .flex_1()
        .min_h_0()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(8.))
        .bg(theme::bg())
        .border_1()
        .border_color(theme::border())
        .overflow_hidden();
    let body = match &app.browser.preview {
        PreviewState::Empty => body.child(widgets::faint("Кадр не выбран")),
        PreviewState::Loading(_) => body.child(widgets::muted("Готовлю предпросмотр…")),
        PreviewState::Failed(message) => body.child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap_2()
                .px_4()
                .child(widgets::muted("Не удалось показать кадр"))
                .child(widgets::faint(message.clone())),
        ),
        PreviewState::Ready { image, .. } => body.child(
            img(image.clone())
                .object_fit(ObjectFit::Contain)
                .w_full()
                .h_full(),
        ),
    };

    let size = app
        .browser
        .preview_ready()
        .map(|(_, width, height)| format!("{width}×{height} px"));
    let mask = if item.mask.is_some() {
        "маска: есть"
    } else {
        "маска: нет"
    };
    let meta = div()
        .flex()
        .items_center()
        .gap_3()
        .flex_wrap()
        .child(widgets::faint(format!(
            "боксов {} · полигонов {}",
            item.boxes, item.polygons
        )))
        .child(widgets::faint(mask))
        .when_some(size, |element, size| element.child(widgets::faint(size)))
        .when_some(item.mask.as_ref(), |element, path| {
            element.child(widgets::faint(short_path(&path.display().to_string())))
        });

    div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(header)
        .child(body)
        .child(meta)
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
