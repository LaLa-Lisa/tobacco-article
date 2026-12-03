//! Страница «Модели»: список доступных детекторов с отметками выбора.

use gpui::{
    Context, Div, ParentElement, SharedString, Stateful, Styled, div, prelude::*, px,
};

use crate::app::VisualApp;
use crate::pages::{scroll_area, section_label};
use crate::state::{DiscoveryState, ModelInfo};
use crate::theme;
use crate::widgets::{self, ButtonKind};

pub fn models_page(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let page = div().flex().flex_col().flex_1().min_h_0().gap_3();

    let trainable: Vec<&ModelInfo> = app.models.iter().filter(|model| model.trainable).collect();
    let disabled: Vec<&ModelInfo> = app
        .models
        .iter()
        .filter(|model| !model.trainable)
        .collect();

    match &app.discovery {
        DiscoveryState::Loading => {
            return page.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(widgets::muted("Читаю реестр моделей через Python-мост…"))
                    .child(widgets::faint(app.python.display().to_string())),
            );
        }
        DiscoveryState::Failed(_) => {
            return page.child(widgets::faint(
                "Реестр недоступен: исправьте ошибку выше и повторите попытку.",
            ));
        }
        DiscoveryState::Ready(discovery) => {
            let dataset_hint = if discovery.dataset_exists {
                format!("датасет: {}", crate::state::short_path(&discovery.dataset))
            } else {
                "датасет не найден — укажите data.yaml на вкладке «Обучение»".to_string()
            };
            let mut container = page.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_4()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(widgets::button(
                                "Выбрать все",
                                ButtonKind::Ghost,
                                !trainable.is_empty(),
                            )
                            .id("select-all")
                            .when(!trainable.is_empty(), |element| {
                                element
                                    .on_click(cx.listener(|this, _, _, cx| this.select_all(cx)))
                            }))
                            .child(widgets::button(
                                "Снять выделение",
                                ButtonKind::Ghost,
                                !app.selected.is_empty(),
                            )
                            .id("select-none")
                            .when(!app.selected.is_empty(), |element| {
                                element
                                    .on_click(cx.listener(|this, _, _, cx| this.clear_selection(cx)))
                            }))
                            .child(
                                widgets::button("Обновить", ButtonKind::Ghost, !app.is_refreshing())
                                    .id("refresh-models")
                                    .when(!app.is_refreshing(), |element| {
                                        element.on_click(
                                            cx.listener(|this, _, _, cx| this.refresh_models(cx)),
                                        )
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .items_end()
                            .gap_1()
                            .child(widgets::faint(format!(
                                "выбрано {} из {}",
                                app.selected.len(),
                                trainable.len()
                            )))
                            .child(widgets::faint(dataset_hint)),
                    ),
            );

            let mut list = scroll_area("models-scroll")
                .child(section_label("Можно обучать", trainable.len()));
            for model in &trainable {
                list = list.child(model_row(app, model, cx));
            }
            if trainable.is_empty() {
                list = list.child(widgets::faint("В реестре нет моделей с поддержкой обучения."));
            }

            container = container.child(list);

            if !disabled.is_empty() {
                container = container.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .max_h(px(150.))
                        .pt_2()
                        .child(section_label(
                            "Недоступные и отключённые реализации",
                            disabled.len(),
                        ))
                        .child(disabled_list(&disabled)),
                );
            }
            container
        }
    }
}

fn model_row(app: &VisualApp, model: &ModelInfo, cx: &mut Context<VisualApp>) -> Stateful<Div> {
    let selected = app.selected.contains(&model.id);
    let id = model.id.clone();
    let row_id = format!("model-{}", model.id);

    let subtitle = match (&model.checkpoint, model.note.is_empty()) {
        (Some(checkpoint), true) => checkpoint.clone(),
        (Some(checkpoint), false) => format!("{checkpoint} · {}", model.note),
        (None, false) => model.note.clone(),
        (None, true) => "конкретный файл весов не задан".to_string(),
    };

    let base = div()
        .id(SharedString::from(row_id))
        .flex()
        .items_center()
        .gap_3()
        .px_3()
        .py_2()
        .rounded(px(8.))
        .border_1()
        .cursor_pointer()
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click(cx.listener(move |this, _, _, cx| this.toggle_select(&id, cx)));

    let base = if selected {
        base.bg(theme::selected()).border_color(theme::accent())
    } else {
        base.bg(theme::panel()).border_color(theme::border())
    };

    base.child(widgets::checkbox(selected))
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(
                            div()
                                .text_sm()
                                .text_color(theme::text())
                                .child(model.id.clone()),
                        )
                        .child(backend_chip(model))
                        .child(widgets::chip(
                            model.task_label(),
                            theme::violet(),
                            theme::accent_soft(),
                        )),
                )
                .child(widgets::faint(subtitle).truncate()),
        )
        .child(weights_marker(model))
}

fn backend_chip(model: &ModelInfo) -> Div {
    match model.backend.as_deref() {
        Some("ultralytics") => widgets::chip("ultralytics", theme::blue(), theme::blue_soft()),
        Some("rfdetr") => widgets::chip("rfdetr", theme::violet(), theme::accent_soft()),
        Some("mmdetection") => widgets::chip("mmdetection", theme::warn(), theme::warn_soft()),
        other => widgets::chip(
            other.unwrap_or("disabled").to_string(),
            theme::faint(),
            theme::panel_soft(),
        ),
    }
}

fn weights_marker(model: &ModelInfo) -> Div {
    let (color, text) = if model.trained {
        (theme::ok(), "обучена")
    } else if model.pretrained {
        (theme::blue(), "веса есть")
    } else {
        (theme::faint(), "весов нет")
    };
    div()
        .flex()
        .items_center()
        .gap_2()
        .child(widgets::dot(color))
        .child(widgets::faint(text))
}

fn disabled_list(models: &[&ModelInfo]) -> Stateful<Div> {
    let mut container = div()
        .id("disabled-models")
        .flex()
        .flex_col()
        .gap_1()
        .flex_1()
        .min_h_0()
        .overflow_y_scroll();
    for model in models {
        container = container.child(
            div()
                .flex()
                .items_center()
                .gap_3()
                .px_3()
                .py_1()
                .rounded(px(6.))
                .child(widgets::checkbox(false).opacity(0.35))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .w(px(150.))
                        .child(widgets::faint(model.id.clone())),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(widgets::faint(
                            model
                                .blocker()
                                .unwrap_or("реализация недоступна")
                                .to_string(),
                        ))
                        .truncate(),
                ),
        );
    }
    container
}
