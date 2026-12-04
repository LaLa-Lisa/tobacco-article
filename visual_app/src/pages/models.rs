//! Страница «Модели»: компактные карточки доступных детекторов с отметками
//! выбора, метрикой последнего обучения и сохранённым замером FPS.

use gpui::{
    Context, Div, ParentElement, SharedString, Stateful, Styled, div, px, prelude::*,
};

use crate::app::VisualApp;
use crate::pages::{scroll_area, section_label};
use crate::state::{DiscoveryState, ModelInfo};
use crate::theme;
use crate::widgets::{self, ButtonKind};

/// Минимальное число карточек в строке; на широком окне их становится больше.
const MIN_COLUMNS: usize = 3;
const MAX_COLUMNS: usize = 6;
const TARGET_CARD_WIDTH: f32 = 300.0;
/// Отступы страницы по горизонтали (px_6 с обеих сторон и место под ползунок).
const CONTENT_PADDING: f32 = 56.0;

pub fn models_page(app: &VisualApp, viewport_width: f32, cx: &mut Context<VisualApp>) -> Div {
    let page = div().flex().flex_col().flex_1().min_h_0().gap_3();
    let columns = grid_columns(viewport_width);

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

            let mut grid = div().grid().grid_cols(columns as u16).gap_2().w_full();
            for model in &trainable {
                grid = grid.child(model_card(app, model, cx));
            }
            let mut list = scroll_area("models-scroll")
                .child(section_label("Можно обучать", trainable.len()))
                .child(grid);
            if trainable.is_empty() {
                list = list.child(widgets::faint("В реестре нет моделей с поддержкой обучения."));
            }

            container = container.child(list);

            if !disabled.is_empty() {
                let mut disabled_grid = div().grid().grid_cols(columns as u16).gap_1().w_full();
                for model in &disabled {
                    disabled_grid = disabled_grid.child(disabled_card(model, cx));
                }
                container = container.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .max_h(px(170.))
                        .min_h_0()
                        .pt_2()
                        .child(section_label(
                            "Недоступные и отключённые реализации",
                            disabled.len(),
                        ))
                        .child(
                            div()
                                .id("disabled-models")
                                .flex_1()
                                .min_h_0()
                                .overflow_y_scroll()
                                .child(disabled_grid),
                        ),
                );
            }
            container
        }
    }
}

/// Число колонок по ширине окна: не меньше трёх, обычно 3–4 на одном экране.
fn grid_columns(viewport_width: f32) -> usize {
    let usable = (viewport_width - CONTENT_PADDING).max(0.0);
    ((usable / TARGET_CARD_WIDTH) as usize).clamp(MIN_COLUMNS, MAX_COLUMNS)
}

fn model_card(app: &VisualApp, model: &ModelInfo, cx: &mut Context<VisualApp>) -> Stateful<Div> {
    let selected = app.selected.contains(&model.id);
    let id = model.id.clone();
    let row_id = format!("model-{}", model.id);

    let base = div()
        .id(SharedString::from(row_id))
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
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

    let mut card = base
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::checkbox(selected))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_sm()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(theme::text())
                        .truncate()
                        .child(model.id.clone()),
                ),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .flex_wrap()
                .child(backend_chip(model))
                .child(widgets::chip(
                    model.task_label(),
                    theme::violet(),
                    theme::accent_soft(),
                ))
                .child(weights_marker(model)),
        );

    // Строка метрик есть у всех карточек: пустое место сохраняет одинаковую
    // высоту и положение кнопки «Просмотр» в соседних карточках.
    card = card.child(stats_row(model).unwrap_or_else(|| div().h(px(20.))));
    card.child(
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(div().flex_1())
            .child(inspect_button(&model.id, cx)),
    )
}

/// Кнопка открытия страницы модели; клик не должен переключать выбор карточки.
fn inspect_button(model_id: &str, cx: &mut Context<VisualApp>) -> Stateful<Div> {
    let target = model_id.to_string();
    widgets::button("Просмотр", ButtonKind::Ghost, true)
        .id(SharedString::from(format!("inspect-{model_id}")))
        .on_click(cx.listener(move |this, _, _, cx| {
            cx.stop_propagation();
            this.open_model_detail(&target, cx);
        }))
}

/// Одна метрика обучения и последний FPS — без лишних чисел на карточке.
fn stats_row(model: &ModelInfo) -> Option<Div> {
    if model.metric.is_none() && model.fps.is_none() {
        // Обученная модель без манифеста запуска: объясняем, почему метрики
        // нет, вместо пустого места.
        return model.trained.then(|| {
            div().flex().items_center().gap_1().child(widgets::chip(
                "метрика не найдена",
                theme::faint(),
                theme::panel_soft(),
            ))
        });
    }
    let mut row = div().flex().items_center().gap_1().flex_wrap();
    if let Some(metric) = &model.metric {
        row = row.child(widgets::chip(
            metric.label(),
            theme::ok(),
            theme::panel_soft(),
        ));
    }
    if let Some(fps) = &model.fps {
        row = row.child(widgets::chip(
            fps.label(),
            theme::blue(),
            theme::blue_soft(),
        ));
    }
    Some(row)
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
        .gap_1()
        .child(widgets::dot(color))
        .child(widgets::faint(text))
}

/// Компактная строка отключённой реализации: идентификатор и причина.
fn disabled_card(model: &ModelInfo, cx: &mut Context<VisualApp>) -> Div {
    div()
        .flex()
        .items_center()
        .gap_2()
        .px_2()
        .py_1()
        .rounded(px(6.))
        .bg(theme::panel_soft())
        .border_1()
        .border_color(theme::border())
        .child(widgets::checkbox(false).opacity(0.35))
        .child(
            div()
                .w(px(96.))
                .flex_none()
                .min_w_0()
                .child(widgets::faint(model.id.clone()))
                .truncate(),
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
        )
        .child(inspect_button(&model.id, cx))
}
