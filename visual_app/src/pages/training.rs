//! Страница «Обучение»: настройки прогона и очередь выбранных моделей.

use gpui::{Context, Div, ParentElement, SharedString, Styled, div, px, prelude::*};

use crate::app::VisualApp;
use crate::bridge;
use crate::pages::{device_picker, empty_selection, job_row, queue_bar, scroll_area, warnings};
use crate::state::{Action, Page};
use crate::theme;
use crate::widgets::{self, ButtonKind};

pub fn training_page(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let models = app.selected_models();
    let semantic = models.iter().filter(|model| model.task == "semantic").count();
    let page = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .gap_3()
        .child(settings_bar(app, cx))
        .when(semantic > 0, |page| page.child(semantic_hint(semantic)));

    if models.is_empty() {
        return page.child(empty_selection(cx, Action::Train));
    }

    let mut container = page.child(queue_bar(app, Action::Train, cx));
    if let Some(discovery) = app.discovery_ref() {
        let alerts = bridge::environment_warnings(discovery, &app.settings);
        if !alerts.is_empty() {
            container = container.child(warnings(&alerts));
        }
    }

    let mut list = scroll_area("training-scroll");
    for model in models {
        list = list.child(job_row(app, Action::Train, model, cx));
    }
    container.child(list)
}

/// Пояснение к семантическим моделям: цель обучения — только табак.
fn semantic_hint(models: usize) -> Div {
    div()
        .flex()
        .items_center()
        .gap_2()
        .px_3()
        .py_2()
        .rounded(px(8.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(widgets::dot(theme::violet()))
        .child(
            div().flex_1().min_w_0().child(widgets::muted(format!(
                "Семантика ({models}): табак (1) по semantic_masks → класс 0, weed (2) → ignore"
            ))),
        )
}

fn settings_bar(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let dataset = app.settings.dataset_path().map(str::to_string);
    let dataset_label = match dataset.as_deref() {
        Some(path) => crate::state::short_path(path),
        None => "не выбран".into(),
    };

    div()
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
                .min_w(px(260.))
                .child(widgets::faint("Датасет (data.yaml)"))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(widgets::mono(dataset_label))
                        .child(
                            widgets::button("Выбрать…", ButtonKind::Ghost, true)
                                .id("pick-dataset")
                                .on_click(cx.listener(|this, _, _, cx| this.pick_dataset(cx))),
                        ),
                ),
        )
        .child(stepper(
            "Эпохи",
            app.settings.epochs.to_string(),
            "epochs-minus",
            "epochs-plus",
            cx.listener(|this, _, _, cx| this.bump_epochs(-1, cx)),
            cx.listener(|this, _, _, cx| this.bump_epochs(1, cx)),
            app.settings.epochs > 1,
            app.settings.epochs < 500,
        ))
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(widgets::faint("Размер"))
                .child(
                    widgets::button(
                        format!("{} px", app.settings.image_size),
                        ButtonKind::Ghost,
                        true,
                    )
                    .id("cycle-size")
                    .on_click(cx.listener(|this, _, _, cx| this.cycle_image_size(cx))),
                ),
        )
        .child(stepper(
            "Батч",
            app.settings.batch.to_string(),
            "batch-minus",
            "batch-plus",
            cx.listener(|this, _, _, cx| this.bump_batch(-1, cx)),
            cx.listener(|this, _, _, cx| this.bump_batch(1, cx)),
            app.settings.batch > 1,
            app.settings.batch < 64,
        ))
        .child(device_picker(app, Action::Train, cx))
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::faint("модели:"))
                .child(
                    widgets::faint(format!(
                        "{} — на вкладке «{}»",
                        app.selected.len(),
                        Page::Models.title()
                    )),
                ),
        )
}

#[allow(clippy::too_many_arguments)]
fn stepper(
    title: &'static str,
    value: String,
    minus_id: &'static str,
    plus_id: &'static str,
    minus: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
    plus: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
    minus_enabled: bool,
    plus_enabled: bool,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(widgets::faint(title))
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    widgets::stepper_button("−", minus_enabled)
                        .id(SharedString::from(minus_id))
                        .when(minus_enabled, |element| element.on_click(minus)),
                )
                .child(
                    div()
                        .min_w(px(28.))
                        .text_sm()
                        .text_color(theme::text())
                        .text_center()
                        .child(value),
                )
                .child(
                    widgets::stepper_button("+", plus_enabled)
                        .id(SharedString::from(plus_id))
                        .when(plus_enabled, |element| element.on_click(plus)),
                ),
        )
}
