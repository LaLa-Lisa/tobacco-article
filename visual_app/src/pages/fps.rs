//! Страница «Замер FPS»: настройки измерения и очередь выбранных моделей.

use gpui::{Context, Div, ParentElement, SharedString, Styled, div, px, prelude::*};

use crate::app::VisualApp;
use crate::bridge;
use crate::pages::{empty_selection, job_row, scroll_area, warnings};
use crate::state::{Action, Page};
use crate::theme;
use crate::widgets::{self, ButtonKind};

pub fn fps_page(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let page = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .gap_3()
        .child(settings_bar(app, cx));

    let models = app.selected_models();
    if models.is_empty() {
        return page.child(empty_selection(cx, Action::Fps));
    }

    let mut container = page;
    let alerts = bridge::fps_warnings(&app.settings);
    if !alerts.is_empty() {
        container = container.child(warnings(&alerts));
    }

    let mut list = scroll_area("fps-scroll");
    for model in models {
        list = list.child(job_row(app, Action::Fps, model, cx));
    }
    container.child(list)
}

fn settings_bar(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let images = app.settings.images_path().map(str::to_string);
    let images_label = match images.as_deref() {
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
                .child(widgets::faint("Изображения: каталог, список или файл"))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(widgets::mono(images_label))
                        .child(
                            widgets::button("Выбрать…", ButtonKind::Ghost, true)
                                .id("pick-images")
                                .on_click(cx.listener(|this, _, _, cx| this.pick_images(cx))),
                        ),
                ),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(widgets::faint("Длительность"))
                .child(
                    widgets::button(
                        format!("{} с", app.settings.fps_duration),
                        ButtonKind::Ghost,
                        true,
                    )
                    .id("cycle-duration")
                    .on_click(cx.listener(|this, _, _, cx| this.cycle_duration(cx))),
                ),
        )
        .child(stepper(
            "Прогрев",
            app.settings.fps_warmup.to_string(),
            cx.listener(|this, _, _, cx| this.bump_warmup(-1, cx)),
            cx.listener(|this, _, _, cx| this.bump_warmup(1, cx)),
            app.settings.fps_warmup > 1,
            app.settings.fps_warmup < 500,
        ))
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(widgets::faint("Устройство"))
                .child(
                    widgets::chip(
                        app.settings.fps_device.clone(),
                        theme::accent(),
                        theme::accent_soft(),
                    )
                    .id("fps-device")
                    .cursor_pointer()
                    .hover(|style| style.bg(theme::panel_hi()))
                    .on_click(cx.listener(|this, _, _, cx| this.cycle_device(Action::Fps, cx))),
                ),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::faint("модели:"))
                .child(widgets::faint(format!(
                    "{} — на вкладке «{}»",
                    app.selected.len(),
                    Page::Models.title()
                ))),
        )
}

fn stepper(
    title: &'static str,
    value: String,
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
                        .id(SharedString::from("warmup-minus"))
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
                        .id(SharedString::from("warmup-plus"))
                        .when(plus_enabled, |element| element.on_click(plus)),
                ),
        )
}
