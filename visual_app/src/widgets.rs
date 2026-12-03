//! Небольшие переиспользуемые элементы интерфейса.

use std::time::Duration;

use gpui::{
    Animation, AnimationExt, Div, ElementId, FontWeight, ParentElement, SharedString, Styled, div,
    prelude::*, px, relative,
};

use crate::theme;

pub fn heading(text: impl Into<SharedString>) -> Div {
    div()
        .child(text.into())
        .text_lg()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme::text())
}

pub fn muted(text: impl Into<SharedString>) -> Div {
    div().child(text.into()).text_sm().text_color(theme::muted())
}

pub fn faint(text: impl Into<SharedString>) -> Div {
    div().child(text.into()).text_xs().text_color(theme::faint())
}

pub fn mono(text: impl Into<SharedString>) -> Div {
    div()
        .child(text.into())
        .text_xs()
        .text_color(theme::muted())
        .truncate()
}

/// Цветная плашка с короткой подписью.
pub fn chip(text: impl Into<SharedString>, fg: gpui::Rgba, bg: gpui::Rgba) -> Div {
    div()
        .flex()
        .items_center()
        .h(px(20.))
        .px_2()
        .rounded(px(6.))
        .bg(bg)
        .text_color(fg)
        .text_xs()
        .whitespace_nowrap()
        .child(text.into())
}

pub fn dot(color: gpui::Rgba) -> Div {
    div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(color)
}

pub fn checkbox(checked: bool) -> Div {
    let base = div()
        .flex()
        .items_center()
        .justify_center()
        .w(px(18.))
        .h(px(18.))
        .rounded(px(5.))
        .border_1()
        .flex_none();
    if checked {
        base.bg(theme::accent())
            .border_color(theme::accent())
            .text_color(gpui::rgb(0xffffff))
            .text_xs()
            .child("✓")
    } else {
        base.border_color(theme::border()).bg(theme::panel_soft())
    }
}

/// Полоса прогресса; при неизвестной доле двигается бегущий сегмент.
pub fn progress_bar(
    fraction: f32,
    indeterminate: bool,
    color: gpui::Rgba,
    id: impl Into<ElementId>,
) -> Div {
    let track = div()
        .w_full()
        .h(px(6.))
        .rounded(px(3.))
        .bg(theme::track())
        .overflow_hidden()
        .relative();
    if indeterminate {
        let animation = Animation::new(Duration::from_millis(1300)).repeat();
        track.child(
            div()
                .h_full()
                .w(relative(0.24))
                .rounded(px(3.))
                .bg(color)
                .with_animation(id, animation, |element, delta| {
                    element.ml(relative(0.76 * delta))
                }),
        )
    } else {
        let filled = fraction.clamp(0.0, 1.0);
        track
            .child(div().h_full().w(relative(filled)).rounded(px(3.)).bg(color))
    }
}

/// Кнопка без обработчика: его добавляет вызывающая страница через `.on_click`.
pub fn button(text: impl Into<SharedString>, kind: ButtonKind, enabled: bool) -> Div {
    let (background, foreground, border) = match kind {
        ButtonKind::Primary => (theme::accent_soft(), theme::accent(), theme::accent()),
        ButtonKind::Ghost => (theme::panel_soft(), theme::text(), theme::border()),
        ButtonKind::Danger => (theme::bad_soft(), theme::bad(), theme::bad()),
    };
    let base = div()
        .flex()
        .items_center()
        .justify_center()
        .h(px(28.))
        .px_3()
        .rounded(px(7.))
        .border_1()
        .border_color(border)
        .bg(background)
        .text_color(foreground)
        .text_xs()
        .whitespace_nowrap()
        .child(text.into());
    if enabled {
        base.cursor_pointer()
            .hover(|style| style.bg(theme::panel_hi()))
    } else {
        base.opacity(0.45)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ButtonKind {
    Primary,
    Ghost,
    Danger,
}

/// Небольшая кнопка-шаг для числовых настроек.
pub fn stepper_button(text: impl Into<SharedString>, enabled: bool) -> Div {
    let base = div()
        .flex()
        .items_center()
        .justify_center()
        .w(px(22.))
        .h(px(22.))
        .rounded(px(5.))
        .border_1()
        .border_color(theme::border())
        .text_color(theme::muted())
        .text_xs()
        .bg(theme::panel_soft())
        .child(text.into());
    if enabled {
        base.cursor_pointer()
            .hover(|style| style.bg(theme::panel_hi()).text_color(theme::text()))
    } else {
        base.opacity(0.4)
    }
}
