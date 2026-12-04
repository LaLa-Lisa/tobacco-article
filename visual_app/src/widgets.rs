//! Небольшие переиспользуемые элементы интерфейса.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

use gpui::{
    Animation, AnimationExt, App, Bounds, Div, ElementId, FontWeight, MouseButton, ParentElement,
    Pixels, Rgba, SharedString, Stateful, Styled, Window, canvas, div, prelude::*, px, relative,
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

/// Обработчики ползунка: изменение доли во время движения и отпускание.
type ChangeHandler = Rc<dyn Fn(f32, &mut Window, &mut App)>;
type ReleaseHandler = Rc<dyn Fn(&mut Window, &mut App)>;

/// Горизонтальный ползунок: клик и перетаскивание меняют долю 0–1.
///
/// Элемент запоминает свои границы во время отрисовки, поэтому координата
/// указателя переводится в долю без внешних измерений.
pub fn slider(
    id: impl Into<ElementId>,
    fraction: f32,
    color: Rgba,
    on_change: impl Fn(f32, &mut Window, &mut App) + 'static,
    on_release: impl Fn(&mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let fraction = fraction.clamp(0.0, 1.0);
    let bounds: Rc<RefCell<Option<Bounds<Pixels>>>> = Rc::new(RefCell::new(None));
    let change: ChangeHandler = Rc::new(on_change);
    let release: ReleaseHandler = Rc::new(on_release);

    let slot = bounds.clone();
    let measure = canvas(
        move |bounds, _window, _cx| {
            *slot.borrow_mut() = Some(bounds);
        },
        |_bounds, _state, _window, _cx| {},
    )
    .absolute()
    .left(px(0.))
    .top(px(0.))
    .w_full()
    .h_full();

    let down = {
        let bounds = bounds.clone();
        let change = change.clone();
        move |event: &gpui::MouseDownEvent, window: &mut Window, cx: &mut App| {
            if let Some(fraction) = slider_fraction(event.position.x, &bounds) {
                change(fraction, window, cx);
            }
        }
    };
    let drag = {
        let bounds = bounds.clone();
        let change = change.clone();
        move |event: &gpui::MouseMoveEvent, window: &mut Window, cx: &mut App| {
            if event.pressed_button != Some(MouseButton::Left) {
                return;
            }
            if let Some(fraction) = slider_fraction(event.position.x, &bounds) {
                change(fraction, window, cx);
            }
        }
    };
    let up = {
        let release = release.clone();
        move |_event: &gpui::MouseUpEvent, window: &mut Window, cx: &mut App| {
            release(window, cx);
        }
    };

    div()
        .id(id)
        .relative()
        .w_full()
        .h(px(22.))
        .cursor_pointer()
        .on_mouse_down(MouseButton::Left, down)
        .on_mouse_move(drag)
        .on_mouse_up(MouseButton::Left, up)
        .child(measure)
        .child(
            div()
                .absolute()
                .left(px(0.))
                .top(px(9.))
                .w_full()
                .h(px(4.))
                .rounded(px(2.))
                .bg(theme::track()),
        )
        .child(
            div()
                .absolute()
                .left(px(0.))
                .top(px(9.))
                .w(relative(fraction))
                .h(px(4.))
                .rounded(px(2.))
                .bg(color),
        )
        .child(
            div()
                .absolute()
                .left(relative(fraction))
                .top(px(4.))
                .ml(px(-6.))
                .w(px(12.))
                .h(px(12.))
                .rounded(px(6.))
                .bg(color)
                .border_1()
                .border_color(theme::panel()),
        )
}

fn slider_fraction(x: Pixels, bounds: &Rc<RefCell<Option<Bounds<Pixels>>>>) -> Option<f32> {
    let bounds = (*bounds.borrow())?;
    let width = f32::from(bounds.size.width);
    if width <= 0.0 {
        return None;
    }
    let offset = f32::from(x) - f32::from(bounds.left());
    Some((offset / width).clamp(0.0, 1.0))
}
