//! Minimal GPUI "hello world" window.
//!
//! Mirrors the upstream example from the `gpui` crate (examples/hello_world.rs),
//! with a window title and a bit of extra layout so it is easy to confirm that
//! the renderer actually draws text and shapes.

use gpui::{
    App, Application, Bounds, Context, SharedString, TitlebarOptions, Window, WindowBounds,
    WindowOptions, div, prelude::*, px, rgb, size,
};

struct HelloWorld {
    text: SharedString,
}

impl Render for HelloWorld {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .gap_3()
            .bg(rgb(0x1e1f22))
            .size_full()
            .justify_center()
            .items_center()
            .text_xl()
            .text_color(rgb(0xffffff))
            .child(format!("Hello, {}!", self.text))
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(0xa0a0a0))
                    .child("a window rendered by GPUI"),
            )
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(div().size_6().rounded_md().bg(gpui::red()))
                    .child(div().size_6().rounded_md().bg(gpui::green()))
                    .child(div().size_6().rounded_md().bg(gpui::blue()))
                    .child(div().size_6().rounded_md().bg(gpui::yellow())),
            )
    }
}

fn main() {
    Application::new().run(|cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(520.0), px(320.0)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("Hello, GPUI".into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            |_, cx| {
                cx.new(|_| HelloWorld {
                    text: "World".into(),
                })
            },
        )
        .expect("failed to open the hello world window");

        cx.activate(true);
    });
}
