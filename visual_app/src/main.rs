#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use gpui::{
    App, Application, Bounds, Context, IntoElement, Render, TitlebarOptions, Window, WindowBounds,
    WindowOptions, div, prelude::*, px, rgb, size,
};

/// Root view of the application.
///
/// It is intentionally empty for now: a single full-window surface that
/// later screens of the app will be built on top of.
struct VisualApp;

impl Render for VisualApp {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().size_full().bg(rgb(0x101014))
    }
}

fn main() {
    Application::new().run(|cx: &mut App| {
        // Quit the process once the last window has been closed.
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(960.0), px(640.0)), cx);

        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(480.0), px(320.0))),
                titlebar: Some(TitlebarOptions {
                    title: Some("visual_app".into()),
                    ..Default::default()
                }),
                app_id: Some("visual_app".to_string()),
                ..Default::default()
            },
            |_window, cx| cx.new(|_| VisualApp),
        )
        .expect("failed to open the main window");

        cx.activate(true);
    });
}
