//! Dataset review prototype.
//!
//! Page 1 is a feed of dataset photographs with the result of the selected
//! detection method and the reviewer's verdict. Page 2 edits the detection
//! methods that page 1 can apply.

mod app;
mod dataset;
mod edits;
mod export;
mod folder_picker;
mod i18n;
mod results;
mod theme;

use gpui::{
    App, AppContext as _, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, point,
    px, size,
};

fn main() {
    i18n::initialize();
    Application::new().run(|cx: &mut App| {
        // Use an explicit origin: on this machine GPUI 0.2 centers the window
        // using logical display coordinates, which pushes it past the right edge
        // of a 125%-scaled screen.
        let bounds = Bounds::new(point(px(40.0), px(40.0)), size(px(1180.0), px(820.0)));

        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(980.0), px(680.0))),
                titlebar: Some(TitlebarOptions {
                    title: Some(i18n::window_title().into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            |_, cx| cx.new(app::ReviewApp::new),
        )
        .expect("failed to open the dataset review window");

        cx.activate(true);
    });
}
