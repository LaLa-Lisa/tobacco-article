#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod bridge;
mod charts;
mod dataset;
mod figures;
mod logging;
mod pages;
mod pipeline;
mod state;
mod theme;
mod widgets;

use gpui::{
    App, Application, Bounds, TitlebarOptions, WindowBounds, WindowOptions, prelude::*, px, size,
};

use crate::app::VisualApp;
use crate::logging::log_info;

/// Точка входа: одно окно с четырьмя страницами исследования.
fn main() {
    // Лог поднимается до окна: ошибки обнаружения окружения и паники при
    // создании интерфейса должны попасть в файл, а не только в терминал.
    logging::init();
    logging::install_panic_hook();
    log_info!(
        "app",
        "запуск visual_app {} · {} {} · каталог {}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        bridge::app_dir().display()
    );
    match logging::session_path() {
        Some(path) => log_info!("app", "сессионный лог: {}", path.display()),
        None => log_info!(
            "app",
            "логирование выключено ({}=off) или каталог недоступен",
            logging::LEVEL_ENV
        ),
    }

    Application::new().run(|cx: &mut App| {
        // Quit the process once the last window has been closed.
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                log_info!("app", "последнее окно закрыто, выход");
                cx.quit();
            }
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(1180.0), px(780.0)), cx);

        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(900.0), px(560.0))),
                titlebar: Some(TitlebarOptions {
                    title: Some("visual_app — исследование детекторов".into()),
                    ..Default::default()
                }),
                app_id: Some("visual_app".to_string()),
                ..Default::default()
            },
            |_window, cx| cx.new(|cx| VisualApp::new(cx)),
        )
        .expect("failed to open the main window");

        cx.activate(true);
    });
}
