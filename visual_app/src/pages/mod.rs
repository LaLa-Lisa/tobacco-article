//! Страницы приложения и общие для них элементы строки задачи.

pub mod charts;
pub mod dataset;
pub mod fps;
pub mod model_detail;
pub mod models;
pub mod pipeline;
pub mod training;

pub use charts::charts_page;
pub use dataset::dataset_page;
pub use fps::fps_page;
pub use model_detail::model_detail_page;
pub use models::models_page;
pub use pipeline::pipeline_page;
pub use training::training_page;

use gpui::{
    Context, Div, ParentElement, SharedString, Stateful, Styled, div, prelude::*, px,
};
use serde_json::Value;

use crate::app::{VisualApp, metric};
use crate::state::{Action, DeviceState, JobState, ModelInfo, Page, Phase};
use crate::theme;
use crate::widgets::{self, ButtonKind};
use std::path::Path;

pub fn scroll_area(id: &str) -> Stateful<Div> {
    div()
        .id(SharedString::from(id.to_string()))
        .flex()
        .flex_col()
        .gap_2()
        .flex_1()
        .min_h_0()
        .pr_2()
        .overflow_y_scroll()
}

pub fn section_label(text: impl Into<SharedString>, count: usize) -> Div {
    div()
        .flex()
        .items_center()
        .gap_2()
        .pt_1()
        .pb_1()
        .child(widgets::muted(text.into()))
        .child(widgets::faint(format!("{count}")))
}

pub fn warnings(items: &[String]) -> Div {
    let mut container = div().flex().flex_col().gap_1();
    for item in items {
        container = container.child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(theme::warn()))
                .child(div().flex_1().min_w_0().child(widgets::faint(item.clone()))),
        );
    }
    container
}

/// Выбор устройства из списка, который перечисляет мост отдельной командой.
pub fn device_picker(app: &VisualApp, action: Action, cx: &mut Context<VisualApp>) -> Div {
    device_picker_inner(app, action, None, cx)
}

/// Выбор устройства инференса для одной модели: свой выбор у каждой модели.
pub fn model_device_picker(
    app: &VisualApp,
    model_id: &str,
    cx: &mut Context<VisualApp>,
) -> Div {
    device_picker_inner(app, Action::Predict, Some(model_id.to_string()), cx)
}

fn device_picker_inner(
    app: &VisualApp,
    action: Action,
    model_id: Option<String>,
    cx: &mut Context<VisualApp>,
) -> Div {
    let current = match model_id.as_deref() {
        Some(model_id) if action == Action::Predict => app
            .settings
            .predict_device_for(Some(model_id))
            .to_string(),
        _ => app.settings.device(action).to_string(),
    };
    let mut options: Vec<(String, String, u8)> = Vec::new();
    let mut note: Option<String> = None;
    match &app.devices {
        DeviceState::Loading => note = Some("поиск доступных устройств…".into()),
        DeviceState::Failed(message) => note = Some(message.clone()),
        DeviceState::Ready(catalog) => {
            for device in &catalog.devices {
                options.push((device.id.clone(), device.label(), device.rank()));
            }
            // Самое производительное — первым: именно оно выбирается по умолчанию.
            options.sort_by(|left, right| right.2.cmp(&left.2));
            if let Some(error) = catalog.error.as_deref() {
                note = Some(error.to_string());
            } else if !catalog.cuda {
                note = Some(if catalog.devices.iter().any(|device| device.rank() > 0) {
                    "CUDA недоступна — доступен ускоритель".into()
                } else {
                    "CUDA недоступна — доступен только CPU".into()
                });
            }
        }
    }
    if !current.is_empty() && !options.iter().any(|(id, _, _)| id == &current) {
        options.insert(
            0,
            (current.clone(), format!("{current} · недоступно"), u8::MAX),
        );
    }

    let mut row = div().flex().items_center().gap_1().flex_wrap();
    for (id, label, _) in options {
        let active = id == current;
        let target = id.clone();
        let model = model_id.clone();
        row = row.child(
            div()
                .id(SharedString::from(format!(
                    "device-{}-{}-{}",
                    action.key(),
                    model_id.as_deref().unwrap_or("all"),
                    id
                )))
                .flex()
                .items_center()
                .gap_2()
                .h(px(26.))
                .px_2()
                .rounded(px(6.))
                .border_1()
                .text_xs()
                .cursor_pointer()
                .bg(if active {
                    theme::accent_soft()
                } else {
                    theme::panel_soft()
                })
                .text_color(if active {
                    theme::accent()
                } else {
                    theme::muted()
                })
                .border_color(if active {
                    theme::accent()
                } else {
                    theme::border()
                })
                .hover(|style| style.bg(theme::panel_hi()))
                .on_click(cx.listener(move |this, _, _, cx| match (&model, action) {
                    (Some(model), Action::Predict) => {
                        this.select_model_device(model, target.clone(), cx)
                    }
                    _ => this.select_device(action, target.clone(), cx),
                }))
                .child(widgets::checkbox(active))
                .child(label),
        );
    }

    let mut block = div()
        .flex()
        .flex_col()
        .gap_1()
        .child(widgets::faint(if model_id.is_some() {
            "Устройство инференса этой модели"
        } else {
            "Устройство"
        }))
        .child(row);
    if let Some(note) = note {
        let mut line = div()
            .flex()
            .items_center()
            .gap_2()
            .child(widgets::faint(note).truncate());
        if matches!(app.devices, DeviceState::Failed(_)) {
            line = line.child(
                widgets::button("Повторить", ButtonKind::Ghost, true)
                    .id(SharedString::from(format!("refresh-devices-{}", action.key())))
                    .on_click(cx.listener(|this, _, _, cx| this.refresh_devices(cx))),
            );
        }
        block = block.child(line);
    }
    block
}

/// Пакетные кнопки и состояние очереди: задачи выполняются строго по одной.
pub fn queue_bar(app: &VisualApp, action: Action, cx: &mut Context<VisualApp>) -> Div {
    let selected = app.selected_models();
    let pending = selected
        .iter()
        .filter(|model| match action {
            Action::Train => !model.trained,
            Action::Fps => model.predictable && model.fps.is_none(),
            Action::Predict => false,
        })
        .count();
    let source_ready = app.discovery_ref().is_some()
        && match action {
            Action::Train => app
                .settings
                .dataset_path()
                .map(|path| Path::new(path).is_file())
                .unwrap_or(false),
            Action::Fps => app
                .settings
                .images_path()
                .map(|path| Path::new(path).exists())
                .unwrap_or(false),
            Action::Predict => false,
        };
    let all_enabled = source_ready && !selected.is_empty();
    let pending_enabled = source_ready && pending > 0;
    let stop_enabled = app.active_count(action) > 0;
    let busy = app.is_system_busy();

    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        .flex_wrap()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel_soft())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .flex_wrap()
                .child(
                    widgets::button(action.batch_label(), ButtonKind::Primary, all_enabled)
                        .id(SharedString::from(format!(
                            "batch-{}-all",
                            action.key()
                        )))
                        .when(all_enabled, |element| {
                            element.on_click(cx.listener(move |this, _, _, cx| {
                                this.start_batch(action, false, cx)
                            }))
                        }),
                )
                .child(
                    widgets::button(action.pending_label(), ButtonKind::Ghost, pending_enabled)
                        .id(SharedString::from(format!(
                            "batch-{}-pending",
                            action.key()
                        )))
                        .when(pending_enabled, |element| {
                            element.on_click(cx.listener(move |this, _, _, cx| {
                                this.start_batch(action, true, cx)
                            }))
                        }),
                )
                .child(
                    widgets::button("Остановить очередь", ButtonKind::Danger, stop_enabled)
                        .id(SharedString::from(format!("stop-queue-{}", action.key())))
                        .when(stop_enabled, |element| {
                            element.on_click(cx.listener(move |this, _, _, cx| {
                                this.stop_queue(action, cx)
                            }))
                        }),
                ),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(if busy {
                    theme::accent()
                } else {
                    theme::faint()
                }))
                .child(widgets::faint(app.queue_summary())),
        )
}

pub fn empty_selection(cx: &mut Context<VisualApp>, action: Action) -> Div {
    let title = match action {
        Action::Train => "Нет моделей для обучения",
        Action::Fps => "Нет моделей для замера",
        Action::Predict => "Нет модели для инференса",
    };
    div()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap_3()
        .h(px(260.))
        .child(widgets::heading(title))
        .child(widgets::faint(
            "Отметьте модели на вкладке «Модели», затем вернитесь сюда",
        ))
        .child(
            widgets::button("Перейти к выбору", ButtonKind::Primary, true)
                .id(SharedString::from(format!(
                    "goto-models-{}",
                    action.key()
                )))
                .on_click(
                    cx.listener(|this, _, _, cx| this.set_page(Page::Models, cx)),
                ),
        )
}

/// Строка выбранной модели с кнопкой запуска и полосой прогресса.
pub fn job_row(
    app: &VisualApp,
    action: Action,
    model: &ModelInfo,
    cx: &mut Context<VisualApp>,
) -> Div {
    let job: Option<&JobState> = app.job(action, &model.id);
    let phase = job.map(|job| job.phase).unwrap_or(Phase::Idle);
    let fraction = job.map(|job| job.fraction).unwrap_or(0.0);
    let indeterminate = job.map(|job| job.indeterminate).unwrap_or(false);
    let stage = job.map(|job| job.stage.clone()).unwrap_or_default();
    let detail = job.map(|job| job.detail.clone()).unwrap_or_default();
    let error = job.and_then(|job| job.error.clone());
    let result = job.and_then(|job| job.result.clone());
    let log = job.map(|job| job.log.clone()).unwrap_or_default();
    let journal = job.and_then(|job| job.journal_path().map(Path::to_path_buf));
    let elapsed = job.map(JobState::elapsed_label).unwrap_or_default();
    let eta = job.and_then(JobState::eta_label);
    let active = phase.is_active();
    // Пока идёт любая задача (обучение, замер или инференс), остальные строки
    // заблокированы: одновременно ничего не запускается, иначе замер FPS
    // искажается. Пакетные кнопки ставят модели в очередь, а не запускают разом.
    let busy_elsewhere = !active && app.is_system_busy();
    let blocking_label = app.active_label();

    let color = match phase {
        Phase::Running | Phase::Queued => theme::accent(),
        Phase::Done => theme::ok(),
        Phase::Failed => theme::bad(),
        Phase::Stopped => theme::warn(),
        Phase::Idle => theme::track(),
    };

    let percentage = job.map(JobState::percent_label).unwrap_or_default();
    let mut caption_parts: Vec<String> = Vec::new();
    if active || phase == Phase::Done {
        caption_parts.push(percentage);
    }
    if !elapsed.is_empty() {
        caption_parts.push(if active {
            format!("прошло {elapsed}")
        } else {
            elapsed.clone()
        });
    }
    if let Some(eta) = eta {
        caption_parts.push(format!("осталось ≈ {eta}"));
    }
    let caption = caption_parts.join(" · ");
    let status_color = if busy_elsewhere {
        theme::warn()
    } else {
        match phase {
            Phase::Failed => theme::bad(),
            Phase::Done => theme::ok(),
            Phase::Stopped => theme::warn(),
            Phase::Running | Phase::Queued => theme::accent(),
            Phase::Idle => theme::faint(),
        }
    };
    let status_text = if busy_elsewhere {
        match blocking_label.as_deref() {
            Some(label) => format!("заблокировано: идёт {label}"),
            None => "ждёт очереди".to_string(),
        }
    } else {
        match (phase, action) {
            (Phase::Idle, Action::Train) => "готова к обучению".to_string(),
            (Phase::Idle, Action::Fps) => "готова к замеру".to_string(),
            (Phase::Idle, Action::Predict) => "готова к инференсу".to_string(),
            (Phase::Queued, _) => match app.queue_position(action, &model.id) {
                Some(position) => format!("в очереди · {position}-й"),
                None => "в очереди".to_string(),
            },
            (_, _) => job.map(JobState::status_label).unwrap_or_default(),
        }
    };

    let ready = app.discovery_ref().is_some()
        && match action {
            Action::Train => app
                .settings
                .dataset_path()
                .map(|path| std::path::Path::new(path).is_file())
                .unwrap_or(false),
            Action::Fps => app
                .settings
                .images_path()
                .map(|path| std::path::Path::new(path).exists())
                .unwrap_or(false),
            Action::Predict => app
                .settings
                .inference_image_path()
                .map(|path| std::path::Path::new(path).is_file())
                .unwrap_or(false),
        };

    let (button_label, kind, enabled) = if active {
        ("Остановить".to_string(), ButtonKind::Danger, true)
    } else if matches!(phase, Phase::Done | Phase::Failed | Phase::Stopped) {
        (
            action.retry_label().to_string(),
            ButtonKind::Ghost,
            ready && !busy_elsewhere,
        )
    } else {
        (
            action.start_label().to_string(),
            ButtonKind::Primary,
            ready && !busy_elsewhere,
        )
    };

    let model_id = model.id.clone();
    let action_key = action.key();
    let button_id = format!("run-{action_key}-{model_id}");
    let handler = cx.listener(move |this, _, _, cx| {
        if this.is_busy(action, &model_id) {
            this.stop(action, &model_id, cx);
        } else {
            this.enqueue(action, &model_id, cx);
        }
    });

    let mut row = div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_4()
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
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(theme::text())
                                        .child(model.id.clone()),
                                )
                                .child(widgets::chip(
                                    model.backend_label(),
                                    theme::blue(),
                                    theme::blue_soft(),
                                ))
                                .child(widgets::chip(
                                    model.task_label(),
                                    theme::violet(),
                                    theme::accent_soft(),
                                ))
                                .child(widgets::faint(model.weights_label())),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(widgets::dot(status_color))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(status_color)
                                        .child(status_text),
                                )
                                .when(!detail.is_empty(), |element| {
                                    element.child(widgets::faint(detail.clone()))
                                }),
                        ),
                )
                .child(
                    widgets::button(button_label, kind, enabled)
                        .id(SharedString::from(button_id))
                        .when(enabled, |element| element.on_click(handler)),
                ),
        )
        .child(widgets::progress_bar(
            fraction,
            indeterminate || (active && fraction <= 0.001),
            color,
            SharedString::from(format!("bar-{action_key}-{}", model.id)),
        ))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(widgets::faint(stage.clone()))
                .child(widgets::faint(caption)),
        );

    if let Some(result) = result.as_ref() {
        row = row.child(result_line(action, result));
    }
    if let Some(error) = error.as_ref() {
        let mut block = div()
            .flex()
            .flex_col()
            .gap_1()
            .p_2()
            .rounded(px(6.))
            .bg(theme::bad_soft())
            .child(
                div()
                    .text_xs()
                    .text_color(theme::bad())
                    .child(error.clone()),
            );
        // Путь к журналу рядом с ошибкой: по нему видно, что именно сохранилось.
        if let Some(journal) = journal {
            let target = journal.clone();
            block = block.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(widgets::faint(truncate_line(
                        &format!(
                            "журнал: {}",
                            crate::state::short_path(&journal.display().to_string())
                        ),
                        90,
                    )))
                    .child(
                        widgets::button("Открыть лог", ButtonKind::Ghost, true)
                            .id(SharedString::from(format!(
                                "open-log-{action_key}-{}",
                                model.id
                            )))
                            .on_click(cx.listener(move |_, _, _, _| {
                                crate::logging::reveal(&target)
                            })),
                    ),
            );
        }
        row = row.child(block);
        if let Some(last) = log.last() {
            row = row.child(widgets::faint(truncate_line(last, 140)));
        }
    }
    row
}

fn truncate_line(line: &str, limit: usize) -> String {
    let cleaned: String = line
        .chars()
        .filter(|character| !character.is_control())
        .collect();
    if cleaned.chars().count() <= limit {
        cleaned
    } else {
        let short: String = cleaned.chars().take(limit).collect();
        format!("{short}…")
    }
}

fn result_line(action: Action, result: &Value) -> Div {
    let text = match action {
        Action::Train => {
            let map50 = metric(result, &["metrics/mAP50(B)"]);
            let map = metric(result, &["metrics/mAP50-95(B)"]);
            let seconds = result.get("elapsed_s").and_then(Value::as_f64);
            match (map50, map) {
                (Some(map50), Some(map)) => format!(
                    "mAP50 {map50:.3} · mAP50-95 {map:.3} · {} с",
                    seconds.unwrap_or_default().round() as i64
                ),
                _ => {
                    let runs = result
                        .get("run_dir")
                        .and_then(Value::as_str)
                        .map(crate::state::short_path)
                        .unwrap_or_else(|| "обучение завершено".into());
                    format!("запуск сохранён: {runs}")
                }
            }
        }
        Action::Fps => {
            let fps = result.get("fps").and_then(Value::as_f64).unwrap_or(0.0);
            let median = result
                .get("median_ms")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let p95 = result.get("p95_ms").and_then(Value::as_f64).unwrap_or(0.0);
            let device = result
                .get("device")
                .and_then(Value::as_str)
                .unwrap_or("cpu");
            let weights = match result.get("weights_kind").and_then(Value::as_str) {
                Some("trained") => "обученные веса",
                Some("pretrained") => "предобученные веса",
                Some("downloaded") => "скачанные веса",
                _ => "веса",
            };
            format!(
                "{fps:.1} FPS · медиана {median:.1} мс · p95 {p95:.1} мс · {device} · {weights}"
            )
        }
        Action::Predict => {
            let count = result.get("count").and_then(Value::as_u64).unwrap_or(0);
            let device = result
                .get("device")
                .and_then(Value::as_str)
                .unwrap_or("cpu");
            format!("{count} детекций · {device}")
        }
    };
    div()
        .flex()
        .items_center()
        .gap_2()
        .child(widgets::dot(theme::ok()))
        .child(
            div()
                .text_xs()
                .text_color(theme::ok())
                .child(text),
        )
}
