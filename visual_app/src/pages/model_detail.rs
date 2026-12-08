//! Страница просмотра модели: параметры, история обучения и замеров, инференс.
//!
//! Открывается кнопкой «Просмотр» на карточке модели. Данные приходят из
//! discovery: запуски обучения с кривыми из `results.csv` и история замеров
//! FPS. Справа показывается текущая выборка датасета: кадр выбирается кликом,
//! сразу отображается с обучающей разметкой, а предсказания ложатся поверх
//! него отдельным прозрачным слоем. Инференс идёт через общую очередь моста,
//! но результат не пишется на диск — только детекции и контуры масок.

use std::collections::BTreeMap;
use std::path::Path;

use gpui::{
    AnyElement, Bounds, Context, Div, ObjectFit, ParentElement, Path as GpuiPath, Rgba,
    SharedString, Stateful, Styled, WeakEntity, canvas, div, fill, img, point, prelude::*, px,
    size, uniform_list,
};

use crate::app::{ModelDetail, VisualApp};
use crate::charts::{self, ChartSeries, ChartXAxis};
use crate::dataset::{
    DatasetImage, LoadState, PreviewKey, PreviewOptions, PreviewSlot, prediction_color,
};
use crate::pages::dataset::{scrollbar, splits_block};
use crate::pages::{model_device_picker, scroll_area, section_label, warnings};
use crate::state::{
    Action, ModelFps, ModelInfo, Phase, PredictionBox, PredictionSummary, RunSummary,
};
use crate::theme;
use crate::widgets::{self, ButtonKind};

/// Высота области кадра.
const PREVIEW_HEIGHT: f32 = 460.0;
/// Высота списка кадров справа.
const GALLERY_HEIGHT: f32 = 520.0;
/// Карточек в строке списка кадров и высота строки.
const DETAIL_GALLERY_COLUMNS: usize = 2;
const DETAIL_ROW_HEIGHT: f32 = 148.0;
/// Сколько детекций показывать в таблице (остальные только считаются).
const DETECTION_LIMIT: usize = 60;

pub fn model_detail_page(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let page = div().flex().flex_col().flex_1().min_h_0().gap_3();
    let Some(detail) = app.detail.as_ref() else {
        return page.child(widgets::faint("Модель не выбрана"));
    };
    let Some(model) = app.models.iter().find(|model| model.id == detail.model_id) else {
        return page
            .child(top_bar_without_model(cx))
            .child(widgets::faint(
                "Модель исчезла из реестра — обновите список на вкладке «Модели».",
            ));
    };

    let mut content = scroll_area("model-detail-scroll")
        .child(summary(model))
        .child(runs_section(app, model, cx))
        .child(fps_section(model))
        .child(inference_section(app, model, detail, cx));

    if !model.note.is_empty() {
        content = content.child(widgets::faint(format!("примечание: {}", model.note)));
    }
    page.child(top_bar(app, model, cx)).child(content)
}

/// Верхняя строка: возврат, имя модели и выбор для обучения.
fn top_bar(app: &VisualApp, model: &ModelInfo, cx: &mut Context<VisualApp>) -> Div {
    let selected = app.selected.contains(&model.id);
    let model_id = model.id.clone();
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_4()
        .flex_wrap()
        .child(
            div()
                .flex()
                .items_center()
                .gap_3()
                .child(
                    widgets::button("← К моделям", ButtonKind::Ghost, true)
                        .id("close-model-detail")
                        .on_click(cx.listener(|this, _, _, cx| this.close_model_detail(cx))),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_2()
                                .child(widgets::heading(model.id.clone()))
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
                                .child(weights_chip(model)),
                        )
                        .child(widgets::faint(
                            "история запусков, кривые обучения и инференс по кадрам датасета",
                        )),
                ),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .when(model.trainable, |element| {
                    element.child(
                        widgets::button(
                            if selected {
                                "Убрать из выбранных"
                            } else {
                                "Выбрать модель"
                            },
                            ButtonKind::Ghost,
                            true,
                        )
                        .id("detail-toggle-selection")
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.toggle_select(&model_id, cx)
                        })),
                    )
                })
                .child(
                    widgets::button("Обновить", ButtonKind::Ghost, !app.is_refreshing())
                        .id("detail-refresh")
                        .when(!app.is_refreshing(), |element| {
                            element
                                .on_click(cx.listener(|this, _, _, cx| this.refresh_models(cx)))
                        }),
                ),
        )
}

fn top_bar_without_model(cx: &mut Context<VisualApp>) -> Div {
    div()
        .flex()
        .items_center()
        .gap_3()
        .child(
            widgets::button("← К моделям", ButtonKind::Ghost, true)
                .id("close-missing-model-detail")
                .on_click(cx.listener(|this, _, _, cx| this.close_model_detail(cx))),
        )
        .child(widgets::heading("Модель недоступна"))
        .child(widgets::faint(
            "обновите реестр на вкладке «Модели»",
        ))
}

fn weights_chip(model: &ModelInfo) -> Div {
    match (model.trained, model.pretrained) {
        (true, _) => widgets::chip("обучена", theme::ok(), theme::panel_soft()),
        (_, true) => widgets::chip("веса есть", theme::blue(), theme::blue_soft()),
        _ => widgets::chip("весов нет", theme::faint(), theme::panel_soft()),
    }
}

/// Сводка: ключевые поля модели в компактных ячейках.
fn summary(model: &ModelInfo) -> Div {
    let cells = [
        ("бэкенд", model.backend_label()),
        ("задача", model.task_label()),
        ("веса", model.weights_label().to_string()),
        (
            "чекпоинт",
            model.checkpoint.clone().unwrap_or_else(|| "—".into()),
        ),
        (
            "обученные веса",
            model
                .trained_path
                .as_deref()
                .map(crate::state::short_path)
                .unwrap_or_else(|| "—".into()),
        ),
        (
            "последняя метрика",
            model
                .metric
                .as_ref()
                .map(|metric| metric.label())
                .unwrap_or_else(|| "—".into()),
        ),
        (
            "последний FPS",
            model
                .fps
                .as_ref()
                .map(|fps| fps.label())
                .unwrap_or_else(|| "—".into()),
        ),
        ("запусков обучения", model.runs.len().to_string()),
        ("замеров FPS", model.fps_history().len().to_string()),
    ];

    let mut grid = div().flex().items_center().gap_2().flex_wrap();
    for (label, value) in cells {
        grid = grid.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .p_2()
                .min_w(px(150.))
                .flex_1()
                .rounded(px(8.))
                .bg(theme::panel())
                .border_1()
                .border_color(theme::border())
                .child(widgets::faint(label))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::text())
                        .truncate()
                        .child(value),
                ),
        );
    }
    let mut block = div().flex().flex_col().gap_2().child(grid);
    if let Some(blocker) = model.blocker() {
        block = block.child(warnings(&[blocker.to_string()]));
    }
    block
}

/// История обучения: выбор запуска, параметры, метрики и две кривые.
fn runs_section(app: &VisualApp, model: &ModelInfo, cx: &mut Context<VisualApp>) -> Div {
    let mut section = div()
        .flex()
        .flex_col()
        .gap_2()
        .pt_2()
        .child(section_label("Обучение", model.runs.len()));
    if model.runs.is_empty() {
        return section.child(widgets::faint(
            "Запусков нет. Обучение создаёт каталог в experiments/reproductions.",
        ));
    }

    let selected_name = app
        .detail
        .as_ref()
        .and_then(|detail| detail.run.clone())
        .filter(|name| model.run_named(name).is_some())
        .unwrap_or_else(|| model.runs[0].name.clone());
    let mut chips = div().flex().items_center().gap_1().flex_wrap();
    for run in &model.runs {
        chips = chips.child(run_chip(run, run.name == selected_name, cx));
    }
    section = section.child(chips);

    let Some(run) = model
        .run_named(&selected_name)
        .or_else(|| model.runs.first())
    else {
        return section;
    };

    let mut head = div()
        .flex()
        .items_center()
        .gap_2()
        .flex_wrap()
        .child(widgets::mono(run.name.clone()))
        .child(widgets::chip(
            status_label(&run.status),
            status_color(&run.status),
            theme::panel_soft(),
        ))
        .child(widgets::faint(run.config_label()));
    for (label, value) in &run.metrics {
        head = head.child(widgets::chip(
            format!("{label} {value:.3}"),
            theme::ok(),
            theme::panel_soft(),
        ));
    }
    if run.metrics.is_empty() {
        head = head.child(widgets::faint("метрики в манифесте не найдены"));
    }
    section = section.child(head);

    let metric_series = run.metric_series();
    if metric_series.is_empty() {
        section = section.child(widgets::faint(
            "Кривые метрик не найдены: в каталоге запуска нет results.csv/metrics.csv.",
        ));
    } else {
        let series = metric_series
            .iter()
            .enumerate()
            .map(|(index, item)| {
                ChartSeries::new(item.label.clone(), series_color(index), item.values.clone())
            })
            .collect();
        section = section.child(charts::chart(
            "Метрики по эпохам",
            format!(
                "{} · значений {}",
                if run.epoch_labels.is_empty() {
                    "эпохи".to_string()
                } else {
                    format!(
                        "эпохи {:.0}–{:.0}",
                        run.epoch_labels.first().copied().unwrap_or(1.0),
                        run.epoch_labels.last().copied().unwrap_or(1.0)
                    )
                },
                run.epoch_labels.len()
            ),
            series,
            3,
            ChartXAxis::epochs(&run.epoch_labels),
        ));
    }

    let loss_series = run.loss_series();
    if !loss_series.is_empty() {
        let series = loss_series
            .iter()
            .enumerate()
            .map(|(index, item)| {
                ChartSeries::new(item.label.clone(), series_color(index + 2), item.values.clone())
            })
            .collect();
        section = section.child(charts::chart(
            "Потери по эпохам",
            format!("{} кривых", loss_series.len()),
            series,
            3,
            ChartXAxis::epochs(&run.epoch_labels),
        ));
    }
    section
}

fn run_chip(run: &RunSummary, active: bool, cx: &mut Context<VisualApp>) -> gpui::Stateful<Div> {
    let name = run.name.clone();
    let base = div()
        .id(SharedString::from(format!("detail-run-{}", run.name)))
        .flex()
        .items_center()
        .gap_2()
        .h(px(28.))
        .px_2()
        .rounded(px(6.))
        .border_1()
        .text_xs()
        .cursor_pointer()
        .bg(if active {
            theme::selected()
        } else {
            theme::panel_soft()
        })
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click(cx.listener(move |this, _, _, cx| this.select_run(&name, cx)))
        .child(widgets::dot(status_color(&run.status)))
        .child(
            div()
                .text_color(if active { theme::text() } else { theme::muted() })
                .child(run.short_name()),
        );
    match &run.metric {
        Some(metric) => base.child(widgets::faint(format!(
            "{} {:.3}",
            metric.label, metric.value
        ))),
        None => base.child(widgets::faint(status_label(&run.status))),
    }
}

fn status_label(status: &str) -> String {
    match status {
        "complete" => "завершён".into(),
        "failed" => "ошибка".into(),
        "running" => "выполняется".into(),
        other => other.to_string(),
    }
}

fn status_color(status: &str) -> gpui::Rgba {
    match status {
        "complete" => theme::ok(),
        "failed" => theme::bad(),
        "running" => theme::accent(),
        _ => theme::warn(),
    }
}

fn series_color(index: usize) -> gpui::Rgba {
    const COLORS: [fn() -> gpui::Rgba; 6] = [
        theme::accent,
        theme::blue,
        theme::ok,
        theme::violet,
        theme::warn,
        theme::bad,
    ];
    COLORS[index % COLORS.len()]()
}

/// Время замера в коротком виде «MM-DD HH:MM» для подписи оси X.
fn fps_axis_labels(history: &[&ModelFps]) -> Vec<String> {
    history
        .iter()
        .enumerate()
        .map(|(index, fps)| {
            let when = fps.measured_at.replace('T', " ");
            if when.len() >= 16 {
                format!("{} {}", &when[5..10], &when[11..16])
            } else {
                format!("#{}", index + 1)
            }
        })
        .collect()
}

/// История замеров FPS: график и таблица.
fn fps_section(model: &ModelInfo) -> Div {
    let history = model.fps_history();
    let mut section = div()
        .flex()
        .flex_col()
        .gap_2()
        .pt_2()
        .child(section_label("Замеры FPS", history.len()));
    if history.is_empty() {
        return section.child(widgets::faint(
            "Замеров нет — они появятся после запуска на вкладке «Замер FPS».",
        ));
    }
    let values: Vec<f64> = history.iter().map(|fps| fps.fps).collect();
    let last = history.last().copied();
    let hint = last
        .map(|fps| fps.label())
        .unwrap_or_else(|| "последний замер".into());
    section = section.child(charts::chart(
        "FPS по замерам",
        hint,
        vec![ChartSeries::new("FPS", theme::blue(), values)],
        1,
        ChartXAxis::labelled("замер", fps_axis_labels(&history)),
    ));

    let mut table = div().flex().flex_col().gap_1();
    table = table.child(table_row(
        &["когда", "FPS", "устройство", "веса", "медиана", "p95"],
        &[150.0, 60.0, 90.0, 140.0, 80.0, 80.0],
        true,
    ));
    for fps in history.iter().rev().take(20) {
        table = table.child(fps_row(fps));
    }
    section.child(table)
}

fn fps_row(fps: &ModelFps) -> Div {
    let when = fps
        .measured_at
        .replace('T', " ")
        .trim_end_matches("+00:00")
        .chars()
        .take(19)
        .collect::<String>();
    let median = fps
        .median_ms
        .map(|value| format!("{value:.1} мс"))
        .unwrap_or_else(|| "—".into());
    let p95 = fps
        .p95_ms
        .map(|value| format!("{value:.1} мс"))
        .unwrap_or_else(|| "—".into());
    table_row(
        &[
            when,
            format!("{:.1}", fps.fps),
            if fps.device.is_empty() {
                "—".to_string()
            } else {
                fps.device.clone()
            },
            short_weights(&fps.weights_kind).to_string(),
            median,
            p95,
        ],
        &[150.0, 60.0, 90.0, 140.0, 80.0, 80.0],
        false,
    )
}

fn table_row<S: AsRef<str>>(cells: &[S], widths: &[f32], header: bool) -> Div {
    let mut row = div()
        .flex()
        .items_center()
        .gap_2()
        .px_2()
        .py_1()
        .rounded(px(5.))
        .when(header, |element| element.bg(theme::panel_soft()));
    for (index, cell) in cells.iter().enumerate() {
        let width = widths.get(index).copied().unwrap_or(80.0);
        let item = div()
            .w(px(width))
            .min_w_0()
            .truncate()
            .child(cell.as_ref().to_string());
        row = row.child(if header {
            item.text_xs().text_color(theme::faint())
        } else {
            item.text_xs().text_color(theme::muted())
        });
    }
    row
}

/// Инференс: кадр с разметкой и предсказаниями и список кадров справа.
fn inference_section(
    app: &VisualApp,
    model: &ModelInfo,
    detail: &ModelDetail,
    cx: &mut Context<VisualApp>,
) -> Div {
    let section = div()
        .flex()
        .flex_col()
        .gap_2()
        .pt_2()
        .child(widgets::muted("Инференс и предпросмотр датасета"));
    if !model.predictable {
        let reason = model
            .predict_blocker
            .clone()
            .unwrap_or_else(|| "инференс недоступен для этой реализации".into());
        return section.child(widgets::faint(reason));
    }
    if model.task == "prompt_segment" {
        return section.child(widgets::faint(
            "Этой модели нужны подсказки (точки, рамки или текст), а не простое изображение.",
        ));
    }

    section.child(
        div()
            .flex()
            .items_start()
            .gap_3()
            .flex_wrap()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .flex_1()
                    .min_w(px(430.))
                    .child(inference_controls(app, model, detail, cx))
                    .child(preview_block(app, detail)),
            )
            .child(dataset_panel(app, cx)),
    )
}

fn inference_controls(
    app: &VisualApp,
    model: &ModelInfo,
    detail: &ModelDetail,
    cx: &mut Context<VisualApp>,
) -> Div {
    let job = app.job(Action::Predict, &model.id);
    let phase = job.map(|job| job.phase).unwrap_or(Phase::Idle);
    let active = phase.is_active();
    // Пока идёт любая задача, инференс не запускается: очередь одна на всё
    // приложение, а параллельный прогон исказил бы замер FPS.
    let busy_elsewhere = !active && app.is_system_busy();
    let ready = !busy_elsewhere
        && detail
            .frame
            .as_ref()
            .map(|frame| frame.path.is_file())
            .unwrap_or(false);
    let model_id = model.id.clone();
    let handler = cx.listener(move |this, _, _, cx| {
        if this.is_busy(Action::Predict, &model_id) {
            this.stop(Action::Predict, &model_id, cx);
        } else {
            this.request_detail_prediction(cx);
        }
    });
    let (label, kind) = if active {
        ("Остановить".to_string(), ButtonKind::Danger)
    } else if matches!(phase, Phase::Done | Phase::Failed | Phase::Stopped) {
        (Action::Predict.retry_label().to_string(), ButtonKind::Ghost)
    } else {
        (Action::Predict.start_label().to_string(), ButtonKind::Primary)
    };

    let auto = detail.auto_predict;
    let mut card = div()
        .flex()
        .flex_col()
        .gap_3()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border());

    let mut first = div()
        .flex()
        .items_center()
        .gap_2()
        .flex_wrap()
        .child(
            widgets::button(label, kind, ready)
                .id("run-inference")
                .when(ready, |element| element.on_click(handler)),
        )
        .child(
            toggle_chip(
                "Авто при выборе",
                auto,
                "detail-auto-predict",
                cx.listener(|this, _, _, cx| this.toggle_detail_auto_predict(cx)),
            ),
        )
        .child(
            widgets::button("Другой файл…", ButtonKind::Ghost, true)
                .id("pick-inference-image")
                .on_click(cx.listener(|this, _, _, cx| this.pick_inference_image(cx))),
        );
    if let Some(job) = job {
        first = first
            .child(widgets::dot(status_color_for_phase(job.phase)))
            .child(widgets::faint(job.status_label()));
        if let Some(elapsed) = Some(job.elapsed_label()).filter(|value| !value.is_empty()) {
            first = first.child(widgets::faint(elapsed));
        }
    }
    if busy_elsewhere {
        first = first.child(widgets::dot(theme::warn())).child(widgets::faint(
            match app.active_label() {
                Some(label) => format!("заблокировано: идёт {label}"),
                None => "ждёт очереди".to_string(),
            },
        ));
    }
    card = card.child(first);

    if active && let Some(job) = job {
        card = card.child(widgets::progress_bar(
            job.fraction,
            job.indeterminate || job.fraction <= 0.001,
            theme::accent(),
            "inference-progress",
        ));
        if !job.detail.is_empty() {
            card = card.child(widgets::faint(job.detail.clone()));
        }
    }

    card = card
        .child(threshold_slider(app, cx))
        .child(model_device_picker(app, &model.id, cx))
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .flex_wrap()
                .child(widgets::faint("обучающая разметка"))
                .child(toggle_chip(
                    "Боксы",
                    app.browser.show_boxes,
                    "detail-show-boxes",
                    cx.listener(|this, _, _, cx| this.toggle_dataset_boxes(cx)),
                ))
                .child(toggle_chip(
                    "Маски",
                    app.browser.show_masks,
                    "detail-show-masks",
                    cx.listener(|this, _, _, cx| this.toggle_dataset_masks(cx)),
                )),
        );

    let journal = job.and_then(|job| job.journal_path().map(Path::to_path_buf));
    if let Some(error) = detail
        .prediction_error
        .clone()
        .or_else(|| job.and_then(|job| job.error.clone()))
    {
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
                    .child(error),
            );
        if let Some(journal) = journal {
            let target = journal.clone();
            block = block.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(widgets::faint(format!(
                        "журнал: {}",
                        crate::state::short_path(&journal.display().to_string())
                    )))
                    .child(
                        widgets::button("Открыть лог", ButtonKind::Ghost, true)
                            .id("open-log-inference")
                            .on_click(cx.listener(move |_, _, _, _| {
                                crate::logging::reveal(&target)
                            })),
                    ),
            );
        }
        card = card.child(block);
    }
    card
}

fn threshold_slider(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let value = app.settings.predict_conf;
    let change = cx.listener(|this, fraction: &f32, _, cx| {
        let percent = (fraction * 100.0).round().clamp(1.0, 100.0) as u32;
        this.set_conf(percent, cx);
    });
    let weak = cx.weak_entity();
    let on_change = move |fraction: f32, window: &mut gpui::Window, cx: &mut gpui::App| {
        change(&fraction, window, cx);
    };
    let on_release = move |_window: &mut gpui::Window, cx: &mut gpui::App| {
        let _ = weak.update(cx, |this, _| this.persist_settings());
    };
    let (shown, total) = visible_detection_count(app);
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(widgets::faint("Порог уверенности"))
                .child(widgets::muted(format!("{value} %")))
                .child(widgets::faint(match total {
                    0 => "инференс считается при 1 %, ползунок фильтрует детекции".to_string(),
                    _ => format!("показано {shown} из {total}"),
                })),
        )
        .child(widgets::slider(
            "predict-conf-slider",
            value as f32 / 100.0,
            theme::accent(),
            on_change,
            on_release,
        ))
}

fn visible_detection_count(app: &VisualApp) -> (usize, usize) {
    let Some(detail) = app.detail.as_ref() else {
        return (0, 0);
    };
    let Some(prediction) = detail.prediction.as_ref() else {
        return (0, 0);
    };
    let threshold = app.settings.predict_conf as f64 / 100.0;
    let shown = prediction
        .detections
        .iter()
        .filter(|detection| detection.score >= threshold)
        .count();
    (shown, prediction.detections.len())
}

fn toggle_chip(
    label: &'static str,
    active: bool,
    id: &'static str,
    handler: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .items_center()
        .gap_2()
        .h(px(26.))
        .px_2()
        .rounded(px(6.))
        .border_1()
        .cursor_pointer()
        .bg(if active {
            theme::selected()
        } else {
            theme::panel_soft()
        })
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click(handler)
        .child(widgets::checkbox(active))
        .child(
            div()
                .text_xs()
                .text_color(if active { theme::text() } else { theme::muted() })
                .child(label),
        )
}

fn status_color_for_phase(phase: Phase) -> gpui::Rgba {
    match phase {
        Phase::Running | Phase::Queued => theme::accent(),
        Phase::Done => theme::ok(),
        Phase::Failed => theme::bad(),
        Phase::Stopped => theme::warn(),
        Phase::Idle => theme::faint(),
    }
}

fn preview_block(app: &VisualApp, detail: &ModelDetail) -> Div {
    let threshold = app.settings.predict_conf as f64 / 100.0;
    let prediction = detail.prediction.as_ref();
    let mut block = div().flex().flex_col().gap_2();

    let (caption_color, caption, source) = match prediction {
        Some(prediction) => {
            let shown = prediction
                .detections
                .iter()
                .filter(|detection| detection.score >= threshold)
                .count();
            (
                theme::ok(),
                format!(
                    "порог {:.0} % · детекций {} из {} · {:.0} мс · {} · {}",
                    app.settings.predict_conf,
                    shown,
                    prediction.detections.len(),
                    prediction.elapsed_s * 1000.0,
                    if prediction.device.is_empty() {
                        "устройство не указано"
                    } else {
                        prediction.device.as_str()
                    },
                    short_weights(&prediction.weights_kind),
                ),
                prediction.image.clone(),
            )
        }
        None => (
            theme::faint(),
            match detail.frame.as_ref() {
                Some(frame) if frame.path.is_file() => {
                    "выберите кадр или запустите инференс".to_string()
                }
                _ => "кадр не выбран".to_string(),
            },
            detail
                .frame
                .as_ref()
                .map(|frame| frame.path.display().to_string())
                .unwrap_or_default(),
        ),
    };

    block = block.child(
        div()
            .flex()
            .items_center()
            .gap_2()
            .flex_wrap()
            .child(widgets::dot(caption_color))
            .child(widgets::faint(if source.is_empty() {
                "—".to_string()
            } else {
                crate::state::short_path(&source)
            }))
            .child(widgets::faint(caption)),
    );

    let area = div()
        .relative()
        .w_full()
        .h(px(PREVIEW_HEIGHT))
        .rounded(px(8.))
        .bg(theme::bg())
        .border_1()
        .border_color(theme::border())
        .overflow_hidden();
    let frame = detail.frame.as_ref();
    let area = match frame.map(|frame| &frame.base) {
        Some(PreviewSlot::Ready { image, .. }) => area.child(
            img(image.clone())
                .object_fit(ObjectFit::Contain)
                .absolute()
                .left(px(0.))
                .top(px(0.))
                .w_full()
                .h_full(),
        ),
        Some(PreviewSlot::Failed(message)) => area.child(centered(widgets::faint(message.clone()))),
        _ => area.child(centered(widgets::faint("Загрузка кадра…"))),
    };
    let dimensions = frame.and_then(|frame| match &frame.base {
        PreviewSlot::Ready {
            source_width,
            source_height,
            ..
        } => Some((*source_width, *source_height)),
        _ => None,
    });
    let area = if let Some((source_width, source_height)) = dimensions {
        area.child(prediction_canvas(
            prediction,
            threshold,
            source_width,
            source_height,
        ))
    } else {
        area
    };
    block = block.child(area);

    if let Some(detail) = app.detail.as_ref()
        && let Some(frame) = detail.frame.as_ref()
        && let Some(split) = app.browser.split()
    {
        let index = split
            .images
            .iter()
            .position(|item| item.image == frame.path)
            .map(|index| index + 1);
        block = block.child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .flex_wrap()
                .child(widgets::faint(format!(
                    "{} · {}",
                    frame
                        .path
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    match index {
                        Some(index) => format!("кадр {index} из {}", split.count()),
                        None => "не из текущей выборки".to_string(),
                    }
                )))
                .child(widgets::faint(match &frame.base {
                    PreviewSlot::Ready {
                        source_width,
                        source_height,
                        ..
                    } => format!("{source_width}×{source_height}"),
                    _ => String::new(),
                })),
        );
    }

    block = block.child(detection_legend(prediction, threshold));
    block = block.child(detections_table(prediction, threshold));
    block
}

fn centered(content: Div) -> Div {
    div()
        .absolute()
        .left(px(0.))
        .top(px(0.))
        .w_full()
        .h_full()
        .flex()
        .items_center()
        .justify_center()
        .child(content)
}

/// Рисует предсказания поверх кадра на canvas: без текстур и без записи на диск.
///
/// Canvas перерисовывается вместе с интерфейсом, поэтому ползунок порога меняет
/// картинку мгновенно и не создаёт новые `RenderImage` на каждое движение.
fn prediction_canvas(
    prediction: Option<&PredictionSummary>,
    threshold: f64,
    source_width: u32,
    source_height: u32,
) -> AnyElement {
    let Some(prediction) = prediction else {
        return div().into_any_element();
    };
    let detections: Vec<PredictionBox> = prediction
        .detections
        .iter()
        .filter(|detection| detection.score >= threshold)
        .cloned()
        .collect();
    if detections.is_empty() || source_width == 0 || source_height == 0 {
        return div().into_any_element();
    }

    canvas(
        |_bounds, _window, _cx| {},
        move |bounds, _state, window, _cx| {
            let area_width = f32::from(bounds.size.width);
            let area_height = f32::from(bounds.size.height);
            let scale = (area_width / source_width as f32)
                .min(area_height / source_height as f32);
            if scale <= 0.0 {
                return;
            }
            let image_width = source_width as f32 * scale;
            let image_height = source_height as f32 * scale;
            let left = f32::from(bounds.left()) + (area_width - image_width) / 2.0;
            let top = f32::from(bounds.top()) + (area_height - image_height) / 2.0;
            let map = |x: f64, y: f64| {
                point(px(left + x as f32 * scale), px(top + y as f32 * scale))
            };

            for detection in &detections {
                if detection.mask.len() < 3 {
                    continue;
                }
                let color = with_alpha(prediction_rgba(detection.class_id), 0.35);
                let mut path = GpuiPath::new(map(detection.mask[0][0], detection.mask[0][1]));
                for pair in &detection.mask[1..] {
                    path.line_to(map(pair[0], pair[1]));
                }
                path.line_to(map(detection.mask[0][0], detection.mask[0][1]));
                window.paint_path(path, color);
            }

            let thickness = 2.0;
            for detection in &detections {
                let color = prediction_rgba(detection.class_id);
                let [mut x1, mut y1, mut x2, mut y2] = detection.xyxy;
                if x1 > x2 {
                    std::mem::swap(&mut x1, &mut x2);
                }
                if y1 > y2 {
                    std::mem::swap(&mut y1, &mut y2);
                }
                let x1 = left + x1 as f32 * scale;
                let x2 = left + x2 as f32 * scale;
                let y1 = top + y1 as f32 * scale;
                let y2 = top + y2 as f32 * scale;
                paint_rect(window, x1, y1, x2, y1 + thickness, color);
                paint_rect(window, x1, y2 - thickness, x2, y2, color);
                paint_rect(window, x1, y1, x1 + thickness, y2, color);
                paint_rect(window, x2 - thickness, y1, x2, y2, color);
            }
        },
    )
    .absolute()
    .left(px(0.))
    .top(px(0.))
    .w_full()
    .h_full()
    .into_any_element()
}

fn paint_rect(window: &mut gpui::Window, x0: f32, y0: f32, x1: f32, y1: f32, color: Rgba) {
    let width = (x1 - x0).max(0.0);
    let height = (y1 - y0).max(0.0);
    if width <= 0.0 || height <= 0.0 {
        return;
    }
    window.paint_quad(fill(
        Bounds {
            origin: point(px(x0), px(y0)),
            size: size(px(width), px(height)),
        },
        color,
    ));
}

fn with_alpha(color: Rgba, alpha: f32) -> Rgba {
    Rgba { a: alpha, ..color }
}

fn prediction_rgba(class_id: i64) -> Rgba {
    color_rgba(prediction_color(class_id))
}

fn detection_legend(prediction: Option<&PredictionSummary>, threshold: f64) -> Div {
    let Some(prediction) = prediction else {
        return div();
    };
    let mut classes: BTreeMap<i64, (String, usize)> = BTreeMap::new();
    for detection in prediction
        .detections
        .iter()
        .filter(|detection| detection.score >= threshold)
    {
        let entry = classes
            .entry(detection.class_id)
            .or_insert_with(|| (detection.label.clone(), 0));
        entry.1 += 1;
    }
    let mut row = div().flex().items_center().gap_3().flex_wrap();
    for (class_id, (label, count)) in classes {
        row = row.child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .child(widgets::dot(color_rgba(prediction_color(class_id))))
                .child(widgets::faint(format!("{label} · {count}"))),
        );
    }
    row
}

fn detections_table(prediction: Option<&PredictionSummary>, threshold: f64) -> AnyElement {
    let Some(prediction) = prediction else {
        return div().into_any_element();
    };
    let visible: Vec<&PredictionBox> = prediction
        .detections
        .iter()
        .filter(|detection| detection.score >= threshold)
        .collect();
    if visible.is_empty() {
        return div()
            .p_2()
            .rounded(px(6.))
            .bg(theme::panel_soft())
            .child(widgets::faint(
                "При этом пороге детекций нет — снизьте порог уверенности.",
            ))
            .into_any_element();
    }

    let mut table = div().flex().flex_col().gap_1();
    table = table.child(table_row(
        &["#", "класс", "score", "x1", "y1", "x2", "y2", "маска"],
        &[36.0, 130.0, 64.0, 64.0, 64.0, 64.0, 64.0, 50.0],
        true,
    ));
    for (index, detection) in visible.iter().take(DETECTION_LIMIT).enumerate() {
        table = table.child(table_row(
            &[
                format!("{}", index + 1),
                detection.label.clone(),
                format!("{:.3}", detection.score),
                format!("{:.0}", detection.xyxy[0]),
                format!("{:.0}", detection.xyxy[1]),
                format!("{:.0}", detection.xyxy[2]),
                format!("{:.0}", detection.xyxy[3]),
                if detection.mask.is_empty() {
                    "—".to_string()
                } else {
                    "есть".to_string()
                },
            ],
            &[36.0, 130.0, 64.0, 64.0, 64.0, 64.0, 64.0, 50.0],
            false,
        ));
    }
    if visible.len() > DETECTION_LIMIT {
        table = table.child(widgets::faint(format!(
            "показаны первые {DETECTION_LIMIT} из {}",
            visible.len()
        )));
    }
    div()
        .id("inference-detections")
        .flex()
        .flex_col()
        .gap_1()
        .max_h(px(220.))
        .overflow_y_scroll()
        .child(table)
        .into_any_element()
}

/// Правая панель: выборка датасета и кликабельные кадры.
fn dataset_panel(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let mut panel = div()
        .flex()
        .flex_col()
        .gap_2()
        .w(px(360.))
        .min_w(px(300.))
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border());
    let count = app.browser.split().map(|split| split.count()).unwrap_or(0);
    panel = panel.child(
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(widgets::muted("Кадры текущего датасета"))
            .child(widgets::faint(format!("{count}"))),
    );

    match &app.browser.state {
        LoadState::Ready(data) => {
            panel = panel
                .child(splits_block(app, data, cx))
                .child(detail_gallery(app, cx))
                .child(widgets::faint(
                    "клик по кадру показывает его сразу и запускает инференс, если включён авторежим",
                ));
        }
        LoadState::Loading => {
            panel = panel.child(widgets::faint("Читаю изображения и разметку…"));
        }
        LoadState::Empty => {
            panel = panel
                .child(widgets::faint(
                    "Датасет не выбран. Укажите data.yaml или каталог, чтобы видеть кадры.",
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(
                            widgets::button("Выбрать файл", ButtonKind::Primary, true)
                                .id("detail-pick-dataset-file")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_viewer_dataset_file(cx)
                                })),
                        )
                        .child(
                            widgets::button("Каталог", ButtonKind::Ghost, true)
                                .id("detail-pick-dataset-directory")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.pick_viewer_dataset_directory(cx)
                                })),
                        ),
                );
        }
        LoadState::Failed(message) => {
            panel = panel
                .child(
                    div()
                        .p_2()
                        .rounded(px(6.))
                        .bg(theme::bad_soft())
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme::bad())
                                .child(message.clone()),
                        ),
                )
                .child(
                    widgets::button("Повторить", ButtonKind::Ghost, true)
                        .id("detail-retry-dataset")
                        .on_click(cx.listener(|this, _, _, cx| this.load_viewer_dataset(cx))),
                );
        }
    }
    panel
}

fn detail_gallery(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let Some(split) = app.browser.split() else {
        return widgets::faint("Нет выбранной выборки");
    };
    let images = split.images.clone();
    let count = images.len();
    if count == 0 {
        return widgets::faint("В выборке нет изображений");
    }
    let options = app.browser.options();
    let previews = app.browser.previews.clone();
    let selected = app
        .detail
        .as_ref()
        .and_then(|detail| detail.selected.clone());
    let visible = app.browser.visible_shared.clone();
    let weak = cx.weak_entity();
    let rows = count.div_ceil(DETAIL_GALLERY_COLUMNS);

    let list = uniform_list(
        SharedString::from(format!("detail-gallery-{}", app.browser.split)),
        rows,
        move |range, _window, _cx| {
            if let Ok(mut current) = visible.lock() {
                *current = range.clone();
            }
            range
                .map(|row| {
                    detail_gallery_row(
                        &images,
                        &previews,
                        options,
                        selected.as_deref(),
                        &weak,
                        row,
                    )
                })
                .collect()
        },
    )
    .flex_1()
    .min_h_0()
    .track_scroll(app.browser.gallery_scroll.clone());

    div()
        .flex()
        .gap_1()
        .h(px(GALLERY_HEIGHT))
        .min_h_0()
        .on_scroll_wheel(cx.listener(|_, _, _, cx| cx.notify()))
        .child(list)
        .child(scrollbar(app, cx))
}

fn detail_gallery_row(
    images: &[DatasetImage],
    previews: &std::collections::HashMap<PreviewKey, PreviewSlot>,
    options: PreviewOptions,
    selected: Option<&Path>,
    weak: &WeakEntity<VisualApp>,
    row: usize,
) -> AnyElement {
    let mut line = div()
        .flex()
        .gap_2()
        .h(px(DETAIL_ROW_HEIGHT))
        .w_full();
    for column in 0..DETAIL_GALLERY_COLUMNS {
        let index = row * DETAIL_GALLERY_COLUMNS + column;
        if index < images.len() {
            line = line.child(detail_gallery_card(
                &images[index],
                previews,
                options,
                selected,
                weak,
                index,
            ));
        } else {
            line = line.child(div().flex_1());
        }
    }
    line.into_any_element()
}

fn detail_gallery_card(
    item: &DatasetImage,
    previews: &std::collections::HashMap<PreviewKey, PreviewSlot>,
    options: PreviewOptions,
    selected: Option<&Path>,
    weak: &WeakEntity<VisualApp>,
    index: usize,
) -> AnyElement {
    let key = PreviewKey {
        image: item.image.clone(),
        options,
    };
    let active = selected == Some(item.image.as_path());
    let area = div()
        .flex_1()
        .min_h_0()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px(5.))
        .bg(theme::bg())
        .overflow_hidden();
    let area = match previews.get(&key) {
        Some(PreviewSlot::Ready { image, .. }) => area.child(
            img(image.clone())
                .object_fit(ObjectFit::Contain)
                .w_full()
                .h_full(),
        ),
        Some(PreviewSlot::Failed(message)) => area.child(widgets::faint(message.clone())),
        _ => area.child(widgets::faint("…")),
    };

    let path = item.image.clone();
    let weak = weak.clone();
    div()
        .id(SharedString::from(format!("detail-card-{index}")))
        .flex()
        .flex_col()
        .gap_1()
        .flex_1()
        .min_w_0()
        .h_full()
        .p_1()
        .rounded(px(6.))
        .bg(if active {
            theme::selected()
        } else {
            theme::panel_soft()
        })
        .border_1()
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .cursor_pointer()
        .hover(|style| style.border_color(theme::accent()))
        .on_click(move |_, _, cx| {
            let _ = weak.update(cx, |this, cx| this.select_detail_image(path.clone(), cx));
        })
        .child(area)
        .child(
            div()
                .text_xs()
                .text_color(if active { theme::text() } else { theme::muted() })
                .truncate()
                .child(item.name()),
        )
        .into_any_element()
}

fn color_rgba(rgb: [u8; 3]) -> gpui::Rgba {
    gpui::rgb(u32::from_be_bytes([0, rgb[0], rgb[1], rgb[2]]))
}

fn short_weights(kind: &str) -> &str {
    match kind {
        "trained" => "обученные веса",
        "pretrained" => "предобученные веса",
        "downloaded" => "скачанные веса",
        _ => "веса",
    }
}
