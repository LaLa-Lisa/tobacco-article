//! Страница просмотра модели: параметры, история обучения и замеров, инференс.
//!
//! Открывается кнопкой «Просмотр» на карточке модели. Данные приходят из
//! discovery: запуски обучения с кривыми из `results.csv` и история замеров
//! FPS. Пробный инференс — отдельная задача моста, поэтому он идёт через общую
//! очередь и не блокирует интерфейс.

use std::path::Path;

use gpui::{
    Context, Div, ObjectFit, ParentElement, SharedString, Styled, div, img, prelude::*, px,
};

use crate::app::VisualApp;
use crate::charts::{self, ChartSeries};
use crate::dataset::PreviewSlot;
use crate::pages::{device_picker, scroll_area, section_label, warnings};
use crate::state::{Action, ModelFps, ModelInfo, Phase, PredictionSummary, RunSummary};
use crate::theme;
use crate::widgets::{self, ButtonKind};

/// Высота области аннотированного кадра.
const INFERENCE_HEIGHT: f32 = 420.0;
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
        .child(inference_section(app, model, cx));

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
                            "история запусков, кривые обучения и пробный инференс",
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
    ));

    let mut table = div().flex().flex_col().gap_1();
    table = table.child(table_row(
        &["когда", "FPS", "устройство", "веса", "медиана", "p95"],
        &[150.0, 60.0, 90.0, 100.0, 80.0, 80.0],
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
        &[150.0, 60.0, 90.0, 100.0, 80.0, 80.0],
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

/// Пробный инференс: выбор кадра, порог, устройство, запуск и результат.
fn inference_section(app: &VisualApp, model: &ModelInfo, cx: &mut Context<VisualApp>) -> Div {
    let mut section = div()
        .flex()
        .flex_col()
        .gap_2()
        .pt_2()
        .child(widgets::muted("Инференс на изображении"));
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

    let image = app.settings.inference_image_path().map(str::to_string);
    let image_exists = image
        .as_deref()
        .map(|path| Path::new(path).is_file())
        .unwrap_or(false);
    let image_label = image
        .as_deref()
        .map(crate::state::short_path)
        .unwrap_or_else(|| "не выбрано".into());

    section = section.child(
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
                    .min_w(px(280.))
                    .child(widgets::faint("Изображение: файл кадра"))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(widgets::mono(image_label))
                            .child(
                                widgets::button("Выбрать…", ButtonKind::Ghost, true)
                                    .id("pick-inference-image")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.pick_inference_image(cx)
                                    })),
                            ),
                    )
                    .when_some(image.clone(), |element, path| {
                        element.child(widgets::faint(path).truncate())
                    }),
            )
            .child(conf_stepper(app, cx))
            .child(device_picker(app, Action::Predict, cx)),
    );

    let job = app.job(Action::Predict, &model.id);
    let phase = job.map(|job| job.phase).unwrap_or(Phase::Idle);
    let active = phase.is_active();
    let ready = image_exists && app.discovery_ref().is_some();
    let model_id = model.id.clone();
    let handler = cx.listener(move |this, _, _, cx| {
        if this.is_busy(Action::Predict, &model_id) {
            this.stop(Action::Predict, &model_id, cx);
        } else {
            this.enqueue(Action::Predict, &model_id, cx);
        }
    });
    let (label, kind, enabled) = if active {
        ("Остановить".to_string(), ButtonKind::Danger, true)
    } else if matches!(phase, Phase::Done | Phase::Failed | Phase::Stopped) {
        (
            Action::Predict.retry_label().to_string(),
            ButtonKind::Ghost,
            ready,
        )
    } else {
        (
            Action::Predict.start_label().to_string(),
            ButtonKind::Primary,
            ready,
        )
    };
    let mut controls = div()
        .flex()
        .items_center()
        .gap_3()
        .flex_wrap()
        .child(
            widgets::button(label, kind, enabled)
                .id("run-inference")
                .when(enabled, |element| element.on_click(handler)),
        );
    if !image_exists {
        controls = controls.child(widgets::faint("выберите файл изображения"));
    }
    if let Some(job) = job {
        controls = controls.child(widgets::dot(status_color_for_phase(job.phase)));
        controls = controls.child(widgets::faint(job.status_label()));
        if let Some(elapsed) = Some(job.elapsed_label()).filter(|value| !value.is_empty()) {
            controls = controls.child(widgets::faint(elapsed));
        }
    }
    section = section.child(controls);
    if active {
        if let Some(job) = job {
            section = section.child(widgets::progress_bar(
                job.fraction,
                job.indeterminate || job.fraction <= 0.001,
                theme::accent(),
                "inference-progress",
            ));
            if !job.detail.is_empty() {
                section = section.child(widgets::faint(job.detail.clone()));
            }
        }
    }
    if let Some(error) = job.and_then(|job| job.error.clone()) {
        section = section.child(
            div()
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
                ),
        );
    }
    if let Some(result) = job.and_then(|job| job.result.as_ref())
        && let Ok(summary) = serde_json::from_value::<PredictionSummary>(result.clone())
    {
        section = section.child(prediction_result(app, &summary));
    }
    section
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

fn conf_stepper(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let value = app.settings.predict_conf;
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(widgets::faint("Порог уверенности"))
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    widgets::stepper_button("−", value > 1)
                        .id("conf-minus")
                        .when(value > 1, |element| {
                            element.on_click(
                                cx.listener(|this, _, _, cx| this.bump_conf(-1, cx)),
                            )
                        }),
                )
                .child(
                    div()
                        .min_w(px(38.))
                        .text_sm()
                        .text_color(theme::text())
                        .text_center()
                        .child(format!("{value} %")),
                )
                .child(
                    widgets::stepper_button("+", value < 100)
                        .id("conf-plus")
                        .when(value < 100, |element| {
                            element.on_click(
                                cx.listener(|this, _, _, cx| this.bump_conf(1, cx)),
                            )
                        }),
                ),
        )
}

fn prediction_result(app: &VisualApp, summary: &PredictionSummary) -> Div {
    let caption = format!(
        "детекций {} · conf {:.2} · {} · {:.0} мс · {}",
        summary.count,
        summary.conf,
        if summary.device.is_empty() {
            "устройство не указано"
        } else {
            summary.device.as_str()
        },
        summary.elapsed_s * 1000.0,
        short_weights(&summary.weights_kind),
    );
    let mut block = div()
        .flex()
        .flex_col()
        .gap_2()
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .flex_wrap()
                .child(widgets::dot(theme::ok()))
                .child(widgets::muted(caption))
                .child(widgets::faint(crate::state::short_path(
                    &summary.image,
                ))),
        );

    let area = div()
        .flex()
        .items_center()
        .justify_center()
        .h(px(INFERENCE_HEIGHT))
        .rounded(px(8.))
        .bg(theme::bg())
        .border_1()
        .border_color(theme::border())
        .overflow_hidden();
    let prepared = app
        .detail
        .as_ref()
        .and_then(|detail| detail.preview.as_ref())
        .filter(|preview| preview.path == summary.annotated);
    let area = match prepared.map(|preview| &preview.slot) {
        Some(PreviewSlot::Ready { image, .. }) => area.child(
            img(image.clone())
                .object_fit(ObjectFit::Contain)
                .w_full()
                .h_full(),
        ),
        Some(PreviewSlot::Failed(message)) => area.child(widgets::faint(message.clone())),
        Some(PreviewSlot::Loading) | None => area.child(widgets::faint("Готовлю изображение…")),
    };
    block = block.child(area);

    if let Some(path) = Some(summary.annotated.as_str()).filter(|path| !path.is_empty()) {
        block = block.child(widgets::faint(format!(
            "аннотированный кадр: {}",
            crate::state::short_path(path)
        )));
    }

    if summary.detections.is_empty() {
        return block.child(widgets::faint(
            "Детекций нет: попробуйте снизить порог уверенности.",
        ));
    }

    let mut table = div().flex().flex_col().gap_1();
    table = table.child(table_row(
        &["#", "класс", "score", "x1", "y1", "x2", "y2"],
        &[40.0, 130.0, 70.0, 80.0, 80.0, 80.0, 80.0],
        true,
    ));
    for (index, detection) in summary.detections.iter().take(DETECTION_LIMIT).enumerate() {
        let cells = [
            format!("{}", index + 1),
            detection.label.clone(),
            format!("{:.3}", detection.score),
            format!("{:.1}", detection.xyxy[0]),
            format!("{:.1}", detection.xyxy[1]),
            format!("{:.1}", detection.xyxy[2]),
            format!("{:.1}", detection.xyxy[3]),
        ];
        table = table.child(table_row(
            &cells,
            &[40.0, 130.0, 70.0, 80.0, 80.0, 80.0, 80.0],
            false,
        ));
    }
    if summary.detections.len() > DETECTION_LIMIT {
        table = table.child(widgets::faint(format!(
            "показаны первые {DETECTION_LIMIT} из {}",
            summary.detections.len()
        )));
    }
    block.child(
        div()
            .id("inference-detections")
            .flex()
            .flex_col()
            .gap_1()
            .max_h(px(260.))
            .overflow_y_scroll()
            .child(table),
    )
}

fn short_weights(kind: &str) -> &str {
    match kind {
        "trained" => "обученные веса",
        "pretrained" => "предобученные веса",
        "downloaded" => "скачанные веса",
        _ => "веса",
    }
}
