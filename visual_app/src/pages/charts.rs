//! Страница «Графики»: таблицы и графики статьи с экспортом в LaTeX и PNG.
//!
//! Числа читаются из артефактов `experiments/` и `fps_results.json`, поэтому
//! страница не дублирует расчёты: она показывает их и отдаёт тот же набор
//! значений в booktabs-таблицу или pgfplots-график. PNG рисует Python-мост
//! (matplotlib), чтобы картинка совпадала с LaTeX-версией.

use std::path::PathBuf;

use gpui::{Context, Div, ParentElement, SharedString, Styled, div, prelude::*, px, rgb};

use crate::app::{ChartsLoad, FigureExport, VisualApp};
use crate::charts::{self, ChartSeries, ScatterPoint};
use crate::figures::{self, ChartsData, Figure, FigureKind, LatexTable};
use crate::pages::scroll_area;
use crate::state::short_path;
use crate::theme;
use crate::widgets::{self, ButtonKind};

const MONO: &str = if cfg!(windows) { "Consolas" } else { "Menlo" };

pub fn charts_page(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let container = div().flex().flex_col().flex_1().min_h_0().gap_3();
    match &app.charts.load {
        ChartsLoad::Empty | ChartsLoad::Loading => container.child(loading_card()),
        ChartsLoad::Ready(data) => ready_page(app, data, cx),
    }
}

fn loading_card() -> Div {
    div()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap_2()
        .h(px(260.))
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(widgets::muted("Читаю артефакты experiments…"))
        .child(widgets::faint(
            "Таблицы и графики собираются из сохранённых CSV и JSON",
        ))
}

fn ready_page(app: &VisualApp, data: &ChartsData, cx: &mut Context<VisualApp>) -> Div {
    let mut page = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .gap_3()
        .child(toolbar(app, cx));
    if !data.warnings.is_empty() {
        page = page.child(warnings_card(data));
    }

    let mut list = scroll_area("charts-scroll");

    list = list.child(section_header(
        "Данные",
        "Разбиение из experiments/splits: исторический набор, не baseline новой статьи.",
    ));
    if let Some(stats) = data.dataset.as_ref() {
        let table = figures::dataset_table(stats);
        list = list.child(table_card(
            app,
            "table:dataset",
            "Выборки датасета",
            figures::SPLIT_SUMMARY_PATH,
            &table,
            format!(
                "Датасет {}: {} изображений, доля выборки, боксы и группы разбиения.",
                stats.dataset, stats.images
            ),
            cx,
        ));
        list = list.child(chart_card(
            app,
            &figures::dataset_figure(stats),
            "Изображения по выборкам",
            figures::SPLIT_SUMMARY_PATH,
            cx,
        ));
    } else {
        list = list.child(empty_card(
            "Статистика датасета недоступна",
            figures::SPLIT_SUMMARY_PATH,
        ));
    }

    list = list.child(section_header(
        "Детекторы",
        "Исторический прогон на 110 изображениях: числа показывают формат таблицы, \
         а не итог новой статьи.",
    ));
    if !data.detectors.is_empty() {
        let table = figures::detector_table(&data.detectors);
        list = list.child(table_card(
            app,
            "table:detectors",
            "Сравнение детекторов",
            figures::MODEL_COMPARISON_PATH,
            &table,
            "mAP, precision и recall — из CSV; задержка — inference на изображение.",
            cx,
        ));
        list = list.child(
            div()
                .grid()
                .grid_cols(2)
                .gap_3()
                .child(chart_card(
                    app,
                    &figures::detector_quality_figure(&data.detectors),
                    "Качество детекторов",
                    figures::MODEL_COMPARISON_PATH,
                    cx,
                ))
                .child(chart_card(
                    app,
                    &figures::detector_speed_figure(&data.detectors),
                    "Качество — задержка",
                    figures::MODEL_COMPARISON_PATH,
                    cx,
                )),
        );
    } else {
        list = list.child(empty_card(
            "Сравнение детекторов недоступно",
            figures::MODEL_COMPARISON_PATH,
        ));
    }

    list = list.child(section_header(
        "Маска сорняков",
        "Абляция вариантов конвейера: HSV, защита и фильтрация контуров.",
    ));
    if !data.masks.is_empty() {
        let table = figures::mask_table(&data.masks);
        list = list.child(table_card(
            app,
            "table:masks",
            "Варианты маски",
            figures::MASK_METRICS_PATH,
            &table,
            "Пустое значение означает, что вариант ещё не оценён на эталонных масках.",
            cx,
        ));
        let figure = figures::mask_quality_figure(&data.masks);
        if figure.has_data() {
            list = list.child(chart_card(
                app,
                &figure,
                "Качество маски сорняков",
                figures::MASK_METRICS_PATH,
                cx,
            ));
        } else {
            list = list.child(empty_card(
                "Метрики маски ещё не посчитаны",
                figures::MASK_METRICS_PATH,
            ));
        }
    } else {
        list = list.child(empty_card(
            "Абляция маски недоступна",
            figures::MASK_METRICS_PATH,
        ));
    }

    list = list.child(section_header(
        "Скорость",
        "Сохранённые замеры FPS с устройствами и типом весов.",
    ));
    if !data.fps.is_empty() {
        let table = figures::fps_table(&data.fps);
        list = list.child(table_card(
            app,
            "table:fps",
            "Замеры FPS",
            figures::FPS_RESULTS_PATH,
            &table,
            "Batch size 1 после прогрева; значения разных устройств не сравнивать.",
            cx,
        ));
        list = list.child(chart_card(
            app,
            &figures::fps_figure(&data.fps),
            "FPS по моделям",
            figures::FPS_RESULTS_PATH,
            cx,
        ));
    } else {
        list = list.child(empty_card(
            "Замеры FPS отсутствуют",
            figures::FPS_RESULTS_PATH,
        ));
    }

    page.child(list)
}

fn toolbar(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let _ = app;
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
                .flex_col()
                .gap_1()
                .flex_1()
                .min_w_0()
                .child(widgets::faint(
                    "Источники: experiments/results/*.csv, experiments/splits/summary.json, \
                     visual_app/fps_results.json",
                ))
                .child(widgets::faint(
                    "LaTeX — booktabs для таблиц и pgfplots для графиков; PNG сохраняется \
                     в experiments/figures/publication",
                )),
        )
        .child(
            widgets::button("Обновить", ButtonKind::Ghost, true)
                .id("refresh-charts")
                .on_click(cx.listener(|this, _, _, cx| this.reload_charts(cx))),
        )
}

fn warnings_card(data: &ChartsData) -> Div {
    let mut card = div()
        .flex()
        .flex_col()
        .gap_1()
        .p_3()
        .rounded(px(10.))
        .bg(theme::warn_soft())
        .border_1()
        .border_color(theme::border());
    card = card.child(
        div()
            .text_xs()
            .text_color(theme::warn())
            .child("Не все источники полные"),
    );
    for warning in &data.warnings {
        card = card.child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(theme::warn()))
                .child(widgets::faint(warning.clone())),
        );
    }
    card
}

fn section_header(title: &'static str, subtitle: &'static str) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .pt_2()
        .child(
            div()
                .text_sm()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(theme::text())
                .child(title),
        )
        .child(widgets::faint(subtitle))
}

fn empty_card(title: &str, source: &str) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(widgets::muted(title.to_string()))
        .child(widgets::faint(format!("источник: {source}")))
}

fn table_card(
    app: &VisualApp,
    key: &str,
    title: &'static str,
    source: &'static str,
    table: &LatexTable,
    hint: impl Into<String>,
    cx: &mut Context<VisualApp>,
) -> Div {
    let hint: String = hint.into();
    let open = app.is_latex_open(key);
    let latex = table.latex();
    let toggle_key = key.to_string();

    let mut actions = div().flex().items_center().gap_2();
    if open && copied(app, key) {
        actions = actions.child(widgets::chip("скопировано", theme::ok(), theme::panel_soft()));
    }
    actions = actions.child(
        widgets::button(if open { "Таблица" } else { "LaTeX" }, ButtonKind::Ghost, true)
            .id(SharedString::from(format!("latex-{key}")))
            .on_click(
                cx.listener(move |this, _, _, cx| this.toggle_latex(&toggle_key, cx)),
            ),
    );

    let mut body = div().flex().flex_col().gap_2();
    if open {
        body = body.child(code_block(key, &latex, app, cx));
    } else {
        body = body.child(render_table(table));
        body = body.child(widgets::faint(hint.clone()));
    }

    div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .flex_wrap()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .flex_1()
                        .min_w_0()
                        .child(widgets::muted(title))
                        .child(widgets::faint(format!("источник: {source}"))),
                )
                .child(actions),
        )
        .child(body)
}

fn render_table(table: &LatexTable) -> Div {
    let headers: &[String] = if table.ui_header.is_empty() {
        &table.header
    } else {
        &table.ui_header
    };
    let mut container = div()
        .flex()
        .flex_col()
        .rounded(px(6.))
        .border_1()
        .border_color(theme::border())
        .overflow_hidden();
    container = container.child(table_row(headers, true));
    for (index, row) in table.rows.iter().enumerate() {
        let mut line = table_row(row, false);
        if index % 2 == 1 {
            line = line.bg(theme::panel_soft());
        }
        container = container.child(line);
    }
    container
}

fn table_row(cells: &[String], header: bool) -> Div {
    let mut row = div()
        .flex()
        .items_center()
        .gap_3()
        .px_3()
        .py_2()
        .when(header, |style| style.bg(theme::panel_soft()));
    for (index, cell) in cells.iter().enumerate() {
        let text = if header {
            widgets::faint(cell.clone())
        } else {
            div()
                .text_xs()
                .text_color(theme::text())
                .child(cell.clone())
        };
        let mut slot = if index == 0 {
            div().w(px(190.)).flex_shrink_0().flex().items_center()
        } else {
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .justify_end()
        };
        slot = slot.child(text);
        row = row.child(slot);
    }
    row
}

fn code_block(key: &str, code: &str, app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let mut lines = div().flex().flex_col();
    for line in code.lines() {
        lines = lines.child(
            div()
                .h(px(15.))
                .text_xs()
                .font_family(MONO)
                .whitespace_nowrap()
                .text_color(theme::text())
                .child(if line.is_empty() {
                    " ".to_string()
                } else {
                    line.to_string()
                }),
        );
    }
    let copied = copied(app, key);
    let key_owned = key.to_string();
    let code_owned = code.to_string();
    div()
        .flex()
        .flex_col()
        .gap_2()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(widgets::faint(format!("{} строк", code.lines().count())))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .when(copied, |style| {
                            style.child(widgets::chip(
                                "скопировано",
                                theme::ok(),
                                theme::panel_soft(),
                            ))
                        })
                        .child(
                            widgets::button("Копировать", ButtonKind::Primary, true)
                                .id(SharedString::from(format!("copy-code-{key}")))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.copy_latex(&key_owned, code_owned.clone(), cx)
                                })),
                        ),
                ),
        )
        .child(
            div()
                .id(SharedString::from(format!("code-scroll-{key}")))
                .overflow_x_scroll()
                .p_2()
                .rounded(px(6.))
                .bg(theme::panel_soft())
                .border_1()
                .border_color(theme::border())
                .child(lines),
        )
}

fn copied(app: &VisualApp, key: &str) -> bool {
    app.charts
        .copied
        .as_ref()
        .map(|(value, _)| value == key)
        .unwrap_or(false)
}

fn chart_card(
    app: &VisualApp,
    figure: &Figure,
    title: &'static str,
    source: &'static str,
    cx: &mut Context<VisualApp>,
) -> Div {
    let key = figure.key;
    let open = app.is_latex_open(key);
    let latex = figure.latex();
    let figure_for_export = figure.clone();
    let has_data = figure.has_data();

    let mut actions = div().flex().items_center().gap_2().flex_wrap();
    if open && copied(app, key) {
        actions = actions.child(widgets::chip("скопировано", theme::ok(), theme::panel_soft()));
    }
    if has_data {
        actions = actions.child(
            widgets::button(if open { "График" } else { "LaTeX" }, ButtonKind::Ghost, true)
                .id(SharedString::from(format!("latex-{key}")))
                .on_click(cx.listener(move |this, _, _, cx| this.toggle_latex(key, cx))),
        );
        actions = actions.child(
            widgets::button("Скачать PNG", ButtonKind::Primary, true)
                .id(SharedString::from(format!("png-{key}")))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.save_chart(figure_for_export.clone(), cx)
                })),
        );
    }

    let mut body = div().flex().flex_col().gap_2();
    if !has_data {
        body = body.child(widgets::faint(
            "Числовых значений для графика нет: вариант ещё не оценён.",
        ));
    } else if open {
        body = body.child(code_block(key, &latex, app, cx));
    } else {
        body = body.child(on_screen_chart(figure));
        if let Some(status) = export_status(app, key, cx) {
            body = body.child(status);
        }
    }

    div()
        .flex()
        .flex_col()
        .justify_between()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .flex_wrap()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .flex_1()
                        .min_w_0()
                        .child(widgets::muted(title))
                        .child(widgets::faint(format!("источник: {}", short_path(source)))),
                )
                .child(actions),
        )
        .child(body)
}

fn on_screen_chart(figure: &Figure) -> Div {
    match figure.kind {
        FigureKind::Scatter => charts::scatter_chart(
            "",
            "",
            figure
                .points
                .iter()
                .map(|point| ScatterPoint {
                    x: point.x,
                    y: point.y,
                    label: point.label.clone(),
                })
                .collect(),
            figure.x_label.clone(),
            figure.y_label.clone(),
            figure.decimals,
            figure.y_range,
        ),
        FigureKind::Bar | FigureKind::GroupedBar => {
            let series: Vec<ChartSeries> = figure
                .series
                .iter()
                .map(|series| {
                    ChartSeries::new(
                        series.label.clone(),
                        hex_color(&series.color),
                        series
                            .values
                            .iter()
                            .map(|value| value.unwrap_or(f64::NAN))
                            .collect(),
                    )
                })
                .collect();
            charts::bar_chart(
                "",
                "",
                figure.categories.clone(),
                series,
                figure.x_label.clone(),
                figure.decimals,
                figure.y_range,
            )
        }
    }
}

fn export_status(app: &VisualApp, key: &str, cx: &mut Context<VisualApp>) -> Option<Div> {
    match app.charts.figures.get(key) {
        None => None,
        Some(FigureExport::Pending) => Some(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(theme::warn()))
                .child(widgets::faint("рисую PNG через matplotlib…")),
        ),
        Some(FigureExport::Done(path)) => {
            let path: PathBuf = path.clone();
            let label = short_path(&path.to_string_lossy());
            Some(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(widgets::dot(theme::ok()))
                    .child(widgets::faint(format!("сохранено: {label}")))
                    .child(
                        widgets::button("Открыть", ButtonKind::Ghost, true)
                            .id(SharedString::from(format!("open-{key}")))
                            .on_click(cx.listener(move |_, _, _, cx| {
                                cx.open_with_system(&path);
                            })),
                    ),
            )
        }
        Some(FigureExport::Failed(message)) => Some(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(theme::bad()))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::bad())
                        .child(message.clone()),
                ),
        ),
    }
}

fn hex_color(hex: &str) -> gpui::Rgba {
    let value = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap_or(0x8b7cf5);
    rgb(value)
}
