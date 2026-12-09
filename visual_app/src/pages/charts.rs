//! Страница «Графики»: замеры FPS и связь скорости с точностью моделей.
//!
//! Числа читаются из `visual_app/fps_results.json` и манифестов прогонов
//! `experiments/reproductions/`. Таблица сортируется по любому столбцу, а
//! график и таблица отдают те же значения в booktabs-таблицу и pgfplots-блок.
//! Для каждой модели можно выбрать конкретный замер FPS и прогон обучения:
//! кнопка карточки открывает таблицу с читаемыми параметрами вариантов.
//! PNG рисует Python-мост (matplotlib), PGF пишется из готового pgfplots-кода.

use std::path::PathBuf;

use gpui::{Context, Div, ParentElement, SharedString, Styled, div, prelude::*, px};

use crate::app::{ChartCard, ChartSelection, ChartsLoad, FigureExport, VisualApp};
use crate::charts::{self, ScatterPoint};
use crate::figures::{
    self, AccuracyRow, ChartsData, Figure, FpsRow, FpsSort, FpsSortColumn, LatexTable,
};
use crate::pages::scroll_area;
use crate::state::short_path;
use crate::theme;
use crate::widgets::{self, ButtonKind};

const MONO: &str = if cfg!(windows) { "Consolas" } else { "Menlo" };
const FPS_TABLE_KEY: &str = "table:fps";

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
        .child(widgets::muted("Читаю замеры FPS и манифесты прогонов…"))
        .child(widgets::faint(
            "Таблица и график собираются из сохранённых JSON",
        ))
}

fn ready_page(app: &VisualApp, data: &ChartsData, cx: &mut Context<VisualApp>) -> Div {
    let mut page = div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .gap_3()
        .child(toolbar(cx));
    if !data.warnings.is_empty() {
        page = page.child(warnings_card(data));
    }

    let mut list = scroll_area("charts-scroll");
    list = list.child(fps_card(app, data, cx));
    list = list.child(accuracy_card(app, data, cx));
    page.child(list)
}

fn toolbar(cx: &mut Context<VisualApp>) -> Div {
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
                    "Источники: visual_app/fps_results.json и \
                     experiments/reproductions/*/manifest.json",
                ))
                .child(widgets::faint(
                    "LaTeX — booktabs для таблицы и pgfplots для графика; PNG и PGF \
                     сохраняются в experiments/figures/publication",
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

/// Заголовок карточки: название, источник и действия справа.
fn card_header(title: &'static str, source: String, actions: Div) -> Div {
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
                .child(widgets::faint(source)),
        )
        .child(actions)
}

fn card(header: Div, body: Div) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(header)
        .child(body)
}

fn latex_actions(
    app: &VisualApp,
    key: &'static str,
    open_label: &'static str,
    open: bool,
    enabled: bool,
    cx: &mut Context<VisualApp>,
) -> Div {
    let mut actions = div().flex().items_center().gap_2().flex_wrap();
    if open && copied(app, key) {
        actions = actions.child(widgets::chip(
            "скопировано",
            theme::ok(),
            theme::panel_soft(),
        ));
    }
    if enabled {
        actions = actions.child(
            widgets::button(
                if open { open_label } else { "LaTeX" },
                ButtonKind::Ghost,
                true,
            )
            .id(SharedString::from(format!("latex-{key}")))
            .on_click(cx.listener(move |this, _, _, cx| this.toggle_latex(key, cx))),
        );
    }
    actions
}

// --- таблица FPS ---

fn fps_card(app: &VisualApp, data: &ChartsData, cx: &mut Context<VisualApp>) -> Div {
    let sort: FpsSort = app.charts.fps_sort;
    let selection = app.charts.selection(ChartCard::Fps);
    let selected = figures::selected_fps(&data.fps, &selection.measurements);
    let rows = figures::sorted_fps(&selected, sort);
    let table = figures::fps_table(&rows, sort);
    let open = app.is_latex_open(FPS_TABLE_KEY);
    let picker_open = app.charts.picker_open(ChartCard::Fps);
    let latex = table.latex();

    let mut actions = div().flex().items_center().gap_2().flex_wrap();
    if !data.fps.is_empty() {
        actions = actions.child(
            widgets::button(
                if picker_open {
                    "Скрыть выбор"
                } else {
                    "Выбрать замеры"
                },
                ButtonKind::Ghost,
                true,
            )
            .id("fps-picker-toggle")
            .on_click(cx.listener(|this, _, _, cx| {
                this.toggle_chart_picker(ChartCard::Fps, cx)
            })),
        );
    }
    actions = actions.child(latex_actions(
        app,
        FPS_TABLE_KEY,
        "Таблица",
        open,
        !data.fps.is_empty(),
        cx,
    ));

    let mut body = div().flex().flex_col().gap_2();
    if picker_open {
        body = body.child(fps_picker(data, selection, cx));
    }
    if data.fps.is_empty() {
        body = body.child(widgets::muted(
            "Замеров FPS нет: выполните их на вкладке «Замер FPS».",
        ));
    } else if open {
        body = body.child(code_block(FPS_TABLE_KEY, &latex, app, cx));
    } else {
        body = body.child(sortable_table(app, &rows, &table, cx));
        body = body.child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .flex_wrap()
                .child(widgets::faint(
                    "Нажмите заголовок столбца, чтобы отсортировать; повторный клик меняет направление.",
                ))
                .child(widgets::faint(
                    "Batch size 1 после прогрева; значения разных устройств не сравнивать.",
                )),
        );
    }

    card(
        card_header(
            "Замеры FPS",
            format!(
                "источник: {} · {} моделей",
                figures::FPS_RESULTS_PATH,
                data.fps.len()
            ),
            actions,
        ),
        body,
    )
}

fn card_key(card: ChartCard) -> &'static str {
    match card {
        ChartCard::Fps => "fps",
        ChartCard::Accuracy => "accuracy",
    }
}

fn picker_header(
    card: ChartCard,
    title: &'static str,
    note: &'static str,
    cx: &mut Context<VisualApp>,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_2()
        .flex_wrap()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .flex_1()
                .min_w_0()
                .child(widgets::muted(title))
                .child(widgets::faint(note)),
        )
        .child(
            widgets::button("Сбросить", ButtonKind::Ghost, true)
                .id(SharedString::from(format!("reset-picker-{}", card_key(card))))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.reset_chart_selection(card, cx)
                })),
        )
}

fn picker_row(model: &str, note: String, groups: Div) -> Div {
    div()
        .flex()
        .items_start()
        .gap_3()
        .p_2()
        .border_b_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .w(px(145.))
                .flex_shrink_0()
                .child(
                    div()
                        .text_sm()
                        .text_color(theme::text())
                        .child(model.to_string()),
                )
                .child(widgets::faint(note)),
        )
        .child(groups)
}

fn options_group(label: &'static str, options: Div) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .flex_1()
        .min_w(px(300.))
        .child(widgets::faint(label))
        .child(options)
}

/// Один вариант выбора: читаемая подпись и подробности вместо имени прогона.
fn choice_card(
    id: String,
    active: bool,
    title: String,
    details: String,
    on_click: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> gpui::Stateful<Div> {
    div()
        .id(SharedString::from(id))
        .flex()
        .flex_col()
        .gap_1()
        .w(px(285.))
        .min_w_0()
        .p_2()
        .rounded(px(7.))
        .border_1()
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .bg(if active {
            theme::accent_soft()
        } else {
            theme::panel()
        })
        .cursor_pointer()
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click(on_click)
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::checkbox(active))
                .child(
                    div()
                        .text_xs()
                        .text_color(if active {
                            theme::text()
                        } else {
                            theme::muted()
                        })
                        .child(title),
                ),
        )
        .child(widgets::faint(details).whitespace_normal())
}

fn fps_picker(
    data: &ChartsData,
    selection: &ChartSelection,
    cx: &mut Context<VisualApp>,
) -> Div {
    let mut rows = div().flex().flex_col();
    for row in &data.fps {
        let count = row.history.len();
        let chosen = selection
            .measurements
            .get(&row.model)
            .copied()
            .unwrap_or(0)
            .min(count.saturating_sub(1));
        let mut options = div().flex().flex_wrap().gap_2();
        for (index, measurement) in row.history.iter().enumerate() {
            let model = row.model.clone();
            options = options.child(choice_card(
                format!("fps-choice-{}-{index}", row.model),
                index == chosen,
                figures::fps_measurement_title(measurement),
                figures::fps_measurement_details(measurement),
                cx.listener(move |this, _, _, cx| {
                    this.select_chart_measurement(ChartCard::Fps, model.clone(), index, cx)
                }),
            ));
        }
        if count == 0 {
            options = options.child(widgets::faint("сохранённых замеров нет"));
        }
        rows = rows.child(picker_row(
            &row.model,
            format!("замеров: {count}"),
            options,
        ));
    }
    div()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .rounded(px(8.))
        .bg(theme::panel_soft())
        .border_1()
        .border_color(theme::border())
        .child(picker_header(
            ChartCard::Fps,
            "Замеры FPS по моделям",
            "Отмеченный замер попадает в таблицу и booktabs-код; по умолчанию — самый новый.",
            cx,
        ))
        .child(rows)
}

fn accuracy_picker(
    data: &ChartsData,
    selection: &ChartSelection,
    cx: &mut Context<VisualApp>,
) -> Div {
    // Сначала модели с замером FPS, затем прогоны без замера: так видно,
    // почему модель не попала на график.
    let mut entries: Vec<(String, Option<&FpsRow>, Option<&AccuracyRow>)> = data
        .fps
        .iter()
        .map(|row| {
            (
                row.model.clone(),
                Some(row),
                figures::accuracy_for(&row.model, &data.accuracy),
            )
        })
        .collect();
    for row in &data.accuracy {
        let known = entries
            .iter()
            .any(|(_, _, accuracy)| accuracy.map(|found| found.model == row.model).unwrap_or(false));
        if !known {
            entries.push((row.model.clone(), None, Some(row)));
        }
    }

    let mut rows = div().flex().flex_col();
    for (model, fps_row, accuracy_row) in entries {
        let mut fps_options = div().flex().flex_wrap().gap_2();
        if let Some(row) = fps_row {
            let count = row.history.len();
            let chosen = selection
                .measurements
                .get(&row.model)
                .copied()
                .unwrap_or(0)
                .min(count.saturating_sub(1));
            for (index, measurement) in row.history.iter().enumerate() {
                let model = row.model.clone();
                fps_options = fps_options.child(choice_card(
                    format!("accuracy-fps-{}-{index}", row.model),
                    index == chosen,
                    figures::fps_measurement_title(measurement),
                    figures::fps_measurement_details(measurement),
                    cx.listener(move |this, _, _, cx| {
                        this.select_chart_measurement(
                            ChartCard::Accuracy,
                            model.clone(),
                            index,
                            cx,
                        )
                    }),
                ));
            }
        } else {
            fps_options = fps_options.child(widgets::faint("замера FPS нет"));
        }

        let mut run_options = div().flex().flex_wrap().gap_2();
        if let Some(row) = accuracy_row {
            let stored = selection.runs.get(&row.model).map(String::as_str);
            let chosen = stored
                .filter(|name| row.runs.iter().any(|choice| &choice.run == *name))
                .unwrap_or(&row.run);
            for (index, choice) in row.runs.iter().enumerate() {
                let model = row.model.clone();
                let run = choice.run.clone();
                run_options = run_options.child(choice_card(
                    format!("accuracy-run-{}-{index}", row.model),
                    choice.run == chosen,
                    figures::run_choice_title(choice),
                    figures::run_choice_details(choice),
                    cx.listener(move |this, _, _, cx| {
                        this.select_chart_run(ChartCard::Accuracy, model.clone(), run.clone(), cx)
                    }),
                ));
            }
            if row.runs.is_empty() {
                run_options = run_options.child(widgets::faint("завершённых прогонов нет"));
            }
        } else {
            run_options = run_options.child(widgets::faint("завершённых прогонов нет"));
        }

        rows = rows.child(picker_row(
            &model,
            String::new(),
            div()
                .flex()
                .items_start()
                .gap_3()
                .flex_1()
                .min_w_0()
                .child(options_group("Замер FPS", fps_options))
                .child(options_group("Прогон обучения", run_options)),
        ));
    }

    div()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .rounded(px(8.))
        .bg(theme::panel_soft())
        .border_1()
        .border_color(theme::border())
        .child(picker_header(
            ChartCard::Accuracy,
            "Замер и прогон для каждой модели",
            "Выбор меняет точку на графике, подписи, LaTeX, PNG и PGF; по умолчанию — самые новые.",
            cx,
        ))
        .child(rows)
}

fn sortable_table(
    app: &VisualApp,
    rows: &[FpsRow],
    table: &LatexTable,
    cx: &mut Context<VisualApp>,
) -> Div {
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
    container = container.child(sortable_header(app, headers, cx));
    for (index, row) in rows.iter().enumerate() {
        let mut line = table_row(&fps_cells(row));
        if index % 2 == 1 {
            line = line.bg(theme::panel_soft());
        }
        container = container.child(line);
    }
    container
}

fn fps_cells(row: &FpsRow) -> Vec<String> {
    vec![
        row.model.clone(),
        figures::metric_cell(row.fps, 1),
        figures::metric_cell(row.median_ms, 2),
        figures::metric_cell(row.p95_ms, 2),
        if row.device.is_empty() {
            "---".into()
        } else {
            row.device.clone()
        },
        figures::weights_label(&row.weights_kind),
        figures::short_time(&row.measured_at),
    ]
}

fn sortable_header(app: &VisualApp, headers: &[String], cx: &mut Context<VisualApp>) -> Div {
    let sort = app.charts.fps_sort;
    let mut row = div()
        .flex()
        .items_center()
        .gap_3()
        .px_3()
        .py_2()
        .bg(theme::panel_soft());
    for (index, label) in headers.iter().enumerate() {
        let Some(column) = FpsSortColumn::from_index(index) else {
            continue;
        };
        let active = sort.column == column;
        let mut slot = div()
            .flex()
            .items_center()
            .gap_1()
            .cursor_pointer()
            .id(SharedString::from(format!("fps-sort-{index}")))
            .on_click(cx.listener(move |this, _, _, cx| this.toggle_fps_sort(column, cx)));
        slot = if index == 0 {
            slot.w(px(190.)).flex_shrink_0()
        } else {
            slot.flex_1().min_w_0().justify_end()
        };
        slot = slot.child(if active {
            div()
                .text_xs()
                .text_color(theme::accent())
                .child(label.clone())
        } else {
            widgets::faint(label.clone())
        });
        if active {
            slot = slot.child(
                div()
                    .text_xs()
                    .text_color(theme::accent())
                    .child(if sort.descending { "↓" } else { "↑" }),
            );
        }
        row = row.child(slot);
    }
    row
}

fn table_row(cells: &[String]) -> Div {
    let mut row = div().flex().items_center().gap_3().px_3().py_2();
    for (index, cell) in cells.iter().enumerate() {
        let text = div()
            .text_xs()
            .text_color(theme::text())
            .child(cell.clone());
        let slot = if index == 0 {
            div()
                .w(px(190.))
                .flex_shrink_0()
                .flex()
                .items_center()
                .child(text)
        } else {
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .justify_end()
                .child(text)
        };
        row = row.child(slot);
    }
    row
}

// --- график «FPS — точность» ---

fn accuracy_card(app: &VisualApp, data: &ChartsData, cx: &mut Context<VisualApp>) -> Div {
    let selection = app.charts.selection(ChartCard::Accuracy);
    let fps = figures::selected_fps(&data.fps, &selection.measurements);
    let accuracy = figures::selected_accuracy(&data.accuracy, &selection.runs);
    let figure = figures::fps_accuracy_figure(&fps, &accuracy);
    let key = figure.key;
    let open = app.is_latex_open(key);
    let picker_open = app.charts.picker_open(ChartCard::Accuracy);
    let latex = figure.latex();
    let figure_for_png = figure.clone();
    let figure_for_pgf = figure.clone();
    let has_data = figure.has_data();
    let missing = figures::fps_models_without_accuracy(&fps, &accuracy);

    let mut actions = div().flex().items_center().gap_2().flex_wrap();
    if !data.fps.is_empty() || !data.accuracy.is_empty() {
        actions = actions.child(
            widgets::button(
                if picker_open {
                    "Скрыть выбор"
                } else {
                    "Выбрать прогоны"
                },
                ButtonKind::Ghost,
                true,
            )
            .id("accuracy-picker-toggle")
            .on_click(cx.listener(|this, _, _, cx| {
                this.toggle_chart_picker(ChartCard::Accuracy, cx)
            })),
        );
    }
    actions = actions.child(latex_actions(app, key, "График", open, has_data, cx));
    if has_data {
        actions = actions.child(
            widgets::button("Скачать PNG", ButtonKind::Primary, true)
                .id(SharedString::from(format!("png-{key}")))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.save_chart(figure_for_png.clone(), cx)
                })),
        );
        actions = actions.child(
            widgets::button("Скачать PGF", ButtonKind::Ghost, true)
                .id(SharedString::from(format!("pgf-{key}")))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.save_chart_pgf(figure_for_pgf.clone(), cx)
                })),
        );
    }

    let mut body = div().flex().flex_col().gap_2();
    if picker_open {
        body = body.child(accuracy_picker(data, selection, cx));
    }
    if !has_data {
        body = body.child(widgets::muted(
            "Нет пар «FPS — точность»: нужны и замер скорости, и завершённый прогон обучения.",
        ));
    } else if open {
        body = body.child(code_block(key, &latex, app, cx));
    } else {
        body = body.child(on_screen_chart(&figure));
        body = body.child(widgets::faint(format!(
            "точка — модель; X — кадров в секунду, Y — {} выбранного прогона",
            figure.y_label
        )));
        let provenance = figures::accuracy_provenance(&fps, &accuracy);
        if !provenance.is_empty() {
            body = body.child(widgets::faint(format!(
                "прогоны: {}",
                provenance.join("; ")
            )));
        }
        if let Some(status) =
            export_status(app, key, "рисую PNG через matplotlib…", cx)
        {
            body = body.child(status);
        }
        let pgf_key = format!("pgf:{key}");
        if let Some(status) = export_status(app, &pgf_key, "сохраняю PGF…", cx) {
            body = body.child(status);
        }
    }
    if !missing.is_empty() {
        body = body.child(widgets::faint(format!(
            "без точности: {}",
            missing.join(", ")
        )));
    }

    card(
        card_header(
            "FPS и точность",
            format!(
                "источник: {} и experiments/reproductions/*/manifest.json",
                figures::FPS_RESULTS_PATH
            ),
            actions,
        ),
        body,
    )
}

fn on_screen_chart(figure: &Figure) -> Div {
    charts::scatter_chart(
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
        figure.x_decimals,
        figure.y_decimals,
        figure.y_range,
    )
}

// --- LaTeX-код и выгрузка PNG ---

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

fn export_status(
    app: &VisualApp,
    key: &str,
    pending: &'static str,
    cx: &mut Context<VisualApp>,
) -> Option<Div> {
    match app.charts.figures.get(key) {
        None => None,
        Some(FigureExport::Pending) => Some(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(theme::warn()))
                .child(widgets::faint(pending)),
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
