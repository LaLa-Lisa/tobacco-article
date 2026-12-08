//! Страница «Графики»: замеры FPS и связь скорости с точностью моделей.
//!
//! Числа читаются из `visual_app/fps_results.json` и манифестов прогонов
//! `experiments/reproductions/`. Таблица сортируется по любому столбцу, а
//! график и таблица отдают те же значения в booktabs-таблицу и pgfplots-блок.
//! PNG рисует Python-мост (matplotlib), чтобы картинка совпадала с LaTeX.

use std::path::PathBuf;

use gpui::{Context, Div, ParentElement, SharedString, Styled, div, prelude::*, px};

use crate::app::{ChartsLoad, FigureExport, VisualApp};
use crate::charts::{self, ScatterPoint};
use crate::figures::{self, ChartsData, Figure, FpsRow, FpsSort, FpsSortColumn, LatexTable};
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
                    "LaTeX — booktabs для таблицы и pgfplots для графика; PNG сохраняется \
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
    let rows = figures::sorted_fps(&data.fps, sort);
    let table = figures::fps_table(&rows, sort);
    let open = app.is_latex_open(FPS_TABLE_KEY);
    let latex = table.latex();

    let actions = latex_actions(
        app,
        FPS_TABLE_KEY,
        "Таблица",
        open,
        !data.fps.is_empty(),
        cx,
    );

    let mut body = div().flex().flex_col().gap_2();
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
    let figure = figures::fps_accuracy_figure(&data.fps, &data.accuracy);
    let key = figure.key;
    let open = app.is_latex_open(key);
    let latex = figure.latex();
    let figure_for_export = figure.clone();
    let has_data = figure.has_data();
    let missing = figures::fps_models_without_accuracy(&data.fps, &data.accuracy);

    let mut actions = latex_actions(app, key, "График", open, has_data, cx);
    if has_data {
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
        body = body.child(widgets::muted(
            "Нет пар «FPS — точность»: нужны и замер скорости, и завершённый прогон обучения.",
        ));
    } else if open {
        body = body.child(code_block(key, &latex, app, cx));
    } else {
        body = body.child(on_screen_chart(&figure));
        body = body.child(widgets::faint(format!(
            "точка — модель; X — кадров в секунду, Y — {} последнего завершённого прогона",
            figure.y_label
        )));
        let provenance = figures::accuracy_provenance(&data.fps, &data.accuracy);
        if !provenance.is_empty() {
            body = body.child(widgets::faint(format!(
                "прогоны: {}",
                provenance.join("; ")
            )));
        }
        if let Some(status) = export_status(app, key, cx) {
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
