//! Небольшие графики на canvas: история FPS и кривые обучения.
//!
//! Текст (подписи осей и легенда) рисуется обычными элементами, а canvas
//! заполняет область под кривой и точки. Нормировка вынесена в чистые функции,
//! чтобы её можно было проверить без окна.

use gpui::{
    Bounds, Div, Path, Rgba, SharedString, Styled, canvas, div, fill, point, prelude::*, px, size,
};

use crate::theme;
use crate::widgets;

/// Одна кривая: подпись, цвет и значения по порядку (эпохи или замеры).
#[derive(Clone, Debug)]
pub struct ChartSeries {
    pub label: String,
    pub color: Rgba,
    pub values: Vec<f64>,
}

impl ChartSeries {
    pub fn new(label: impl Into<String>, color: Rgba, values: Vec<f64>) -> Self {
        Self {
            label: label.into(),
            color,
            values,
        }
    }

    fn last_value(&self) -> Option<f64> {
        self.values.iter().rev().copied().find(|value| value.is_finite())
    }
}

#[derive(Clone)]
struct LineData {
    color: Rgba,
    values: Vec<f64>,
}

struct PixelLine {
    color: Rgba,
    points: Vec<(f32, f32)>,
}

/// Подпись оси X: название величины и метки для точек ряда.
#[derive(Clone, Debug, Default)]
pub struct ChartXAxis {
    pub title: String,
    pub labels: Vec<String>,
}

impl ChartXAxis {
    /// Ось эпох обучения: метки берутся из `results.csv`, недостающие
    /// заполняются порядковыми номерами.
    pub fn epochs(epoch_labels: &[f64]) -> Self {
        Self {
            title: "эпоха".into(),
            labels: epoch_labels
                .iter()
                .map(|value| format!("{value:.0}"))
                .collect(),
        }
    }

    /// Ось с готовыми метками, например временем замеров.
    pub fn labelled(title: impl Into<String>, labels: Vec<String>) -> Self {
        Self {
            title: title.into(),
            labels,
        }
    }

    fn label_at(&self, index: usize) -> String {
        self.labels
            .get(index)
            .cloned()
            .unwrap_or_else(|| format!("{}", index + 1))
    }

    /// Три метки под графиком: начало, середина и конец ряда.
    pub fn ticks(&self, points: usize) -> [String; 3] {
        if points <= 1 {
            // Одна точка стоит у левого края: дублировать её подпись не нужно.
            return [self.label_at(0), String::new(), String::new()];
        }
        [
            self.label_at(0),
            self.label_at((points - 1) / 2),
            self.label_at(points - 1),
        ]
    }
}

/// График с подписями осей, легендой и площадью под кривыми.
pub fn chart(
    title: impl Into<SharedString>,
    hint: impl Into<SharedString>,
    series: Vec<ChartSeries>,
    decimals: usize,
    x: ChartXAxis,
) -> Div {
    let block = div()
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
                .gap_2()
                .child(widgets::muted(title))
                .child(widgets::faint(hint)),
        );

    let drawable: Vec<ChartSeries> = series
        .into_iter()
        .filter(|series| {
            series
                .values
                .iter()
                .filter(|value| value.is_finite())
                .count()
                >= 1
        })
        .collect();
    if drawable.is_empty() {
        return block.child(widgets::faint("Нет данных для графика"));
    }

    let (minimum, maximum) = axis_range(&drawable);
    let middle = (minimum + maximum) / 2.0;
    let points = drawable
        .iter()
        .map(|series| series.values.len())
        .max()
        .unwrap_or(0);

    let mut legend = div().flex().items_center().gap_3().flex_wrap();
    for series in &drawable {
        let mut item = div()
            .flex()
            .items_center()
            .gap_1()
            .child(widgets::dot(series.color))
            .child(widgets::faint(series.label.clone()));
        if let Some(value) = series.last_value() {
            item = item.child(widgets::muted(format_number(value, decimals)));
        }
        legend = legend.child(item);
    }

    let lines: Vec<LineData> = drawable
        .iter()
        .map(|series| LineData {
            color: series.color,
            values: series.values.clone(),
        })
        .collect();
    let canvas_lines = lines.clone();
    let plot = div()
        .flex_1()
        .h(px(124.))
        .rounded(px(6.))
        .bg(theme::panel_soft())
        .overflow_hidden()
        .child(
            canvas(
                move |_bounds, _window, _cx| -> Vec<PixelLine> {
                    canvas_lines
                        .iter()
                        .map(|line| PixelLine {
                            color: line.color,
                            points: normalized_points(&line.values, minimum, maximum),
                        })
                        .collect()
                },
                move |bounds, lines, window, _cx| {
                    for fraction in [0.0f32, 0.5, 1.0] {
                        let y = bounds.bottom() - bounds.size.height * fraction;
                        window.paint_quad(fill(
                            Bounds {
                                origin: point(bounds.left(), y),
                                size: size(bounds.size.width, px(1.)),
                            },
                            theme::border(),
                        ));
                    }
                    for line in lines {
                        // Площадь под кривой рисуется трапециями по сегментам:
                        // заливка одного длинного контура веером из первой точки
                        // даёт большие треугольники поверх соседних сегментов.
                        for pair in line.points.windows(2) {
                            let (x0, y0) = pair[0];
                            let (x1, y1) = pair[1];
                            let left0 = bounds.left() + bounds.size.width * x0;
                            let left1 = bounds.left() + bounds.size.width * x1;
                            let top0 = bounds.bottom() - bounds.size.height * y0;
                            let top1 = bounds.bottom() - bounds.size.height * y1;
                            let mut path = Path::new(point(left0, top0));
                            path.line_to(point(left1, top1));
                            path.line_to(point(left1, bounds.bottom()));
                            path.line_to(point(left0, bounds.bottom()));
                            window.paint_path(path, with_alpha(line.color, 0.16));
                        }
                        let total = line.points.len();
                        for (index, (x, y)) in line.points.iter().enumerate() {
                            let center = point(
                                bounds.left() + bounds.size.width * *x,
                                bounds.bottom() - bounds.size.height * *y,
                            );
                            let dot = if index + 1 == total {
                                5.0
                            } else if total <= 40 {
                                3.0
                            } else {
                                continue;
                            };
                            window.paint_quad(fill(
                                Bounds {
                                    origin: point(
                                        center.x - px(dot / 2.0),
                                        center.y - px(dot / 2.0),
                                    ),
                                    size: size(px(dot), px(dot)),
                                },
                                line.color,
                            ));
                        }
                    }
                },
            )
            .w_full()
            .h(px(124.)),
        );

    let ticks = x.ticks(points);
    let mut bottom = block
        .child(legend)
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .justify_between()
                        .items_end()
                        .w(px(48.))
                        .h(px(124.))
                        .child(widgets::faint(format_number(maximum, decimals)))
                        .child(widgets::faint(format_number(middle, decimals)))
                        .child(widgets::faint(format_number(minimum, decimals))),
                )
                .child(plot),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(div().flex_none().w(px(48.)))
                .child(
                    div()
                        .flex()
                        .flex_1()
                        .items_center()
                        .justify_between()
                        .child(widgets::faint(ticks[0].clone()))
                        .child(widgets::faint(ticks[1].clone()))
                        .child(widgets::faint(ticks[2].clone())),
                )
                .child(div().flex_none().w(px(48.))),
        );
    if !x.title.is_empty() {
        bottom = bottom.child(
            div()
                .flex()
                .items_center()
                .justify_center()
                .child(widgets::faint(format!("ось X · {}", x.title))),
        );
    }
    bottom
}

/// Столбики по категориям: одна колонка на категорию, внутри — серии.
///
/// Отдельно от `chart`, потому что площадь под кривой для сравнения метрик
/// почти единичных величин сливается в одно пятно; столбики читаются лучше.
pub fn bar_chart(
    title: impl Into<SharedString>,
    hint: impl Into<SharedString>,
    categories: Vec<String>,
    series: Vec<ChartSeries>,
    x_title: impl Into<String>,
    decimals: usize,
    y_range: Option<(f64, f64)>,
) -> Div {
    let title = title.into();
    let hint = hint.into();
    let x_title = x_title.into();
    let mut block = div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border());
    if !title.is_empty() || !hint.is_empty() {
        block = block.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(widgets::muted(title))
                .child(widgets::faint(hint)),
        );
    }

    let series: Vec<ChartSeries> = series
        .into_iter()
        .filter(|series| series.values.iter().any(|value| value.is_finite()))
        .collect();
    if categories.is_empty() || series.is_empty() {
        return block.child(widgets::faint("Нет данных для графика"));
    }
    let (minimum, maximum) = bar_range(&series, y_range);

    let mut legend = div().flex().items_center().gap_3().flex_wrap();
    for line in &series {
        let mut item = div()
            .flex()
            .items_center()
            .gap_1()
            .child(widgets::dot(line.color))
            .child(widgets::faint(line.label.clone()));
        legend = legend.child(item);
    }

    let mut bars: Vec<(f32, f32, f64, Rgba)> = Vec::new();
    let geometry = bar_geometry(categories.len(), series.len());
    for (series_index, line) in series.iter().enumerate() {
        let Some(slots) = geometry.get(series_index) else {
            continue;
        };
        for (category, (x, width)) in slots.iter().enumerate() {
            let Some(value) = line.values.get(category) else {
                continue;
            };
            if value.is_finite() {
                bars.push((*x, *width, *value, line.color));
            }
        }
    }

    let canvas_bars = bars.clone();
    let plot = div()
        .flex_1()
        .h(px(150.))
        .rounded(px(6.))
        .bg(theme::panel_soft())
        .overflow_hidden()
        .child(
            canvas(
                move |_bounds, _window, _cx| -> Vec<(f32, f32, f64, Rgba)> {
                    canvas_bars.clone()
                },
                move |bounds, bars, window, _cx| {
                    for fraction in [0.0f32, 0.5, 1.0] {
                        let y = bounds.bottom() - bounds.size.height * fraction;
                        window.paint_quad(fill(
                            Bounds {
                                origin: point(bounds.left(), y),
                                size: size(bounds.size.width, px(1.)),
                            },
                            theme::border(),
                        ));
                    }
                    let span = (maximum - minimum).max(f64::EPSILON);
                    for (x, width, value, color) in bars {
                        if !value.is_finite() {
                            continue;
                        }
                        let fraction =
                            (((value - minimum) / span).clamp(0.0, 1.0)) as f32;
                        let left = bounds.left() + bounds.size.width * x;
                        let bar_width = bounds.size.width * width;
                        window.paint_quad(fill(
                            Bounds {
                                origin: point(
                                    left,
                                    bounds.bottom() - bounds.size.height * fraction,
                                ),
                                size: size(bar_width, bounds.size.height * fraction),
                            },
                            with_alpha(color, 0.85),
                        ));
                    }
                },
            )
            .w_full()
            .h(px(150.)),
        );

    let mut bottom = block
        .child(legend)
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .justify_between()
                        .items_end()
                        .w(px(48.))
                        .h(px(150.))
                        .child(widgets::faint(format_number(maximum, decimals)))
                        .child(widgets::faint(format_number(
                            (minimum + maximum) / 2.0,
                            decimals,
                        )))
                        .child(widgets::faint(format_number(minimum, decimals))),
                )
                .child(plot),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(div().flex_none().w(px(48.)))
                .child({
                    let mut labels = div().flex().flex_1().items_center();
                    if categories.len() <= 6 {
                        for category in &categories {
                            labels = labels.child(
                                div()
                                    .flex_1()
                                    .flex()
                                    .justify_center()
                                    .child(widgets::faint(category.clone())),
                            );
                        }
                    } else {
                        labels = labels.justify_between()
                            .child(widgets::faint(categories.first().cloned().unwrap_or_default()))
                            .child(widgets::faint(
                                categories
                                    .get(categories.len() / 2)
                                    .cloned()
                                    .unwrap_or_default(),
                            ))
                            .child(widgets::faint(categories.last().cloned().unwrap_or_default()));
                    }
                    labels
                }),
        );
    bottom = bottom.child(
        div()
            .flex()
            .items_center()
            .justify_center()
            .child(widgets::faint(format!("ось X · {x_title}"))),
    );
    bottom
}

/// Доли ширины для столбиков: `categories × series` пар (начало, ширина).
pub fn bar_geometry(categories: usize, series: usize) -> Vec<Vec<(f32, f32)>> {
    if categories == 0 || series == 0 {
        return Vec::new();
    }
    let group = 1.0 / categories as f32;
    let slot = group * 0.78 / series as f32;
    let offset = (group - slot * series as f32) / 2.0;
    (0..series)
        .map(|series_index| {
            (0..categories)
                .map(|category| {
                    (
                        category as f32 * group + offset + series_index as f32 * slot,
                        slot,
                    )
                })
                .collect()
        })
        .collect()
}

/// Диапазон оси Y для столбиков: явные границы или 0…максимум с запасом.
pub fn bar_range(series: &[ChartSeries], range: Option<(f64, f64)>) -> (f64, f64) {
    if let Some((low, high)) = range {
        if high > low {
            return (low, high);
        }
    }
    let mut maximum: f64 = 0.0;
    for line in series {
        for value in &line.values {
            if value.is_finite() {
                maximum = maximum.max(*value);
            }
        }
    }
    if maximum <= 0.0 {
        (0.0, 1.0)
    } else {
        (0.0, maximum * 1.15)
    }
}

/// Точка диаграммы рассеяния: две величины и подпись (например, модель).
#[derive(Clone, Debug)]
pub struct ScatterPoint {
    pub x: f64,
    pub y: f64,
    pub label: String,
}

/// Диаграмма рассеяния: точки на плоскости и список подписей под ней.
///
/// Используется для компромисса «качество — задержка»: одна точка на модель,
/// подписи перечислены под графиком, потому что текст поверх canvas не рисуется.
pub fn scatter_chart(
    title: impl Into<SharedString>,
    hint: impl Into<SharedString>,
    points: Vec<ScatterPoint>,
    x_title: impl Into<String>,
    y_title: impl Into<String>,
    decimals: usize,
    y_range: Option<(f64, f64)>,
) -> Div {
    let title = title.into();
    let hint = hint.into();
    let x_title = x_title.into();
    let y_title = y_title.into();
    let mut block = div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border());
    if !title.is_empty() || !hint.is_empty() {
        block = block.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(widgets::muted(title))
                .child(widgets::faint(hint)),
        );
    }

    let points: Vec<ScatterPoint> = points
        .into_iter()
        .filter(|point| point.x.is_finite() && point.y.is_finite())
        .collect();
    if points.is_empty() {
        return block.child(widgets::faint("Нет данных для графика"));
    }
    let (x_min, x_max) = scatter_range(points.iter().map(|point| point.x));
    let (y_min, y_max) = y_range
        .filter(|(low, high)| high > low)
        .unwrap_or_else(|| scatter_range(points.iter().map(|point| point.y)));
    let normalized = normalized_scatter(&points, x_min, x_max, y_min, y_max);

    let drawable = normalized.clone();
    let plot = div()
        .flex_1()
        .h(px(150.))
        .rounded(px(6.))
        .bg(theme::panel_soft())
        .overflow_hidden()
        .child(
            canvas(
                move |_bounds, _window, _cx| -> Vec<(f32, f32)> { drawable.clone() },
                move |bounds, dots, window, _cx| {
                    for fraction in [0.0f32, 0.5, 1.0] {
                        let y = bounds.bottom() - bounds.size.height * fraction;
                        window.paint_quad(fill(
                            Bounds {
                                origin: point(bounds.left(), y),
                                size: size(bounds.size.width, px(1.)),
                            },
                            theme::border(),
                        ));
                    }
                    for (x, y) in dots {
                        let center = point(
                            bounds.left() + bounds.size.width * x,
                            bounds.bottom() - bounds.size.height * y,
                        );
                        window.paint_quad(fill(
                            Bounds {
                                origin: point(center.x - px(3.), center.y - px(3.)),
                                size: size(px(6.), px(6.)),
                            },
                            theme::accent(),
                        ));
                    }
                },
            )
            .w_full()
            .h(px(150.)),
        );

    let mut legend = div().flex().flex_wrap().gap_2();
    for point in &points {
        legend = legend.child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .child(widgets::dot(theme::accent()))
                .child(widgets::faint(point.label.clone()))
                .child(widgets::muted(format!(
                    "{} · {}",
                    format_number(point.x, decimals),
                    format_number(point.y, decimals)
                ))),
        );
    }

    block
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .justify_between()
                        .items_end()
                        .w(px(48.))
                        .h(px(150.))
                        .child(widgets::faint(format_number(y_max, decimals)))
                        .child(widgets::faint(format_number(
                            (y_min + y_max) / 2.0,
                            decimals,
                        )))
                        .child(widgets::faint(format_number(y_min, decimals))),
                )
                .child(plot),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(div().flex_none().w(px(48.)))
                .child(
                    div()
                        .flex()
                        .flex_1()
                        .items_center()
                        .justify_between()
                        .child(widgets::faint(format_number(x_min, decimals)))
                        .child(widgets::faint(format_number(
                            (x_min + x_max) / 2.0,
                            decimals,
                        )))
                        .child(widgets::faint(format_number(x_max, decimals))),
                ),
        )
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(widgets::faint(format!("ось X · {x_title}")))
                .child(widgets::faint(format!("ось Y · {y_title}"))),
        )
        .child(legend)
}

/// Диапазон оси для рассеяния: неотрицательные величины начинаются от нуля.
pub fn scatter_range(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for value in values.filter(|value| value.is_finite()) {
        minimum = minimum.min(value);
        maximum = maximum.max(value);
    }
    if !minimum.is_finite() || !maximum.is_finite() {
        return (0.0, 1.0);
    }
    let minimum = if minimum >= 0.0 { 0.0 } else { minimum };
    if maximum <= minimum {
        return (minimum, minimum + 1.0);
    }
    let padding = (maximum - minimum) * 0.12;
    let low = if minimum == 0.0 { 0.0 } else { minimum - padding };
    (low, maximum + padding)
}

/// Координаты точек в долях области графика.
pub fn normalized_scatter(
    points: &[ScatterPoint],
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> Vec<(f32, f32)> {
    let x_span = x_max - x_min;
    let y_span = y_max - y_min;
    if !(x_span > 0.0) || !(y_span > 0.0) {
        return Vec::new();
    }
    points
        .iter()
        .filter(|point| point.x.is_finite() && point.y.is_finite())
        .map(|point| {
            (
                ((point.x - x_min) / x_span).clamp(0.0, 1.0) as f32,
                ((point.y - y_min) / y_span).clamp(0.0, 1.0) as f32,
            )
        })
        .collect()
}

/// Диапазон оси Y: от нуля до максимума с небольшим запасом сверху.
pub fn axis_range(series: &[ChartSeries]) -> (f64, f64) {
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for series in series {
        for value in &series.values {
            if !value.is_finite() {
                continue;
            }
            minimum = minimum.min(*value);
            maximum = maximum.max(*value);
        }
    }
    if !minimum.is_finite() || !maximum.is_finite() {
        return (0.0, 1.0);
    }
    let minimum = if minimum > 0.0 { 0.0 } else { minimum };
    if maximum <= minimum {
        return (minimum, minimum + 1.0);
    }
    let padding = (maximum - minimum) * 0.15;
    (minimum, maximum + padding)
}

/// Точки в долях области графика: x — номер значения, y — значение.
pub fn normalized_points(values: &[f64], minimum: f64, maximum: f64) -> Vec<(f32, f32)> {
    let span = maximum - minimum;
    if values.is_empty() || !span.is_finite() || span <= 0.0 {
        return Vec::new();
    }
    let last = values.len().saturating_sub(1).max(1);
    let mut points = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            continue;
        }
        let x = if values.len() == 1 {
            0.0
        } else {
            index as f32 / last as f32
        };
        let y = ((value - minimum) / span).clamp(0.0, 1.0) as f32;
        points.push((x, y));
    }
    points
}

fn with_alpha(color: Rgba, alpha: f32) -> Rgba {
    Rgba { a: alpha, ..color }
}

/// Короткое число для подписей оси и легенды; знак сохраняется.
pub fn format_number(value: f64, decimals: usize) -> String {
    if !value.is_finite() {
        return "—".into();
    }
    if value.abs() >= 1000.0 {
        format!("{value:.0}")
    } else if decimals == 0 {
        format!("{value:.0}")
    } else {
        format!("{value:.decimals$}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(values: &[f64]) -> Vec<ChartSeries> {
        vec![ChartSeries::new("тест", theme::accent(), values.to_vec())]
    }

    #[test]
    fn axis_starts_at_zero_for_positive_values() {
        let (minimum, maximum) = axis_range(&series(&[0.1, 0.2, 0.15]));
        assert_eq!(minimum, 0.0);
        assert!(maximum > 0.2 && maximum < 0.3, "{maximum}");
    }

    #[test]
    fn axis_handles_empty_and_flat_series() {
        assert_eq!(axis_range(&[]), (0.0, 1.0));
        let (minimum, maximum) = axis_range(&series(&[0.0, 0.0]));
        assert_eq!(minimum, 0.0);
        assert_eq!(maximum, 1.0);
    }

    #[test]
    fn points_are_normalised_and_gaps_skipped() {
        let points = normalized_points(&[0.0, f64::NAN, 10.0], 0.0, 10.0);
        assert_eq!(points.len(), 2);
        assert!((points[0].0 - 0.0).abs() < 1e-6);
        assert!((points[1].0 - 1.0).abs() < 1e-6);
        assert!((points[1].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn single_point_keeps_y_but_sits_left() {
        let points = normalized_points(&[5.0], 0.0, 10.0);
        assert_eq!(points, vec![(0.0, 0.5)]);
    }

    #[test]
    fn values_outside_the_axis_are_clamped() {
        let points = normalized_points(&[-5.0, 20.0], 0.0, 10.0);
        assert_eq!(points, vec![(0.0, 0.0), (1.0, 1.0)]);
    }

    #[test]
    fn numbers_are_short_in_labels() {
        assert_eq!(format_number(0.206, 3), "0.206");
        assert_eq!(format_number(12.345, 1), "12.3");
        assert_eq!(format_number(1200.0, 1), "1200");
    }

    #[test]
    fn epoch_axis_labels_first_middle_and_last() {
        let axis = ChartXAxis::epochs(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(axis.title, "эпоха");
        assert_eq!(axis.ticks(5), ["1", "3", "5"]);
        assert_eq!(axis.ticks(1), ["1", "", ""]);
    }

    #[test]
    fn missing_axis_labels_fall_back_to_positions() {
        let axis = ChartXAxis::epochs(&[2.0, 4.0]);
        assert_eq!(axis.ticks(4), ["2", "4", "4"]);
    }

    #[test]
    fn custom_axis_keeps_its_title_and_labels() {
        let axis = ChartXAxis::labelled("замер", vec!["09:41".into(), "10:15".into(), "11:30".into()]);
        assert_eq!(axis.ticks(3), ["09:41", "10:15", "11:30"]);
    }

    #[test]
    fn scatter_range_pads_or_pins_to_zero() {
        let (low, high) = scatter_range([1.5, 4.0, 9.0].into_iter());
        assert_eq!(low, 0.0);
        assert!(high > 9.0);
        let (low, _) = scatter_range([-3.0, 4.0].into_iter());
        assert!(low < -3.0);
        assert_eq!(scatter_range(std::iter::empty()), (0.0, 1.0));
    }

    #[test]
    fn bar_geometry_covers_groups_without_overlap() {
        let geometry = bar_geometry(3, 2);
        assert_eq!(geometry.len(), 2);
        assert_eq!(geometry[0].len(), 3);
        let first = geometry[0][0];
        let second = geometry[1][0];
        assert!(first.0 >= 0.0 && second.0 > first.0);
        assert!((first.1 - second.1).abs() < 1e-6);
        let third = geometry[1][2];
        assert!(third.0 + third.1 <= 1.0 + 1e-6);
    }

    #[test]
    fn bar_range_prefers_explicit_bounds_and_zeroes_baseline() {
        let series = vec![ChartSeries::new("метрика", theme::accent(), vec![0.9, 0.5])];
        assert_eq!(bar_range(&series, Some((0.0, 1.0))), (0.0, 1.0));
        let (low, high) = bar_range(&series, None);
        assert_eq!(low, 0.0);
        assert!(high > 0.9);
        assert_eq!(bar_range(&series, None), (0.0, 0.9 * 1.15));
    }

    #[test]
    fn scatter_points_are_normalised_and_clamped() {
        let points = vec![
            ScatterPoint {
                x: 0.0,
                y: 0.5,
                label: "a".into(),
            },
            ScatterPoint {
                x: 10.0,
                y: f64::NAN,
                label: "b".into(),
            },
        ];
        let normalized = normalized_scatter(&points, 0.0, 10.0, 0.0, 1.0);
        assert_eq!(normalized.len(), 1);
        assert_eq!(normalized[0], (0.0, 0.5));
    }
}
