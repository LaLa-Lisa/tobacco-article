//! Данные вкладки «Графики»: таблицы и фигуры для статьи.
//!
//! Источники — артефакты `experiments/` и сохранённые замеры `fps_results.json`.
//! Разбор, форматирование и генерация LaTeX вынесены в чистые функции, поэтому
//! их можно проверить без окна: таблица собирается как booktabs-код, а график —
//! как pgfplots-блок с теми же числами, что и на экране.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

pub const MASK_METRICS_PATH: &str = "experiments/results/mask_metrics.csv";
pub const MODEL_COMPARISON_PATH: &str = "experiments/results/yolo/model_comparison.csv";
pub const SPLIT_SUMMARY_PATH: &str = "experiments/splits/summary.json";
pub const FPS_RESULTS_PATH: &str = "visual_app/fps_results.json";

const ACCENT: &str = "#8B7CF5";
const BLUE: &str = "#60A5FA";
const GREEN: &str = "#4ADE80";
const AMBER: &str = "#FBBF24";

/// Статистика датасета из `experiments/splits/summary.json`.
#[derive(Clone, Debug, Default)]
pub struct DatasetStats {
    pub dataset: String,
    pub images: usize,
    pub boxes: usize,
    pub groups: usize,
    pub seed: Option<u64>,
    pub val_fraction: Option<f64>,
    pub test_fraction: Option<f64>,
    /// Выборки в порядке train → val → test → прочие.
    pub splits: Vec<(String, usize)>,
}

impl DatasetStats {
    pub fn total(&self) -> usize {
        self.splits.iter().map(|(_, count)| count).sum::<usize>().max(self.images)
    }

    /// Доля выборки от общего числа изображений (0–1).
    pub fn share(&self, count: usize) -> f64 {
        let total = self.total();
        if total == 0 {
            0.0
        } else {
            count as f64 / total as f64
        }
    }
}

/// Строка сравнения детекторов из `experiments/results/yolo/model_comparison.csv`.
#[derive(Clone, Debug, Default)]
pub struct DetectorRow {
    pub model: String,
    pub map50: Option<f64>,
    pub map50_95: Option<f64>,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub inference_ms: Option<f64>,
    pub parameters_m: Option<f64>,
    pub weights_mb: Option<f64>,
}

/// Вариант абляции маски из `experiments/results/mask_metrics.csv`.
#[derive(Clone, Debug, Default)]
pub struct MaskRow {
    pub variant: String,
    pub images: usize,
    pub iou: Option<f64>,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub dice: Option<f64>,
}

impl MaskRow {
    /// Вариант с метриками: пустая строка в CSV означает «не оценено».
    pub fn evaluated(&self) -> bool {
        self.iou.is_some()
            || self.precision.is_some()
            || self.recall.is_some()
            || self.dice.is_some()
    }

    pub fn status(&self) -> &'static str {
        if self.evaluated() { "evaluated" } else { "not evaluated" }
    }
}

/// Последний замер FPS модели из `visual_app/fps_results.json`.
#[derive(Clone, Debug, Default)]
pub struct FpsRow {
    pub model: String,
    pub fps: Option<f64>,
    pub median_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub device: String,
    pub weights_kind: String,
    pub measured_at: String,
}

/// Всё, что страница «Графики» читает с диска.
#[derive(Clone, Debug, Default)]
pub struct ChartsData {
    pub dataset: Option<DatasetStats>,
    pub detectors: Vec<DetectorRow>,
    pub masks: Vec<MaskRow>,
    pub fps: Vec<FpsRow>,
    /// Чего не хватает и что не удалось разобрать.
    pub warnings: Vec<String>,
}

impl ChartsData {
    /// Читает доступные артефакты; отсутствие файла — предупреждение, не ошибка.
    pub fn load(root: &Path) -> Self {
        let mut data = Self::default();
        match fs::read_to_string(root.join(SPLIT_SUMMARY_PATH)) {
            Ok(raw) => match serde_json::from_str::<Value>(&raw) {
                Ok(value) => match parse_dataset(&value) {
                    Some(stats) => data.dataset = Some(stats),
                    None => data
                        .warnings
                        .push(format!("{SPLIT_SUMMARY_PATH}: нет статистики выборок")),
                },
                Err(error) => data
                    .warnings
                    .push(format!("{SPLIT_SUMMARY_PATH}: {error}")),
            },
            Err(_) => data
                .warnings
                .push(format!("не найден {SPLIT_SUMMARY_PATH}")),
        }
        match fs::read_to_string(root.join(MODEL_COMPARISON_PATH)) {
            Ok(raw) => {
                data.detectors = parse_detectors(&raw);
                if data.detectors.is_empty() {
                    data.warnings
                        .push(format!("{MODEL_COMPARISON_PATH}: нет строк"));
                }
            }
            Err(_) => data
                .warnings
                .push(format!("не найден {MODEL_COMPARISON_PATH}")),
        }
        match fs::read_to_string(root.join(MASK_METRICS_PATH)) {
            Ok(raw) => {
                data.masks = parse_masks(&raw);
                if data.masks.is_empty() {
                    data.warnings
                        .push(format!("{MASK_METRICS_PATH}: нет строк"));
                } else if !data.masks.iter().any(MaskRow::evaluated) {
                    data.warnings.push(format!(
                        "{MASK_METRICS_PATH}: варианты не оценены, числовых метрик нет"
                    ));
                }
            }
            Err(_) => data
                .warnings
                .push(format!("не найден {MASK_METRICS_PATH}")),
        }
        match fs::read_to_string(root.join(FPS_RESULTS_PATH)) {
            Ok(raw) => match serde_json::from_str::<Value>(&raw) {
                Ok(value) => data.fps = parse_fps(&value),
                Err(error) => data
                    .warnings
                    .push(format!("{FPS_RESULTS_PATH}: {error}")),
            },
            Err(_) => data
                .warnings
                .push(format!("не найден {FPS_RESULTS_PATH}")),
        }
        data
    }

}

/// Заголовки и строки таблицы; значения строк экранируются при генерации.
#[derive(Clone, Debug, Default)]
pub struct LatexTable {
    pub caption: String,
    pub label: String,
    /// Заголовки для LaTeX: здесь допустимы `$…$` и экранирование.
    pub header: Vec<String>,
    /// Заголовки для экрана: обычный текст без LaTeX.
    pub ui_header: Vec<String>,
    pub align: String,
    pub rows: Vec<Vec<String>>,
    /// Откуда взяты числа.
    pub source: Option<String>,
    /// Примечание под таблицей.
    pub note: Option<String>,
}

impl LatexTable {
    pub fn latex(&self) -> String {
        let mut out = String::new();
        out.push_str("% generated by visual_app\n");
        out.push_str("\\begin{table}[t]\n");
        out.push_str("  \\centering\n");
        out.push_str(&format!("  \\caption{{{}}}\n", escape_latex(&self.caption)));
        out.push_str(&format!("  \\label{{{}}}\n", self.label));
        out.push_str(&format!(
            "  \\begin{{tabular}}{{{}}}\n",
            if self.align.is_empty() {
                "l".to_string() + &"r".repeat(self.header.len().saturating_sub(1))
            } else {
                self.align.clone()
            }
        ));
        out.push_str("    \\toprule\n");
        out.push_str("    ");
        out.push_str(&self.header.join(" & "));
        out.push_str(" \\\\\n");
        out.push_str("    \\midrule\n");
        for row in &self.rows {
            out.push_str("    ");
            let cells: Vec<String> = row.iter().map(|cell| escape_latex(cell)).collect();
            out.push_str(&cells.join(" & "));
            out.push_str(" \\\\\n");
        }
        out.push_str("    \\bottomrule\n");
        out.push_str("  \\end{tabular}\n");
        if let Some(source) = self.source.as_deref() {
            out.push_str(&format!(
                "  \\par\\smallskip\n  {{\\footnotesize Source: \\texttt{{\\detokenize{{{}}}}}.}}\n",
                source.replace('\\', "/")
            ));
        }
        if let Some(note) = self.note.as_deref() {
            out.push_str(&format!(
                "  \\par\\smallskip\n  {{\\footnotesize {}.}}\n",
                escape_latex(note)
            ));
        }
        out.push_str("\\end{table}\n");
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FigureKind {
    Bar,
    GroupedBar,
    Scatter,
}

#[derive(Clone, Debug)]
pub struct FigureSeries {
    pub label: String,
    pub values: Vec<Option<f64>>,
    pub color: String,
}

#[derive(Clone, Debug)]
pub struct FigurePoint {
    pub x: f64,
    pub y: f64,
    pub label: String,
}

/// Описание графика: одно и то же для экрана, LaTeX и PNG.
#[derive(Clone, Debug)]
pub struct Figure {
    pub key: &'static str,
    pub file: &'static str,
    pub title: String,
    pub kind: FigureKind,
    pub x_label: String,
    pub y_label: String,
    /// Сколько знаков показывать на осях и в подписях.
    pub decimals: usize,
    pub categories: Vec<String>,
    pub series: Vec<FigureSeries>,
    pub points: Vec<FigurePoint>,
    pub y_range: Option<(f64, f64)>,
    pub caption: String,
    pub label: String,
}

impl Figure {
    /// Есть ли хотя бы одно конечное значение.
    pub fn has_data(&self) -> bool {
        self.series
            .iter()
            .any(|series| series.values.iter().any(|value| value.is_some()))
            || !self.points.is_empty()
    }

    /// JSON-запрос для `bridge/main.py figure`; `output` — полный путь к PNG.
    pub fn spec(&self, output: &str) -> Value {
        let categories = self.categories.clone();
        let series: Vec<Value> = self
            .series
            .iter()
            .map(|series| {
                serde_json::json!({
                    "label": series.label,
                    "values": series.values,
                    "color": series.color,
                })
            })
            .collect();
        let points: Vec<Value> = self
            .points
            .iter()
            .map(|point| {
                serde_json::json!({
                    "x": point.x,
                    "y": point.y,
                    "label": point.label,
                })
            })
            .collect();
        serde_json::json!({
            "kind": match self.kind {
                FigureKind::Bar => "bar",
                FigureKind::GroupedBar => "grouped_bar",
                FigureKind::Scatter => "scatter",
            },
            "title": self.title,
            "x_label": self.x_label,
            "y_label": self.y_label,
            "categories": categories,
            "series": series,
            "points": points,
            "y_range": self.y_range.map(|(low, high)| [low, high]),
            "width": if self.kind == FigureKind::Scatter { 4.4 } else { 5.2 },
            "height": 3.1,
            "dpi": 300,
            "output": output,
        })
    }

    /// Полный pgfplots-блок для вставки в статью.
    pub fn latex(&self) -> String {
        let mut out = String::new();
        let mut colors: Vec<(String, String)> = Vec::new();
        for series in &self.series {
            push_color(&mut colors, &series.color);
        }
        if self.points.is_empty() && colors.is_empty() {
            push_color(&mut colors, ACCENT);
        }

        out.push_str("% generated by visual_app\n");
        out.push_str("\\begin{figure}[t]\n");
        out.push_str("  \\centering\n");
        for (name, hex) in &colors {
            out.push_str(&format!("  \\definecolor{{{name}}}{{HTML}}{{{hex}}}\n"));
        }
        out.push_str("  \\begin{tikzpicture}\n");
        out.push_str("    \\begin{axis}[\n");
        out.push_str("      width=0.48\\textwidth,\n");
        out.push_str("      height=0.34\\textwidth,\n");
        out.push_str(&format!(
            "      xlabel={{{}}},\n      ylabel={{{}}},\n",
            escape_latex(&self.x_label),
            escape_latex(&self.y_label)
        ));
        if let Some((low, high)) = self.y_range {
            out.push_str(&format!(
                "      ymin={}, ymax={},\n",
                latex_number(low),
                latex_number(high)
            ));
        }
        out.push_str("      tick label style={font=\\scriptsize},\n");
        out.push_str("      label style={font=\\small},\n");
        out.push_str("      ymajorgrids, grid style={dashed, gray!25},\n");
        out.push_str("      axis lines=left,\n");
        match self.kind {
            FigureKind::Bar | FigureKind::GroupedBar => {
                out.push_str("      ybar,\n");
                let bars = self.series.len().max(1) as f64;
                out.push_str(&format!(
                    "      bar width={}pt,\n",
                    latex_number(18.0 / bars)
                ));
                out.push_str("      enlarge x limits=0.18,\n");
                let coords: Vec<String> = self
                    .categories
                    .iter()
                    .map(|category| escape_latex(category))
                    .collect();
                out.push_str(&format!(
                    "      symbolic x coords={{{}}},\n      xtick=data,\n",
                    coords.join(",")
                ));
                out.push_str("      xticklabel style={font=\\scriptsize},\n");
                if self.series.len() > 1 {
                    out.push_str(
                        "      legend style={font=\\scriptsize, draw=none, at={(0.5,1.03)},\n        anchor=south, legend columns=-1},\n",
                    );
                }
                out.push_str("    ]\n");
                for series in &self.series {
                    let (name, _) = color_for(&colors, &series.color);
                    let mut coords = String::new();
                    for (category, value) in self.categories.iter().zip(series.values.iter()) {
                        if let Some(value) = value.filter(|value| value.is_finite()) {
                            coords.push_str(&format!(
                                "({},{}) ",
                                escape_latex(category),
                                latex_number(value)
                            ));
                        }
                    }
                    out.push_str(&format!(
                        "      \\addplot+[fill={name}!45, draw={name}] coordinates {{{}}};\n",
                        coords.trim_end()
                    ));
                    if self.series.len() > 1 {
                        out.push_str(&format!(
                            "      \\addlegendentry{{{}}}\n",
                            escape_latex(&series.label)
                        ));
                    }
                }
            }
            FigureKind::Scatter => {
                out.push_str(
                    "      only marks,\n      mark=*,\n      mark size=1.8pt,\n      point meta=explicit symbolic,\n      nodes near coords,\n      nodes near coords style={font=\\scriptsize, anchor=south west},\n",
                );
                let (name, _) = colors
                    .first()
                    .cloned()
                    .unwrap_or_else(|| ("va8B7CF5".into(), "8B7CF5".into()));
                out.push_str("    ]\n");
                let mut coords = String::new();
                for point in &self.points {
                    if point.x.is_finite() && point.y.is_finite() {
                        coords.push_str(&format!(
                            "({},{}) [{}] ",
                            latex_number(point.x),
                            latex_number(point.y),
                            escape_latex(&point.label)
                        ));
                    }
                }
                out.push_str(&format!(
                    "      \\addplot+[draw={name}, fill={name}] coordinates {{{}}};\n",
                    coords.trim_end()
                ));
            }
        }
        out.push_str("    \\end{axis}\n");
        out.push_str("  \\end{tikzpicture}\n");
        out.push_str(&format!(
            "  \\caption{{{}}}\n",
            escape_latex(&self.caption)
        ));
        out.push_str(&format!("  \\label{{{}}}\n", self.label));
        out.push_str("\\end{figure}\n");
        out
    }
}

fn push_color(colors: &mut Vec<(String, String)>, color: &str) {
    let hex = color.trim_start_matches('#').to_ascii_uppercase();
    let name = format!("va{hex}");
    if !colors.iter().any(|(existing, _)| existing == &name) {
        colors.push((name, hex));
    }
}

fn color_for(colors: &[(String, String)], color: &str) -> (String, String) {
    let hex = color.trim_start_matches('#').to_ascii_uppercase();
    let name = format!("va{hex}");
    colors
        .iter()
        .find(|(existing, _)| existing == &name)
        .cloned()
        .unwrap_or((name.clone(), hex))
}

/// Английские подписи таблиц и графиков; интерфейс переводит их сам.
pub fn dataset_table(stats: &DatasetStats) -> LatexTable {
    let total = stats.total();
    let mut rows = Vec::new();
    for (split, count) in &stats.splits {
        rows.push(vec![
            title_case(split),
            count.to_string(),
            format!("{:.1}", stats.share(*count) * 100.0),
        ]);
    }
    rows.push(vec![
        "Total".into(),
        total.to_string(),
        if total > 0 { "100.0".into() } else { "---".into() },
    ]);
    let mut note = Vec::new();
    if stats.boxes > 0 {
        note.push(format!("{} boxes", stats.boxes));
    }
    if stats.groups > 0 {
        note.push(format!("{} groups", stats.groups));
    }
    if let Some(seed) = stats.seed {
        note.push(format!("seed {seed}"));
    }
    if let Some(fraction) = stats.val_fraction {
        note.push(format!("validation {:.0}%", fraction * 100.0));
    }
    if let Some(fraction) = stats.test_fraction {
        note.push(format!("test {:.0}%", fraction * 100.0));
    }
    LatexTable {
        caption: "Dataset splits used for training and evaluation.".into(),
        label: "tab:dataset".into(),
        header: vec!["Split".into(), "Images".into(), "Share (\\%)".into()],
        ui_header: vec!["Выборка".into(), "Изображения".into(), "Доля".into()],
        align: "lrr".into(),
        rows,
        source: Some(SPLIT_SUMMARY_PATH.into()),
        note: if note.is_empty() {
            Some("Historical split, not a baseline for the new dataset.".into())
        } else {
            Some(format!(
                "{}. Historical split, not a baseline for the new dataset.",
                note.join(", ")
            ))
        },
    }
}

pub fn detector_table(rows: &[DetectorRow]) -> LatexTable {
    let data: Vec<Vec<String>> = rows
        .iter()
        .map(|row| {
            vec![
                row.model.clone(),
                metric_cell(row.map50, 3),
                metric_cell(row.map50_95, 3),
                metric_cell(row.precision, 3),
                metric_cell(row.recall, 3),
                metric_cell(row.inference_ms, 2),
                metric_cell(row.parameters_m, 1),
                metric_cell(row.weights_mb, 1),
            ]
        })
        .collect();
    LatexTable {
        caption: "Tobacco detector comparison on the validation split.".into(),
        label: "tab:detectors".into(),
        header: vec![
            "Model".into(),
            "mAP$_{50}$".into(),
            "mAP$_{50\\text{--}95}$".into(),
            "Precision".into(),
            "Recall".into(),
            "Latency (ms)".into(),
            "Params (M)".into(),
            "Weights (MB)".into(),
        ],
        ui_header: vec![
            "Модель".into(),
            "mAP50".into(),
            "mAP50-95".into(),
            "Precision".into(),
            "Recall".into(),
            "Задержка, мс".into(),
            "Параметры, M".into(),
            "Веса, MB".into(),
        ],
        align: "lrrrrrrr".into(),
        rows: data,
        source: Some(MODEL_COMPARISON_PATH.into()),
        note: Some(
            "Latency is the per-image inference time reported by the provider. \
             This is the historical 110-image comparison, not a baseline for the new dataset."
                .into(),
        ),
    }
}

pub fn mask_table(rows: &[MaskRow]) -> LatexTable {
    let data: Vec<Vec<String>> = rows
        .iter()
        .map(|row| {
            vec![
                row.variant.clone(),
                row.images.to_string(),
                metric_cell(row.iou, 3),
                metric_cell(row.precision, 3),
                metric_cell(row.recall, 3),
                metric_cell(row.dice, 3),
                row.status().into(),
            ]
        })
        .collect();
    LatexTable {
        caption: "Weed-mask ablation variants and pixel metrics.".into(),
        label: "tab:masks".into(),
        header: vec![
            "Variant".into(),
            "Images".into(),
            "IoU".into(),
            "Precision".into(),
            "Recall".into(),
            "Dice".into(),
            "Status".into(),
        ],
        ui_header: vec![
            "Вариант".into(),
            "Изображения".into(),
            "IoU".into(),
            "Precision".into(),
            "Recall".into(),
            "Dice".into(),
            "Статус".into(),
        ],
        align: "lrrrrrr".into(),
        rows: data,
        source: Some(MASK_METRICS_PATH.into()),
        note: Some("Missing values mean the variant was not evaluated.".into()),
    }
}

pub fn fps_table(rows: &[FpsRow]) -> LatexTable {
    let data: Vec<Vec<String>> = rows
        .iter()
        .map(|row| {
            vec![
                row.model.clone(),
                metric_cell(row.fps, 1),
                metric_cell(row.median_ms, 2),
                metric_cell(row.p95_ms, 2),
                row.device.clone(),
                weights_label(&row.weights_kind),
                short_time(&row.measured_at),
            ]
        })
        .collect();
    LatexTable {
        caption: "Measured inference speed of the selected detectors.".into(),
        label: "tab:fps".into(),
        header: vec![
            "Model".into(),
            "FPS".into(),
            "Median (ms)".into(),
            "p95 (ms)".into(),
            "Device".into(),
            "Weights".into(),
            "Measured".into(),
        ],
        ui_header: vec![
            "Модель".into(),
            "FPS".into(),
            "Медиана, мс".into(),
            "p95, мс".into(),
            "Устройство".into(),
            "Веса".into(),
            "Замер".into(),
        ],
        align: "lrrrlll".into(),
        rows: data,
        source: Some(FPS_RESULTS_PATH.into()),
        note: Some("Batch size 1 after warm-up; values are not comparable across devices.".into()),
    }
}

pub fn dataset_figure(stats: &DatasetStats) -> Figure {
    Figure {
        key: "dataset_splits",
        file: "dataset_splits.png",
        title: "Images per split".into(),
        kind: FigureKind::Bar,
        x_label: "Split".into(),
        y_label: "Images".into(),
        decimals: 0,
        categories: stats
            .splits
            .iter()
            .map(|(split, _)| title_case(split))
            .collect(),
        series: vec![FigureSeries {
            label: "Images".into(),
            values: stats
                .splits
                .iter()
                .map(|(_, count)| Some(*count as f64))
                .collect(),
            color: BLUE.into(),
        }],
        points: Vec::new(),
        y_range: None,
        caption: "Number of images in the dataset splits.".into(),
        label: "fig:dataset_splits".into(),
    }
}

pub fn detector_quality_figure(rows: &[DetectorRow]) -> Figure {
    Figure {
        key: "detector_quality",
        file: "detector_quality.png",
        title: "Detector quality".into(),
        kind: FigureKind::GroupedBar,
        x_label: "Model".into(),
        y_label: "Score".into(),
        decimals: 3,
        categories: rows.iter().map(|row| row.model.clone()).collect(),
        series: vec![
            FigureSeries {
                label: "mAP50-95".into(),
                values: rows.iter().map(|row| row.map50_95).collect(),
                color: ACCENT.into(),
            },
            FigureSeries {
                label: "Precision".into(),
                values: rows.iter().map(|row| row.precision).collect(),
                color: BLUE.into(),
            },
            FigureSeries {
                label: "Recall".into(),
                values: rows.iter().map(|row| row.recall).collect(),
                color: GREEN.into(),
            },
        ],
        points: Vec::new(),
        y_range: Some((0.0, 1.0)),
        caption: "Detection quality on the validation split.".into(),
        label: "fig:detector_quality".into(),
    }
}

pub fn detector_speed_figure(rows: &[DetectorRow]) -> Figure {
    Figure {
        key: "detector_speed",
        file: "detector_speed.png",
        title: "Quality versus inference time".into(),
        kind: FigureKind::Scatter,
        x_label: "Inference time (ms)".into(),
        y_label: "mAP50-95".into(),
        decimals: 3,
        categories: Vec::new(),
        series: vec![FigureSeries {
            label: "Detectors".into(),
            values: Vec::new(),
            color: ACCENT.into(),
        }],
        points: rows
            .iter()
            .filter_map(|row| match (row.inference_ms, row.map50_95) {
                (Some(x), Some(y)) if x.is_finite() && y.is_finite() => Some(FigurePoint {
                    x,
                    y,
                    label: row.model.clone(),
                }),
                _ => None,
            })
            .collect(),
        y_range: Some((0.0, 1.0)),
        caption: "Detection quality against per-image inference time.".into(),
        label: "fig:detector_speed".into(),
    }
}

pub fn mask_quality_figure(rows: &[MaskRow]) -> Figure {
    Figure {
        key: "mask_quality",
        file: "mask_quality.png",
        title: "Weed-mask ablation".into(),
        kind: FigureKind::GroupedBar,
        x_label: "Variant".into(),
        y_label: "Score".into(),
        decimals: 3,
        categories: rows.iter().map(|row| row.variant.clone()).collect(),
        series: vec![
            FigureSeries {
                label: "IoU".into(),
                values: rows.iter().map(|row| row.iou).collect(),
                color: ACCENT.into(),
            },
            FigureSeries {
                label: "Precision".into(),
                values: rows.iter().map(|row| row.precision).collect(),
                color: BLUE.into(),
            },
            FigureSeries {
                label: "Recall".into(),
                values: rows.iter().map(|row| row.recall).collect(),
                color: GREEN.into(),
            },
        ],
        points: Vec::new(),
        y_range: Some((0.0, 1.0)),
        caption: "Weed-mask quality for the ablation variants.".into(),
        label: "fig:mask_quality".into(),
    }
}

pub fn fps_figure(rows: &[FpsRow]) -> Figure {
    let mut sorted: Vec<&FpsRow> = rows.iter().collect();
    sorted.sort_by(|left, right| {
        right
            .fps
            .unwrap_or(f64::NEG_INFINITY)
            .total_cmp(&left.fps.unwrap_or(f64::NEG_INFINITY))
    });
    Figure {
        key: "inference_fps",
        file: "inference_fps.png",
        title: "Measured throughput".into(),
        kind: FigureKind::Bar,
        x_label: "Model".into(),
        y_label: "FPS".into(),
        decimals: 1,
        categories: sorted.iter().map(|row| row.model.clone()).collect(),
        series: vec![FigureSeries {
            label: "FPS".into(),
            values: sorted.iter().map(|row| row.fps).collect(),
            color: AMBER.into(),
        }],
        points: Vec::new(),
        y_range: None,
        caption: "Measured inference throughput per model.".into(),
        label: "fig:inference_fps".into(),
    }
}

/// LaTeX-экранирование пользовательских значений в ячейках.
pub fn escape_latex(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\\' => out.push_str("\\textbackslash{}"),
            '&' => out.push_str("\\&"),
            '%' => out.push_str("\\%"),
            '$' => out.push_str("\\$"),
            '#' => out.push_str("\\#"),
            '_' => out.push_str("\\_"),
            '{' => out.push_str("\\{"),
            '}' => out.push_str("\\}"),
            '~' => out.push_str("\\textasciitilde{}"),
            '^' => out.push_str("\\textasciicircum{}"),
            other => out.push(other),
        }
    }
    out
}

/// Число для ячейки таблицы: `---`, если значения нет.
pub fn metric_cell(value: Option<f64>, decimals: usize) -> String {
    match value.filter(|value| value.is_finite()) {
        Some(value) => format!("{value:.decimals$}"),
        None => "---".into(),
    }
}

pub fn weights_label(kind: &str) -> String {
    match kind {
        "trained" => "trained".into(),
        "pretrained" => "pretrained".into(),
        "downloaded" => "downloaded".into(),
        other if other.is_empty() => "---".into(),
        other => other.to_string(),
    }
}

/// `2026-12-04T11:40:29+00:00` → `2026-12-04 11:40`.
pub fn short_time(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "---".into();
    }
    trimmed
        .replace('T', " ")
        .split('+')
        .next()
        .map(|value| {
            if value.len() > 16 {
                value[..16].to_string()
            } else {
                value.to_string()
            }
        })
        .unwrap_or_else(|| trimmed.to_string())
}

fn title_case(raw: &str) -> String {
    let mut characters = raw.chars();
    match characters.next() {
        Some(first) => first.to_uppercase().collect::<String>() + characters.as_str(),
        None => String::new(),
    }
}

fn latex_number(value: f64) -> String {
    let mut text = format!("{value:.4}");
    while text.contains('.') && text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.pop();
    }
    if text == "-0" { "0".into() } else { text }
}

// --- разбор файлов ---

fn parse_dataset(value: &Value) -> Option<DatasetStats> {
    let object = value.as_object()?;
    let mut splits = Vec::new();
    if let Some(counts) = object.get("split_counts").and_then(Value::as_object) {
        for name in ["train", "val", "test"] {
            if let Some(count) = counts.get(name).and_then(Value::as_u64) {
                splits.push((name.to_string(), count as usize));
            }
        }
        let mut extra: Vec<(String, usize)> = counts
            .iter()
            .filter(|(name, _)| !matches!(name.as_str(), "train" | "val" | "test"))
            .filter_map(|(name, value)| {
                value.as_u64().map(|count| (name.clone(), count as usize))
            })
            .collect();
        extra.sort_by(|left, right| left.0.cmp(&right.0));
        splits.extend(extra);
    }
    if splits.is_empty() {
        return None;
    }
    Some(DatasetStats {
        dataset: object
            .get("dataset")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .replace('\\', "/"),
        images: object.get("images").and_then(Value::as_u64).unwrap_or(0) as usize,
        boxes: object.get("boxes").and_then(Value::as_u64).unwrap_or(0) as usize,
        groups: object.get("groups").and_then(Value::as_u64).unwrap_or(0) as usize,
        seed: object.get("seed").and_then(Value::as_u64),
        val_fraction: object.get("val_fraction").and_then(Value::as_f64),
        test_fraction: object.get("test_fraction").and_then(Value::as_f64),
        splits,
    })
}

fn parse_detectors(raw: &str) -> Vec<DetectorRow> {
    let records = parse_csv(raw);
    let Some(header) = records.first() else {
        return Vec::new();
    };
    let column = |name: &str| find_column(header, name);
    let model = column("model");
    let model_name = column("model_name");
    let mut rows = Vec::new();
    for record in records.iter().skip(1) {
        if record.iter().all(|cell| cell.trim().is_empty()) {
            continue;
        }
        let get = |index: Option<usize>| index.and_then(|index| record.get(index));
        let Some(model) = get(model).map(|value| value.trim()) else {
            continue;
        };
        if model.is_empty() {
            continue;
        }
        let display = get(model_name)
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
            .unwrap_or(model);
        let number = |name: Option<usize>| number_at(record, name);
        rows.push(DetectorRow {
            model: display.to_string(),
            map50: number(column("metrics/mAP50(B)")),
            map50_95: number(column("metrics/mAP50-95(B)")),
            precision: number(column("metrics/precision(B)")),
            recall: number(column("metrics/recall(B)")),
            inference_ms: number(column("val_speed_inference_ms").or_else(|| column("test_speed_inference_ms"))),
            parameters_m: number(column("initial_parameters")).map(|value| value / 1_000_000.0),
            weights_mb: number(column("best_weights_mb")),
        });
    }
    rows
}

fn parse_masks(raw: &str) -> Vec<MaskRow> {
    let records = parse_csv(raw);
    let Some(header) = records.first() else {
        return Vec::new();
    };
    let column = |name: &str| find_column(header, name);
    let mut rows = Vec::new();
    for record in records.iter().skip(1) {
        let Some(variant) = record.first().map(|value| value.trim()) else {
            continue;
        };
        if variant.is_empty() {
            continue;
        }
        rows.push(MaskRow {
            variant: variant.to_string(),
            images: number_at(record, column("images"))
                .map(|value| value.max(0.0) as usize)
                .unwrap_or(0),
            iou: number_at(record, column("mean_iou")),
            precision: number_at(record, column("mean_precision")),
            recall: number_at(record, column("mean_recall")),
            dice: number_at(record, column("mean_dice")),
        });
    }
    rows
}

fn parse_fps(value: &Value) -> Vec<FpsRow> {
    let Some(object) = value.as_object() else {
        return Vec::new();
    };
    let mut rows: Vec<FpsRow> = object
        .iter()
        .filter_map(|(model, point)| {
            let point = point.as_object()?;
            let fps = point.get("fps").and_then(Value::as_f64);
            if !fps.map(|value| value.is_finite() && value > 0.0).unwrap_or(false) {
                return None;
            }
            Some(FpsRow {
                model: model.clone(),
                fps,
                median_ms: finite(point.get("median_ms")),
                p95_ms: finite(point.get("p95_ms")),
                device: point
                    .get("device")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                weights_kind: point
                    .get("weights_kind")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                measured_at: point
                    .get("measured_at")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            })
        })
        .collect();
    rows.sort_by(|left, right| {
        right
            .fps
            .unwrap_or(f64::NEG_INFINITY)
            .total_cmp(&left.fps.unwrap_or(f64::NEG_INFINITY))
    });
    rows
}

fn finite(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
}

fn number_at(record: &[String], index: Option<usize>) -> Option<f64> {
    index
        .and_then(|index| record.get(index))
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite())
}

fn find_column(header: &[String], name: &str) -> Option<usize> {
    header
        .iter()
        .position(|column| column.trim().eq_ignore_ascii_case(name))
        .or_else(|| {
            header
                .iter()
                .position(|column| column.trim().to_ascii_lowercase().contains(&name.to_ascii_lowercase()))
        })
}

/// Минимальный CSV: поля в кавычках могут содержать запятые и удвоенные кавычки.
fn parse_csv(raw: &str) -> Vec<Vec<String>> {
    let mut records = Vec::new();
    let mut record = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut characters = raw.chars().peekable();
    while let Some(character) = characters.next() {
        if quoted {
            match character {
                '"' if characters.peek() == Some(&'"') => {
                    field.push('"');
                    characters.next();
                }
                '"' => quoted = false,
                other => field.push(other),
            }
        } else {
            match character {
                '"' => quoted = true,
                ',' => record.push(std::mem::take(&mut field)),
                '\n' => {
                    record.push(std::mem::take(&mut field));
                    if record.iter().any(|cell| !cell.trim().is_empty()) {
                        records.push(std::mem::replace(&mut record, Vec::new()));
                    } else {
                        record.clear();
                    }
                }
                '\r' => {}
                other => field.push(other),
            }
        }
    }
    if !field.is_empty() || !record.is_empty() {
        record.push(field);
        if record.iter().any(|cell| !cell.trim().is_empty()) {
            records.push(record);
        }
    }
    records
}

/// Путь к каталогу фигур статьи относительно корня репозитория.
pub fn publication_dir(root: &Path) -> PathBuf {
    root.join("experiments").join("figures").join("publication")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_root(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "visual_app_figures_{name}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(path.join("experiments/results/yolo")).unwrap();
        fs::create_dir_all(path.join("experiments/splits")).unwrap();
        fs::create_dir_all(path.join("visual_app")).unwrap();
        path
    }

    fn sample_comparison() -> &'static str {
        "batch,model,best_weights_mb,initial_parameters,metrics/mAP50(B),metrics/mAP50-95(B),metrics/precision(B),metrics/recall(B),val_speed_inference_ms,status\n\
         14,yolov8n,5.984,3157200,0.99355,0.88001,0.98957,0.97738,4.15,ok\n"
    }

    #[test]
    fn csv_supports_quoted_fields() {
        let rows = parse_csv("a,\"b, c\",\"say \"\"hi\"\"\"\n1,2,3\n");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0], vec!["a", "b, c", "say \"hi\""]);
        assert_eq!(rows[1], vec!["1", "2", "3"]);
    }

    #[test]
    fn latex_escapes_user_values() {
        assert_eq!(escape_latex("a_b&c%d"), "a\\_b\\&c\\%d");
        assert_eq!(escape_latex("x~y^z"), "x\\textasciitilde{}y\\textasciicircum{}z");
    }

    #[test]
    fn missing_metrics_become_dashes() {
        assert_eq!(metric_cell(None, 3), "---");
        assert_eq!(metric_cell(Some(0.5), 3), "0.500");
        assert_eq!(metric_cell(Some(f64::NAN), 3), "---");
    }

    #[test]
    fn detectors_are_parsed_and_converted() {
        let rows = parse_detectors(sample_comparison());
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.model, "yolov8n");
        assert!((row.parameters_m.unwrap() - 3.1572).abs() < 1e-8);
        assert_eq!(row.weights_mb, Some(5.984));
        assert_eq!(row.inference_ms, Some(4.15));
    }

    #[test]
    fn detector_table_contains_booktabs_and_source() {
        let rows = parse_detectors(sample_comparison());
        let table = detector_table(&rows);
        let latex = table.latex();
        assert!(latex.contains("\\toprule"));
        assert!(latex.contains("yolov8n & 0.994 & 0.880"));
        assert!(latex.contains("\\label{tab:detectors}"));
        assert!(latex.contains("\\detokenize{experiments/results/yolo/model_comparison.csv}"));
    }

    #[test]
    fn dataset_summary_is_loaded() {
        let root = temp_root("dataset");
        fs::write(
            root.join(SPLIT_SUMMARY_PATH),
            r#"{"dataset":"data\\tobacco_yolo","images":110,"boxes":4436,"groups":110,
               "seed":20260627,"val_fraction":0.15,"test_fraction":0.15,
               "split_counts":{"train":78,"val":16,"test":16}}"#,
        )
        .unwrap();
        fs::write(
            root.join(MODEL_COMPARISON_PATH),
            sample_comparison(),
        )
        .unwrap();
        fs::write(
            root.join(MASK_METRICS_PATH),
            "variant,images,mean_iou,mean_precision,mean_recall,mean_dice,notes\nhsv_only,0,,,,,missing\n",
        )
        .unwrap();
        fs::write(
            root.join(FPS_RESULTS_PATH),
            r#"{"yolov8n":{"fps":193.9,"device":"cuda:0","median_ms":5.09,"p95_ms":5.74,"weights_kind":"trained","measured_at":"2026-12-04T11:40:29+00:00"}}"#,
        )
        .unwrap();
        let data = ChartsData::load(&root);
        assert!(data.warnings.iter().all(|warning| warning.contains("не оценены")), "{:?}", data.warnings);
        let stats = data.dataset.unwrap();
        assert_eq!(stats.dataset, "data/tobacco_yolo");
        assert_eq!(stats.total(), 110);
        assert_eq!(stats.splits[1], ("val".to_string(), 16));
        assert!((stats.share(16) - 16.0 / 110.0).abs() < 1e-9);
        assert_eq!(data.detectors.len(), 1);
        assert_eq!(data.masks.len(), 1);
        assert!(!data.masks[0].evaluated());
        assert_eq!(data.fps.len(), 1);
        assert_eq!(data.fps[0].device, "cuda:0");
    }

    #[test]
    fn missing_files_only_warn() {
        let root = temp_root("missing");
        let data = ChartsData::load(&root);
        assert_eq!(data.warnings.len(), 4);
        assert!(data.dataset.is_none());
    }

    #[test]
    fn figure_latex_has_coordinates_and_caption() {
        let stats = DatasetStats {
            splits: vec![("train".into(), 78), ("val".into(), 16), ("test".into(), 16)],
            ..DatasetStats::default()
        };
        let figure = dataset_figure(&stats);
        assert!(figure.has_data());
        let latex = figure.latex();
        assert!(latex.contains("symbolic x coords={Train,Val,Test}"));
        assert!(latex.contains("\\addplot+[fill=va60A5FA!45, draw=va60A5FA] coordinates {(Train,78)"));
        assert!(latex.contains("\\caption{Number of images in the dataset splits.}"));
        assert!(latex.contains("\\label{fig:dataset_splits}"));
    }

    #[test]
    fn scatter_spec_serialises_points() {
        let rows = parse_detectors(sample_comparison());
        let figure = detector_speed_figure(&rows);
        assert!(figure.has_data());
        let spec = figure.spec("C:/tmp/x.png");
        assert_eq!(spec["kind"], "scatter");
        assert_eq!(spec["points"][0]["label"], "yolov8n");
        assert_eq!(spec["output"], "C:/tmp/x.png");
        assert_eq!(spec["dpi"], 300);
    }

    #[test]
    fn empty_mask_figure_has_no_data() {
        let rows = parse_masks("variant,images,mean_iou,mean_precision,mean_recall,mean_dice,notes\nhsv_only,0,,,,,x\n");
        let figure = mask_quality_figure(&rows);
        assert!(!figure.has_data());
    }

    #[test]
    fn fps_rows_are_sorted_by_speed() {
        let value: Value = serde_json::from_str(
            r#"{"a":{"fps":10,"device":"cpu"},"b":{"fps":50,"device":"cuda:0"}}"#,
        )
        .unwrap();
        let rows = parse_fps(&value);
        assert_eq!(rows[0].model, "b");
        assert_eq!(rows[1].model, "a");
        assert_eq!(short_time("2026-12-04T11:40:29+00:00"), "2026-12-04 11:40");
    }

    #[test]
    fn table_escapes_underscored_variant_names() {
        let rows = parse_masks(
            "variant,images,mean_iou,mean_precision,mean_recall,mean_dice,notes\nhsv_crop_exclusion,0,,,,,missing\n",
        );
        let latex = mask_table(&rows).latex();
        assert!(latex.contains("hsv\\_crop\\_exclusion"));
        assert!(latex.contains("not evaluated"));
    }
}
