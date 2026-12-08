//! Данные вкладки «Графики»: таблица FPS и график «скорость — точность».
//!
//! Источники — сохранённые замеры `visual_app/fps_results.json` и манифесты
//! прогонов `experiments/reproductions/*/manifest.json`. Разбор, сортировка и
//! генерация LaTeX вынесены в чистые функции, поэтому их можно проверить без
//! окна: таблица собирается как booktabs-код, а график — как pgfplots-блок с
//! теми же числами, что и на экране.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

pub const FPS_RESULTS_PATH: &str = "visual_app/fps_results.json";
pub const REPRODUCTIONS_DIR: &str = "experiments/reproductions";

/// Цвет точек и подписи графика: тот же в LaTeX и PNG.
const ACCENT: &str = "#8B7CF5";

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

/// Точность модели из последнего завершённого прогона в `experiments/reproductions`.
#[derive(Clone, Debug, Default)]
pub struct AccuracyRow {
    pub model: String,
    /// Подпись выбранной метрики: «mAP50-95», «mAP50», «mIoU».
    pub label: String,
    pub value: f64,
    /// Каталог прогона, из которого взято число.
    pub run: String,
}

/// Всё, что страница «Графики» читает с диска.
#[derive(Clone, Debug, Default)]
pub struct ChartsData {
    pub fps: Vec<FpsRow>,
    pub accuracy: Vec<AccuracyRow>,
    /// Чего не хватает и что не удалось разобрать.
    pub warnings: Vec<String>,
}

impl ChartsData {
    /// Читает доступные артефакты; отсутствие файла — предупреждение, не ошибка.
    pub fn load(root: &Path) -> Self {
        let mut data = Self::default();
        match fs::read_to_string(root.join(FPS_RESULTS_PATH)) {
            Ok(raw) => match serde_json::from_str::<Value>(&raw) {
                Ok(value) => {
                    data.fps = parse_fps(&value);
                    if data.fps.is_empty() {
                        data.warnings
                            .push(format!("{FPS_RESULTS_PATH}: нет положительных замеров"));
                    }
                }
                Err(error) => data.warnings.push(format!("{FPS_RESULTS_PATH}: {error}")),
            },
            Err(_) => data.warnings.push(format!("не найден {FPS_RESULTS_PATH}")),
        }
        data.accuracy = parse_accuracy(&root.join(REPRODUCTIONS_DIR));
        if data.accuracy.is_empty() {
            data.warnings.push(format!(
                "{REPRODUCTIONS_DIR}: нет завершённых прогонов с метрикой"
            ));
        }
        data
    }
}

/// Столбцы таблицы FPS в порядке заголовка.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpsSortColumn {
    Model,
    Fps,
    MedianMs,
    P95Ms,
    Device,
    Weights,
    Measured,
}

impl FpsSortColumn {
    const ORDER: [Self; 7] = [
        Self::Model,
        Self::Fps,
        Self::MedianMs,
        Self::P95Ms,
        Self::Device,
        Self::Weights,
        Self::Measured,
    ];

    /// Колонка по индексу в заголовке таблицы.
    pub fn from_index(index: usize) -> Option<Self> {
        Self::ORDER.get(index).copied()
    }

    /// Числовые колонки: у FPS сверху быстрые, у задержек — меньшие.
    pub fn starts_descending(self) -> bool {
        matches!(self, Self::Fps)
    }

    /// Название для примечания к LaTeX-таблице.
    pub fn latex_label(self) -> &'static str {
        match self {
            Self::Model => "Model",
            Self::Fps => "FPS",
            Self::MedianMs => "Median (ms)",
            Self::P95Ms => "p95 (ms)",
            Self::Device => "Device",
            Self::Weights => "Weights",
            Self::Measured => "Measured",
        }
    }
}

/// Текущая сортировка таблицы FPS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FpsSort {
    pub column: FpsSortColumn,
    pub descending: bool,
}

impl Default for FpsSort {
    fn default() -> Self {
        // По умолчанию — самые быстрые модели сверху.
        Self {
            column: FpsSortColumn::Fps,
            descending: true,
        }
    }
}

impl FpsSort {
    /// Повторный клик по тому же столбцу меняет направление, новый столбец
    /// начинает с направления по умолчанию для своего типа.
    pub fn toggle(self, column: FpsSortColumn) -> Self {
        if self.column == column {
            Self {
                column,
                descending: !self.descending,
            }
        } else {
            Self {
                column,
                descending: column.starts_descending(),
            }
        }
    }
}

/// Сортирует строки таблицы; значения без числа всегда остаются внизу.
pub fn sorted_fps(rows: &[FpsRow], sort: FpsSort) -> Vec<FpsRow> {
    let mut sorted = rows.to_vec();
    sorted.sort_by(|left, right| {
        let primary = match sort.column {
            FpsSortColumn::Model => text_order(&left.model, &right.model, sort.descending),
            FpsSortColumn::Fps => number_order(left.fps, right.fps, sort.descending),
            FpsSortColumn::MedianMs => {
                number_order(left.median_ms, right.median_ms, sort.descending)
            }
            FpsSortColumn::P95Ms => number_order(left.p95_ms, right.p95_ms, sort.descending),
            FpsSortColumn::Device => text_order(&left.device, &right.device, sort.descending),
            FpsSortColumn::Weights => text_order(
                &weights_label(&left.weights_kind),
                &weights_label(&right.weights_kind),
                sort.descending,
            ),
            FpsSortColumn::Measured => {
                text_order(&left.measured_at, &right.measured_at, sort.descending)
            }
        };
        // При равенстве порядок предсказуем: по имени модели.
        primary.then_with(|| text_order(&left.model, &right.model, false))
    });
    sorted
}

fn text_order(left: &str, right: &str, descending: bool) -> Ordering {
    let ordering = left.to_lowercase().cmp(&right.to_lowercase());
    if descending {
        ordering.reverse()
    } else {
        ordering
    }
}

fn number_order(left: Option<f64>, right: Option<f64>, descending: bool) -> Ordering {
    match (finite(left), finite(right)) {
        (Some(left), Some(right)) => {
            let ordering = left.total_cmp(&right);
            if descending {
                ordering.reverse()
            } else {
                ordering
            }
        }
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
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

/// Точка графика: две величины и подпись (например, модель).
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
    pub x_label: String,
    pub y_label: String,
    /// Знаков после запятой на осях: у FPS и точности разная точность.
    pub x_decimals: usize,
    pub y_decimals: usize,
    pub points: Vec<FigurePoint>,
    pub y_range: Option<(f64, f64)>,
    pub caption: String,
    pub label: String,
}

impl Figure {
    /// Есть ли хотя бы одна точка.
    pub fn has_data(&self) -> bool {
        !self.points.is_empty()
    }

    /// JSON-запрос для `bridge/main.py figure`; `output` — полный путь к PNG.
    pub fn spec(&self, output: &str) -> Value {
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
            "kind": "scatter",
            "title": self.title,
            "x_label": self.x_label,
            "y_label": self.y_label,
            "categories": Vec::<String>::new(),
            "series": Vec::<Value>::new(),
            "points": points,
            "y_range": self.y_range.map(|(low, high)| [low, high]),
            "width": 4.4,
            "height": 3.1,
            "dpi": 300,
            "output": output,
        })
    }

    /// Полный pgfplots-блок для вставки в статью.
    pub fn latex(&self) -> String {
        let mut out = String::new();
        out.push_str("% generated by visual_app\n");
        out.push_str("\\begin{figure}[t]\n");
        out.push_str("  \\centering\n");
        out.push_str(&format!(
            "  \\definecolor{{va8B7CF5}}{{HTML}}{{{}}}\n",
            ACCENT.trim_start_matches('#')
        ));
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
        out.push_str(
            "      only marks,\n      mark=*,\n      mark size=1.8pt,\n      \
             point meta=explicit symbolic,\n      nodes near coords,\n      \
             nodes near coords style={font=\\scriptsize, anchor=south west},\n",
        );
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
            "      \\addplot+[draw=va8B7CF5, fill=va8B7CF5] coordinates {{{}}};\n",
            coords.trim_end()
        ));
        out.push_str("    \\end{axis}\n");
        out.push_str("  \\end{tikzpicture}\n");
        out.push_str(&format!("  \\caption{{{}}}\n", escape_latex(&self.caption)));
        out.push_str(&format!("  \\label{{{}}}\n", self.label));
        out.push_str("\\end{figure}\n");
        out
    }
}

/// Таблица замеров FPS; строки уже должны быть отсортированы.
pub fn fps_table(rows: &[FpsRow], sort: FpsSort) -> LatexTable {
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
        note: Some(format!(
            "Batch size 1 after warm-up; values are not comparable across devices. \
             Sorted by {}, {}",
            sort.column.latex_label(),
            if sort.descending {
                "descending"
            } else {
                "ascending"
            }
        )),
    }
}

/// Точки «FPS — точность»: нужны и замер скорости, и завершённый прогон.
pub fn fps_accuracy_points(fps: &[FpsRow], accuracy: &[AccuracyRow]) -> Vec<FigurePoint> {
    let by_model = accuracy_by_model(accuracy);
    let mut points: Vec<FigurePoint> = fps
        .iter()
        .filter_map(|row| {
            let value = finite(row.fps).filter(|value| *value > 0.0)?;
            let accuracy = by_model.get(&model_key(&row.model))?;
            if !accuracy.value.is_finite() {
                return None;
            }
            Some(FigurePoint {
                x: value,
                y: accuracy.value,
                label: row.model.clone(),
            })
        })
        .collect();
    // Легенда под графиком повторяет порядок таблицы: самые быстрые первыми.
    points.sort_by(|left, right| right.x.total_cmp(&left.x));
    points
}

/// Модели, у которых есть замер FPS, но нет точности.
pub fn fps_models_without_accuracy(fps: &[FpsRow], accuracy: &[AccuracyRow]) -> Vec<String> {
    let by_model = accuracy_by_model(accuracy);
    let mut missing: Vec<String> = fps
        .iter()
        .filter(|row| finite(row.fps).is_some() && !by_model.contains_key(&model_key(&row.model)))
        .map(|row| row.model.clone())
        .collect();
    missing.sort();
    missing.dedup();
    missing
}

/// Происхождение чисел на графике: «модель ← каталог прогона», без повторов.
pub fn accuracy_provenance(fps: &[FpsRow], accuracy: &[AccuracyRow]) -> Vec<String> {
    let by_model = accuracy_by_model(accuracy);
    let mut provenance: Vec<String> = Vec::new();
    for row in fps {
        let Some(source) = by_model.get(&model_key(&row.model)) else {
            continue;
        };
        let entry = format!("{} ← {}", row.model, source.run);
        if !provenance.contains(&entry) {
            provenance.push(entry);
        }
    }
    provenance
}

/// График «скорость — точность» по моделям с обоими числами.
pub fn fps_accuracy_figure(fps: &[FpsRow], accuracy: &[AccuracyRow]) -> Figure {
    Figure {
        key: "fps_accuracy",
        file: "fps_accuracy.png",
        title: "FPS versus accuracy".into(),
        x_label: "FPS".into(),
        y_label: accuracy_axis_label(fps, accuracy),
        x_decimals: 1,
        y_decimals: 3,
        points: fps_accuracy_points(fps, accuracy),
        y_range: None,
        caption: "Measured inference throughput against detection accuracy.".into(),
        label: "fig:fps_accuracy".into(),
    }
}

fn accuracy_by_model(accuracy: &[AccuracyRow]) -> HashMap<String, &AccuracyRow> {
    let mut by_model: HashMap<String, &AccuracyRow> = HashMap::new();
    for row in accuracy {
        // Список уже содержит один прогон на модель, но ключ не должен
        // зависеть от суффикса весов в соседнем артефакте.
        by_model.entry(model_key(&row.model)).or_insert(row);
    }
    by_model
}

/// `yolov8n.pt` и `yolov8n` — одна модель.
fn model_key(name: &str) -> String {
    let trimmed = name.trim();
    let base = trimmed.strip_suffix(".pt").unwrap_or(trimmed);
    base.trim().to_ascii_lowercase()
}

fn accuracy_axis_label(fps: &[FpsRow], accuracy: &[AccuracyRow]) -> String {
    let by_model = accuracy_by_model(accuracy);
    let mut labels: Vec<&str> = fps
        .iter()
        .filter_map(|row| by_model.get(&model_key(&row.model)))
        .map(|row| row.label.as_str())
        .collect();
    labels.sort_unstable();
    labels.dedup();
    match labels.as_slice() {
        [only] => (*only).to_string(),
        // Разные задачи дают несравнимые метрики: подпись без конкретики.
        [] | [_, _, ..] => "Score".into(),
    }
}

fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|value| value.is_finite())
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

/// Путь к каталогу фигур статьи относительно корня репозитория.
pub fn publication_dir(root: &Path) -> PathBuf {
    root.join("experiments").join("figures").join("publication")
}

// --- разбор файлов ---

fn parse_fps(value: &Value) -> Vec<FpsRow> {
    let Some(object) = value.as_object() else {
        return Vec::new();
    };
    let mut rows: Vec<FpsRow> = object
        .iter()
        .filter_map(|(model, point)| {
            let point = point.as_object()?;
            let fps = point.get("fps").and_then(Value::as_f64);
            if !fps
                .map(|value| value.is_finite() && value > 0.0)
                .unwrap_or(false)
            {
                return None;
            }
            Some(FpsRow {
                model: model.clone(),
                fps,
                median_ms: finite(point.get("median_ms").and_then(Value::as_f64)),
                p95_ms: finite(point.get("p95_ms").and_then(Value::as_f64)),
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

/// Точность по манифестам прогонов: у каждой модели — последний завершённый.
///
/// Исторический `experiments/results/yolo/model_comparison.csv` намеренно не
/// используется: это прогон на 110 изображениях, а не baseline новой статьи.
fn parse_accuracy(directory: &Path) -> Vec<AccuracyRow> {
    let Ok(entries) = fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut runs: Vec<(String, Value)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Ok(raw) = fs::read_to_string(path.join("manifest.json")) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        if value.get("status").and_then(Value::as_str) != Some("complete") {
            continue;
        }
        let Some(name) = path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
        else {
            continue;
        };
        runs.push((name, value));
    }
    // Имя каталога — «модель-время-хеш»: лексический порядок совпадает
    // с хронологическим, поэтому поздние прогоны перекрывают ранние.
    runs.sort_by(|left, right| left.0.cmp(&right.0));
    let mut latest: HashMap<String, AccuracyRow> = HashMap::new();
    for (run, value) in runs {
        let Some(model) = value.pointer("/model/id").and_then(Value::as_str) else {
            continue;
        };
        let task = value
            .pointer("/model/task")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let Some((label, metric)) = pick_metric(value.get("metrics"), task) else {
            continue;
        };
        latest.insert(
            model_key(model),
            AccuracyRow {
                model: model.to_string(),
                label,
                value: metric,
                run,
            },
        );
    }
    let mut rows: Vec<AccuracyRow> = latest.into_values().collect();
    rows.sort_by(|left, right| left.model.cmp(&right.model));
    rows
}

/// Правила те же, что у моста (`_pick_metric`), чтобы страницы «Модели» и
/// «Графики» не показывали разные числа для одной модели.
fn pick_metric(metrics: Option<&Value>, task: &str) -> Option<(String, f64)> {
    let metrics = metrics?.as_object()?;
    // При равном приоритете выигрывает ключ по алфавиту — так же, как в мосте.
    let mut best: Option<(u8, String, String, f64)> = None;
    for (key, value) in metrics {
        let Some(value) = value.as_f64().filter(|value| value.is_finite()) else {
            continue;
        };
        let Some(score) = metric_score(key, task) else {
            continue;
        };
        let better = match &best {
            None => true,
            Some((best_score, best_key, _, _)) => {
                score > *best_score || (score == *best_score && key < best_key)
            }
        };
        if better {
            best = Some((score, key.clone(), metric_label(key), value));
        }
    }
    best.map(|(_, _, label, value)| (label, value))
}

/// Приоритет метрик: mAP50-95 важнее mAP50, маски — для сегментации,
/// mIoU — для семантики.
fn metric_score(key: &str, task: &str) -> Option<u8> {
    let low = key.to_ascii_lowercase();
    if task == "semantic" && low.contains("miou") {
        return Some(50);
    }
    if !low.contains("map") {
        return None;
    }
    let trimmed = low.trim_end_matches([')', '.', ' ']);
    let mut score: u8 = if low.contains("50-95") || low.contains("50_95") || trimmed.ends_with("map")
    {
        40
    } else if low.contains("map50") || low.contains("map_50") {
        20
    } else if low.contains("map75") || low.contains("map_75") {
        5
    } else {
        10
    };
    let mask = low.contains("(m)") || low.contains("segm") || low.contains("mask");
    if task == "segment" {
        // Для сегментации основная метрика — по маскам.
        if mask {
            score += 8;
        }
    } else if mask {
        score = score.saturating_sub(12);
    }
    if low.contains("ema") {
        // Регулярная метрика важнее сглаженной EMA при прочих равных.
        score = score.saturating_sub(1);
    }
    Some(score)
}

fn metric_label(key: &str) -> String {
    let low = key.to_ascii_lowercase();
    let base = if low.contains("miou") {
        "mIoU"
    } else if low.contains("50-95") || low.contains("50_95") {
        "mAP50-95"
    } else if low.contains("map75") || low.contains("map_75") {
        "mAP75"
    } else if low.contains("map50") || low.contains("map_50") {
        "mAP50"
    } else {
        "mAP"
    };
    let mask = low.contains("(m)") || low.contains("segm") || low.contains("mask");
    if mask {
        format!("{base}(M)")
    } else {
        base.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("visual_app_figures_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(path.join("visual_app")).unwrap();
        fs::create_dir_all(path.join(REPRODUCTIONS_DIR)).unwrap();
        path
    }

    fn row(model: &str, fps: Option<f64>, median: Option<f64>) -> FpsRow {
        FpsRow {
            model: model.into(),
            fps,
            median_ms: median,
            p95_ms: median.map(|value| value * 1.2),
            device: "mps".into(),
            weights_kind: "trained".into(),
            measured_at: "2026-12-05T14:34:21+00:00".into(),
        }
    }

    fn accuracy_row(model: &str, label: &str, value: f64) -> AccuracyRow {
        AccuracyRow {
            model: model.into(),
            label: label.into(),
            value,
            run: format!("{model}-20261205T000000Z-test"),
        }
    }

    fn models(rows: &[FpsRow]) -> Vec<&str> {
        rows.iter().map(|row| row.model.as_str()).collect()
    }

    #[test]
    fn fps_rows_are_parsed_and_sorted_by_speed() {
        let value: Value = serde_json::from_str(
            r#"{"a":{"fps":10,"device":"cpu"},"b":{"fps":50,"device":"cuda:0"},
                "c":{"fps":0.0},"d":{"fps":null}}"#,
        )
        .unwrap();
        let rows = parse_fps(&value);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].model, "b");
        assert_eq!(rows[1].model, "a");
        assert_eq!(rows[0].device, "cuda:0");
        assert_eq!(short_time("2026-12-04T11:40:29+00:00"), "2026-12-04 11:40");
        assert_eq!(short_time(""), "---");
    }

    #[test]
    fn default_sort_puts_the_fastest_first() {
        let rows = vec![
            row("slow", Some(10.0), Some(100.0)),
            row("fast", Some(30.0), Some(33.0)),
            row("mid", Some(20.0), Some(50.0)),
        ];
        let sorted = sorted_fps(&rows, FpsSort::default());
        assert_eq!(models(&sorted), vec!["fast", "mid", "slow"]);
    }

    #[test]
    fn numeric_sorting_flips_direction_and_keeps_missing_last() {
        let rows = vec![
            row("a", Some(10.0), None),
            row("b", Some(30.0), Some(5.0)),
            row("c", None, Some(7.0)),
        ];
        let descending = FpsSort {
            column: FpsSortColumn::Fps,
            descending: true,
        };
        assert_eq!(models(&sorted_fps(&rows, descending)), vec!["b", "a", "c"]);
        let ascending = FpsSort {
            column: FpsSortColumn::Fps,
            descending: false,
        };
        assert_eq!(models(&sorted_fps(&rows, ascending)), vec!["a", "b", "c"]);

        let by_median = FpsSort {
            column: FpsSortColumn::MedianMs,
            descending: true,
        };
        assert_eq!(models(&sorted_fps(&rows, by_median)), vec!["c", "b", "a"]);
    }

    #[test]
    fn text_sorting_is_case_insensitive() {
        let mut rows = vec![
            row("YOLOv8s", Some(1.0), None),
            row("yolov12n", Some(2.0), None),
        ];
        rows[0].device = "CPU".into();
        rows[1].device = "mps".into();
        let by_model = FpsSort {
            column: FpsSortColumn::Model,
            descending: false,
        };
        assert_eq!(
            models(&sorted_fps(&rows, by_model)),
            vec!["yolov12n", "YOLOv8s"]
        );
        let by_device = FpsSort {
            column: FpsSortColumn::Device,
            descending: false,
        };
        assert_eq!(
            models(&sorted_fps(&rows, by_device)),
            vec!["YOLOv8s", "yolov12n"]
        );
        let by_model_desc = FpsSort {
            column: FpsSortColumn::Model,
            descending: true,
        };
        assert_eq!(
            models(&sorted_fps(&rows, by_model_desc)),
            vec!["YOLOv8s", "yolov12n"]
        );
    }

    #[test]
    fn toggle_uses_the_natural_direction_of_the_column() {
        let sort = FpsSort::default();
        let by_model = sort.toggle(FpsSortColumn::Model);
        assert_eq!(by_model.column, FpsSortColumn::Model);
        assert!(!by_model.descending);
        let flipped = by_model.toggle(FpsSortColumn::Model);
        assert!(flipped.descending);
        let by_fps = flipped.toggle(FpsSortColumn::Fps);
        assert_eq!(by_fps.column, FpsSortColumn::Fps);
        assert!(by_fps.descending);
        let flipped_fps = by_fps.toggle(FpsSortColumn::Fps);
        assert!(!flipped_fps.descending);
        // Задержка: сначала самые низкие значения.
        let by_median = sort.toggle(FpsSortColumn::MedianMs);
        assert_eq!(by_median.column, FpsSortColumn::MedianMs);
        assert!(!by_median.descending);
        let by_p95 = sort.toggle(FpsSortColumn::P95Ms);
        assert!(!by_p95.descending);
    }

    #[test]
    fn fps_table_contains_booktabs_source_and_sort_note() {
        let rows = vec![row("yolov8n", Some(29.231), Some(33.54))];
        let table = fps_table(
            &rows,
            FpsSort {
                column: FpsSortColumn::MedianMs,
                descending: false,
            },
        );
        let latex = table.latex();
        assert!(latex.contains("\\toprule"));
        assert!(latex.contains("yolov8n & 29.2 & 33.54 & 40.25 & mps & trained"));
        assert!(latex.contains("\\label{tab:fps}"));
        assert!(latex.contains("\\detokenize{visual_app/fps_results.json}"));
        assert!(latex.contains("Sorted by Median (ms), ascending."));
        assert!(!latex.contains(".."), "примечание не должно кончаться точкой");
    }

    #[test]
    fn accuracy_takes_latest_complete_run_per_model() {
        let root = temp_root("accuracy");
        let write = |name: &str, status: &str, map50_95: &str| {
            let directory = root.join(REPRODUCTIONS_DIR).join(name);
            fs::create_dir_all(&directory).unwrap();
            let model = name.split('-').next().unwrap();
            fs::write(
                directory.join("manifest.json"),
                format!(
                    r#"{{"status":"{status}",
                        "model":{{"id":"{model}","task":"detect"}},
                        "metrics":{{"metrics/mAP50(B)":0.9,"metrics/mAP50-95(B)":{map50_95}}}}}"#
                ),
            )
            .unwrap();
        };
        write("yolov8n-20260101T000000Z-aaaa", "complete", "0.5000");
        write("yolov8n-20260202T000000Z-bbbb", "complete", "0.7000");
        write("yolov8s-20260303T000000Z-cccc", "failed", "0.9000");

        let rows = parse_accuracy(&root.join(REPRODUCTIONS_DIR));
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.model, "yolov8n");
        assert_eq!(row.label, "mAP50-95");
        assert!((row.value - 0.7).abs() < 1e-9);
        assert_eq!(row.run, "yolov8n-20260202T000000Z-bbbb");
    }

    #[test]
    fn accuracy_prefers_map50_95_over_map50() {
        let metrics: Value = serde_json::from_str(
            r#"{"metrics/mAP50(B)":0.99,"metrics/mAP50-95(B)":0.88,
                "metrics/precision(B)":0.97,"fitness":0.88}"#,
        )
        .unwrap();
        assert_eq!(
            pick_metric(Some(&metrics), "detect"),
            Some(("mAP50-95".to_string(), 0.88))
        );
        assert_eq!(pick_metric(None, "detect"), None);
        assert_eq!(pick_metric(Some(&metrics), "detect").unwrap().0, "mAP50-95");
    }

    #[test]
    fn accuracy_reads_mmdet_and_segment_keys() {
        let mmdet: Value = serde_json::from_str(
            r#"{"val/bbox_mAP":0.40,"val/bbox_mAP_50":0.60,"val/ema_mAP":0.39}"#,
        )
        .unwrap();
        assert_eq!(
            pick_metric(Some(&mmdet), "detect"),
            Some(("mAP".to_string(), 0.40))
        );
        let segment: Value = serde_json::from_str(
            r#"{"metrics/mAP50-95(B)":0.50,"metrics/mAP50-95(M)":0.42}"#,
        )
        .unwrap();
        assert_eq!(
            pick_metric(Some(&segment), "segment"),
            Some(("mAP50-95(M)".to_string(), 0.42))
        );
    }

    #[test]
    fn missing_sources_only_warn() {
        let root = temp_root("missing");
        fs::remove_dir_all(root.join(REPRODUCTIONS_DIR)).unwrap();
        let data = ChartsData::load(&root);
        assert_eq!(data.warnings.len(), 2, "{:?}", data.warnings);
        assert!(data.fps.is_empty());
        assert!(data.accuracy.is_empty());
    }

    #[test]
    fn points_join_both_sources_and_skip_unpaired_models() {
        let fps = vec![
            row("yolov8n.pt", Some(29.2), Some(33.5)),
            row("yolov8s", Some(32.1), Some(30.0)),
            row("yolov12n", Some(26.5), Some(37.5)),
        ];
        let accuracy = vec![
            accuracy_row("yolov8n", "mAP50-95", 0.75),
            accuracy_row("yolov8s", "mAP50-95", 0.70),
        ];
        let points = fps_accuracy_points(&fps, &accuracy);
        assert_eq!(points.len(), 2);
        assert_eq!(points[0].label, "yolov8s");
        assert_eq!(points[1].label, "yolov8n.pt");
        assert_eq!(
            fps_models_without_accuracy(&fps, &accuracy),
            vec!["yolov12n"]
        );
        assert_eq!(accuracy_axis_label(&fps, &accuracy), "mAP50-95");
    }

    #[test]
    fn scatter_spec_serialises_points() {
        let fps = vec![row("yolov8n", Some(29.2), Some(33.5))];
        let accuracy = vec![accuracy_row("yolov8n", "mAP50-95", 0.75)];
        let figure = fps_accuracy_figure(&fps, &accuracy);
        let spec = figure.spec("C:/tmp/x.png");
        assert_eq!(spec["kind"], "scatter");
        assert_eq!(spec["points"][0]["label"], "yolov8n");
        assert_eq!(spec["output"], "C:/tmp/x.png");
        assert_eq!(spec["dpi"], 300);
    }

    #[test]
    fn figure_latex_has_coordinates_and_caption() {
        let fps = vec![row("yolov8n", Some(29.231), Some(33.5))];
        let accuracy = vec![accuracy_row("yolov8n", "mAP50-95", 0.75)];
        let figure = fps_accuracy_figure(&fps, &accuracy);
        assert!(figure.has_data());
        let latex = figure.latex();
        assert!(latex.contains("coordinates {(29.231,0.75) [yolov8n]}"));
        assert!(
            latex.contains("\\caption{Measured inference throughput against detection accuracy.}")
        );
        assert!(latex.contains("\\label{fig:fps_accuracy}"));
        assert!(latex.contains("ylabel={mAP50-95}"));
    }

    #[test]
    fn unpaired_rows_produce_empty_figure() {
        let fps = vec![row("yolov8n", Some(29.2), Some(33.5))];
        let figure = fps_accuracy_figure(&fps, &[]);
        assert!(!figure.has_data());
        assert_eq!(figure.points.len(), 0);
    }

    #[test]
    fn latex_escapes_user_values() {
        assert_eq!(escape_latex("a_b&c%d"), "a\\_b\\&c\\%d");
        assert_eq!(
            escape_latex("x~y^z"),
            "x\\textasciitilde{}y\\textasciicircum{}z"
        );
    }

    #[test]
    fn missing_metrics_become_dashes() {
        assert_eq!(metric_cell(None, 3), "---");
        assert_eq!(metric_cell(Some(0.5), 3), "0.500");
        assert_eq!(metric_cell(Some(f64::NAN), 3), "---");
    }
}
