//! Данные вкладки «Графики»: таблица FPS и график «скорость — точность».
//!
//! Источники — сохранённые замеры `visual_app/fps_results.json` (включая
//! историю) и манифесты прогонов `experiments/reproductions/*/manifest.json`
//! (все завершённые прогоны с метрикой). Разбор, выбор конкретного замера и
//! прогона, сортировка и генерация LaTeX/PGF вынесены в чистые функции,
//! поэтому их можно проверить без окна: таблица собирается как booktabs-код,
//! а график — как pgfplots-блок с теми же числами, что и на экране.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

pub const FPS_RESULTS_PATH: &str = "visual_app/fps_results.json";
pub const REPRODUCTIONS_DIR: &str = "experiments/reproductions";

/// Цвет точек и подписи графика: тот же в LaTeX и PNG.
const ACCENT: &str = "#8B7CF5";

/// Один замер FPS из `visual_app/fps_results.json`.
///
/// Поля верхнего уровня файла повторяют последний замер; `history` хранит все
/// сохранённые замеры модели, новые первыми, чтобы их можно было выбрать вручную.
#[derive(Clone, Debug, Default)]
pub struct FpsRow {
    pub model: String,
    pub fps: Option<f64>,
    pub median_ms: Option<f64>,
    pub p95_ms: Option<f64>,
    pub mean_ms: Option<f64>,
    pub device: String,
    pub mode: String,
    pub weights_kind: String,
    pub measured_at: String,
    /// Фактическая длительность замера и запрошенное окно замера, секунды.
    pub elapsed_s: Option<f64>,
    pub duration_s: Option<f64>,
    pub frames: Option<u64>,
    pub image_count: Option<u64>,
    /// Все замеры модели, новые первыми; у самих элементов истории пусто.
    pub history: Vec<FpsRow>,
}

impl FpsRow {
    /// Замер по индексу в истории; индекс вне диапазона — самый новый.
    pub fn measurement(&self, index: Option<usize>) -> &Self {
        let index = index.unwrap_or(0);
        self.history.get(index).unwrap_or(self)
    }
}

/// Один завершённый прогон обучения с метрикой; имя каталога остаётся только
/// внутренним ключом, а в интерфейсе показываются читаемые числа.
#[derive(Clone, Debug, Default)]
pub struct RunChoice {
    /// Каталог прогона `experiments/reproductions/<run>`.
    pub run: String,
    /// Подпись выбранной метрики: «mAP50-95», «mAP50», «mIoU».
    pub label: String,
    pub value: f64,
    /// Все отображаемые метрики прогона, включая основную.
    pub metrics: Vec<(String, f64)>,
    pub epochs: Option<u32>,
    pub image_size: Option<u32>,
    pub batch: Option<u32>,
    pub device: String,
    /// Длительность обучения из `results.csv`, секунды.
    pub duration_s: Option<f64>,
    /// Читаемая дата прогона: «2026-12-05 14:10».
    pub modified: String,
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
    /// Все завершённые прогоны модели с метрикой, новые первыми.
    pub runs: Vec<RunChoice>,
}

impl AccuracyRow {
    /// Прогон по имени каталога; если он исчез после обновления — последний.
    pub fn run_choice(&self, run: Option<&str>) -> &RunChoice {
        run.and_then(|name| self.runs.iter().find(|choice| choice.run == name))
            .or_else(|| self.runs.first())
            .unwrap_or(&EMPTY_RUN)
    }
}

/// Запасной вариант для `AccuracyRow` без прогонов: никогда не попадает в
/// выбор, но избавляет `run_choice` от паники.
static EMPTY_RUN: RunChoice = RunChoice {
    run: String::new(),
    label: String::new(),
    value: f64::NAN,
    metrics: Vec::new(),
    epochs: None,
    image_size: None,
    batch: None,
    device: String::new(),
    duration_s: None,
    modified: String::new(),
};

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

/// Строки таблицы с выбранным для каждой модели замером FPS.
///
/// `selection` отображает имя модели на индекс в `FpsRow::history`. Отсутствие
/// записи или устаревший индекс означают самый новый замер.
pub fn selected_fps(rows: &[FpsRow], selection: &HashMap<String, usize>) -> Vec<FpsRow> {
    rows.iter()
        .map(|row| {
            let mut selected = row.measurement(selection.get(&row.model).copied()).clone();
            selected.model = row.model.clone();
            selected.history = row.history.clone();
            selected
        })
        .collect()
}

/// Точность с выбранным для каждой модели прогоном обучения.
///
/// `selection` отображает имя модели на каталог прогона; неизвестное имя
/// означает последний завершённый прогон, как и раньше.
pub fn selected_accuracy(
    rows: &[AccuracyRow],
    selection: &HashMap<String, String>,
) -> Vec<AccuracyRow> {
    rows.iter()
        .map(|row| {
            let choice = row.run_choice(selection.get(&row.model).map(String::as_str));
            AccuracyRow {
                model: row.model.clone(),
                label: choice.label.clone(),
                value: choice.value,
                run: choice.run.clone(),
                runs: row.runs.clone(),
            }
        })
        .collect()
}

/// Точность модели по её имени в замере FPS (`yolov8n.pt` и `yolov8n` — одна).
pub fn accuracy_for<'a>(model: &str, accuracy: &'a [AccuracyRow]) -> Option<&'a AccuracyRow> {
    accuracy_by_model(accuracy).get(&model_key(model)).copied()
}

/// Читаемая подпись одного замера для списка выбора.
pub fn fps_measurement_title(row: &FpsRow) -> String {
    match row.fps.filter(|value| value.is_finite()) {
        Some(fps) => format!("{fps:.1} FPS"),
        None => "FPS нет".into(),
    }
}

/// Подробности замера: задержки, длительность, кадры, устройство и дата.
pub fn fps_measurement_details(row: &FpsRow) -> String {
    let mut parts = Vec::new();
    if let Some(median) = finite(row.median_ms) {
        parts.push(format!("медиана {median:.2} мс"));
    } else if let Some(mean) = finite(row.mean_ms) {
        parts.push(format!("среднее {mean:.2} мс"));
    }
    if let Some(p95) = finite(row.p95_ms) {
        parts.push(format!("p95 {p95:.2} мс"));
    }
    if let Some(elapsed) = finite(row.elapsed_s) {
        parts.push(format!("замер {elapsed:.1} с"));
    } else if let Some(duration) = finite(row.duration_s) {
        parts.push(format!("окно {duration:.1} с"));
    }
    if let Some(frames) = row.frames {
        parts.push(plural_ru(frames, "кадр", "кадра", "кадров"));
    }
    if let Some(images) = row.image_count {
        parts.push(plural_ru(images, "изображение", "изображения", "изображений"));
    }
    if !row.device.is_empty() {
        parts.push(row.device.clone());
    }
    if !row.weights_kind.is_empty() {
        parts.push(format!("веса: {}", weights_label(&row.weights_kind)));
    }
    if !row.mode.is_empty() && row.mode != "direct" {
        parts.push(row.mode.clone());
    }
    if !row.measured_at.is_empty() {
        parts.push(short_time(&row.measured_at));
    }
    parts.join(" · ")
}

/// Читаемый заголовок прогона: основная метрика вместо имени каталога.
pub fn run_choice_title(choice: &RunChoice) -> String {
    if choice.label.is_empty() {
        "метрики нет".into()
    } else {
        format!("{} {:.3}", choice.label, choice.value)
    }
}

/// Остальные метрики, число эпох, размер, длительность и дата прогона.
pub fn run_choice_details(choice: &RunChoice) -> String {
    let mut parts = Vec::new();
    for (label, value) in choice
        .metrics
        .iter()
        .filter(|(label, _)| label != &choice.label)
        .take(4)
    {
        parts.push(format!("{label} {value:.3}"));
    }
    if let Some(epochs) = choice.epochs {
        parts.push(plural_ru(epochs.into(), "эпоха", "эпохи", "эпох"));
    }
    if let Some(size) = choice.image_size {
        parts.push(format!("{size} px"));
    }
    if let Some(batch) = choice.batch {
        parts.push(format!("батч {batch}"));
    }
    if let Some(duration) = finite(choice.duration_s) {
        parts.push(format!("обучение {}", format_seconds(duration)));
    }
    if !choice.device.is_empty() {
        parts.push(choice.device.clone());
    }
    if !choice.modified.is_empty() {
        parts.push(choice.modified.clone());
    }
    parts.join(" · ")
}

/// Короткая подпись выбранного прогона для провенанса под графиком.
pub fn run_provenance(choice: &RunChoice) -> String {
    let mut parts = vec![run_choice_title(choice)];
    if let Some(epochs) = choice.epochs {
        parts.push(plural_ru(epochs.into(), "эпоха", "эпохи", "эпох"));
    }
    if let Some(duration) = finite(choice.duration_s) {
        parts.push(format!("обучение {}", format_seconds(duration)));
    }
    if !choice.modified.is_empty() {
        parts.push(choice.modified.clone());
    }
    parts.join(" · ")
}

/// Русская форма числительного: 1 кадр, 2 кадра, 5 кадров.
fn plural_ru(value: u64, one: &str, few: &str, many: &str) -> String {
    let last_two = value % 100;
    let last = value % 10;
    let word = if (11..=14).contains(&last_two) {
        many
    } else {
        match last {
            1 => one,
            2..=4 => few,
            _ => many,
        }
    };
    format!("{value} {word}")
}

fn format_seconds(seconds: f64) -> String {
    let seconds = seconds.max(0.0);
    if seconds < 60.0 {
        return format!("{seconds:.1} с");
    }
    let total = seconds.round() as u64;
    if total < 3600 {
        return format!("{}:{:02}", total / 60, total % 60);
    }
    format!("{}:{:02}:{:02}", total / 3600, (total / 60) % 60, total % 60)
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
        out.push_str(&self.tikz());
        out.push_str(&format!("  \\caption{{{}}}\n", escape_latex(&self.caption)));
        out.push_str(&format!("  \\label{{{}}}\n", self.label));
        out.push_str("\\end{figure}\n");
        out
    }

    /// Содержимое `.pgf`-файла: только рисунок pgfplots без `figure` и подписи.
    ///
    /// Такой файл вставляется в статью через `\input{...}` внутри собственного
    /// `figure`; подпись и метка остаются в рукописи и не дублируются.
    pub fn pgf(&self) -> String {
        let mut out = String::new();
        out.push_str("% generated by visual_app\n");
        out.push_str(&format!(
            "% caption: {}\n% label: {}\n",
            self.caption.replace('\n', " "),
            self.label
        ));
        out.push_str(&self.tikz());
        out
    }

    /// Имя файла для PGF-выгрузки рядом с PNG.
    pub fn pgf_file(&self) -> String {
        let stem = self.file.strip_suffix(".png").unwrap_or(self.file);
        format!("{stem}.pgf")
    }

    fn tikz(&self) -> String {
        let mut out = String::new();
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
        .filter(|row| {
            finite(row.fps).is_some()
                && by_model
                    .get(&model_key(&row.model))
                    .map(|source| !source.value.is_finite())
                    .unwrap_or(true)
        })
        .map(|row| row.model.clone())
        .collect();
    missing.sort();
    missing.dedup();
    missing
}

/// Происхождение чисел на графике: читаемые параметры выбранного прогона
/// вместо имени каталога `модель-время-хеш`.
pub fn accuracy_provenance(fps: &[FpsRow], accuracy: &[AccuracyRow]) -> Vec<String> {
    let by_model = accuracy_by_model(accuracy);
    let mut provenance: Vec<String> = Vec::new();
    for row in fps {
        let Some(source) = by_model.get(&model_key(&row.model)) else {
            continue;
        };
        if !source.value.is_finite() {
            continue;
        }
        let choice = source.run_choice(Some(&source.run));
        let entry = format!("{} ← {}", row.model, run_provenance(choice));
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
        // В списке уже выбрано по одному прогону на модель, но ключ не должен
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
        .filter(|row| finite(row.fps).is_some())
        .filter_map(|row| by_model.get(&model_key(&row.model)))
        .filter(|row| row.value.is_finite())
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
            let mut row = parse_fps_point(point)?;
            row.model = model.clone();
            let mut history = vec![row.clone()];
            if let Some(items) = point.get("history").and_then(Value::as_array) {
                // В файле история записана по возрастанию времени.
                for item in items.iter().rev() {
                    let Some(mut saved) = parse_fps_point(item) else {
                        continue;
                    };
                    saved.model = model.clone();
                    if !history.iter().any(|other| same_measurement(other, &saved)) {
                        history.push(saved);
                    }
                }
            }
            // Новые замеры первыми; верхний уровень файла — самый последний.
            history.sort_by(|left, right| right.measured_at.cmp(&left.measured_at));
            if let Some(position) = history.iter().position(|other| same_measurement(other, &row)) {
                let newest = history.remove(position);
                history.insert(0, newest);
            }
            row.history = history;
            Some(row)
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

fn parse_fps_point(point: &Value) -> Option<FpsRow> {
    let point = point.as_object()?;
    let fps = point.get("fps").and_then(Value::as_f64);
    if !fps
        .map(|value| value.is_finite() && value > 0.0)
        .unwrap_or(false)
    {
        return None;
    }
    Some(FpsRow {
        model: String::new(),
        fps,
        median_ms: finite(point.get("median_ms").and_then(Value::as_f64)),
        p95_ms: finite(point.get("p95_ms").and_then(Value::as_f64)),
        mean_ms: finite(point.get("mean_ms").and_then(Value::as_f64)),
        device: text_field(point, "device"),
        mode: text_field(point, "mode"),
        weights_kind: text_field(point, "weights_kind"),
        measured_at: text_field(point, "measured_at"),
        elapsed_s: finite(point.get("elapsed_s").and_then(Value::as_f64)),
        duration_s: finite(point.get("duration_s").and_then(Value::as_f64)),
        frames: count_field(point, "frames"),
        image_count: count_field(point, "image_count"),
        history: Vec::new(),
    })
}

/// Один и тот же замер мог попасть и на верхний уровень, и в историю.
fn same_measurement(left: &FpsRow, right: &FpsRow) -> bool {
    if !left.measured_at.is_empty() || !right.measured_at.is_empty() {
        return left.measured_at == right.measured_at;
    }
    left.fps == right.fps
        && left.median_ms == right.median_ms
        && left.device == right.device
        && left.frames == right.frames
}

fn text_field(object: &serde_json::Map<String, Value>, key: &str) -> String {
    object
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

fn count_field(object: &serde_json::Map<String, Value>, key: &str) -> Option<u64> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .or_else(|| {
            object
                .get(key)
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite() && *value >= 0.0)
                .map(|value| value as u64)
        })
}

/// Точность по манифестам прогонов: у каждой модели — все завершённые прогоны
/// с метрикой, новые первыми; по умолчанию выбирается самый новый.
///
/// Исторический `experiments/results/yolo/model_comparison.csv` намеренно не
/// используется: это прогон на 110 изображениях, а не baseline новой статьи.
fn parse_accuracy(directory: &Path) -> Vec<AccuracyRow> {
    let Ok(entries) = fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut runs: Vec<(String, Value, PathBuf)> = Vec::new();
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
        runs.push((name, value, path));
    }
    // Имя каталога — «модель-время-хеш»: лексический порядок совпадает
    // с хронологическим, поэтому поздние прогоны перекрывают ранние.
    runs.sort_by(|left, right| left.0.cmp(&right.0));
    let mut grouped: HashMap<String, (String, Vec<RunChoice>)> = HashMap::new();
    for (run, value, path) in runs {
        let Some(model) = value.pointer("/model/id").and_then(Value::as_str) else {
            continue;
        };
        let Some(choice) = run_choice(&run, &value, &path) else {
            continue;
        };
        grouped
            .entry(model_key(model))
            .or_insert_with(|| (model.to_string(), Vec::new()))
            .1
            .push(choice);
    }
    let mut rows: Vec<AccuracyRow> = grouped
        .into_values()
        .filter_map(|(model, mut choices)| {
            choices.sort_by(|left, right| right.run.cmp(&left.run));
            let default = choices.first()?.clone();
            Some(AccuracyRow {
                model,
                label: default.label,
                value: default.value,
                run: default.run,
                runs: choices,
            })
        })
        .collect();
    rows.sort_by(|left, right| left.model.cmp(&right.model));
    rows
}

/// Описание одного завершённого прогона для списка выбора.
fn run_choice(run: &str, value: &Value, directory: &Path) -> Option<RunChoice> {
    let task = value
        .pointer("/model/task")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let (label, metric) = pick_metric(value.get("metrics"), task)?;
    let duration = finite(value.get("duration_s").and_then(Value::as_f64))
        .or_else(|| run_duration_s(directory));
    Some(RunChoice {
        run: run.to_string(),
        label,
        value: metric,
        metrics: display_metrics(value.get("metrics")),
        epochs: run_epochs(value),
        image_size: run_image_size(value),
        batch: run_batch(value),
        device: run_device(value),
        duration_s: duration,
        modified: run_timestamp(run).unwrap_or_default(),
    })
}

fn run_epochs(value: &Value) -> Option<u32> {
    let requested = value.get("requested_config");
    let effective = value.get("effective_config");
    for source in [requested, effective] {
        for key in ["epochs", "max_epochs"] {
            if let Some(epochs) = source.and_then(|source| json_u32(source.get(key))) {
                return Some(epochs);
            }
        }
    }
    effective
        .and_then(|source| source.pointer("train_config/epochs"))
        .and_then(|value| json_u32(Some(value)))
}

fn run_image_size(value: &Value) -> Option<u32> {
    let requested = value.get("requested_config");
    let effective = value.get("effective_config");
    for source in [requested, effective] {
        for key in ["imgsz", "resolution", "image_size", "input_size"] {
            if let Some(size) = source.and_then(|source| json_u32(source.get(key))) {
                return Some(size);
            }
        }
    }
    None
}

fn run_batch(value: &Value) -> Option<u32> {
    let requested = value.get("requested_config");
    let effective = value.get("effective_config");
    for source in [requested, effective] {
        for key in ["batch", "batch_size"] {
            if let Some(batch) = source.and_then(|source| json_u32(source.get(key))) {
                return Some(batch);
            }
        }
    }
    None
}

fn run_device(value: &Value) -> String {
    value
        .pointer("/requested_config/device")
        .and_then(Value::as_str)
        .or_else(|| {
            value
                .pointer("/effective_config/device")
                .and_then(Value::as_str)
        })
        .unwrap_or_default()
        .to_string()
}

fn json_u32(value: Option<&Value>) -> Option<u32> {
    let value = value?;
    if let Some(number) = value.as_u64() {
        return u32::try_from(number).ok();
    }
    let number = value.as_f64()?.round();
    if number.is_finite() && (0.0..=u32::MAX as f64).contains(&number) {
        Some(number as u32)
    } else {
        None
    }
}

/// Длительность обучения из последней строки `results.csv` (колонка `time`).
fn run_duration_s(directory: &Path) -> Option<f64> {
    let raw = fs::read_to_string(directory.join("results.csv")).ok()?;
    let mut lines = raw.lines().filter(|line| !line.trim().is_empty());
    let header = lines.next()?;
    let index = header
        .split(',')
        .map(str::trim)
        .position(|name| name.eq_ignore_ascii_case("time"))?;
    let last = lines.last()?;
    let seconds = last.split(',').nth(index)?.trim().parse::<f64>().ok()?;
    (seconds.is_finite() && seconds >= 0.0).then_some(seconds)
}

/// `yolov8n-20261205T141016Z-…` → `2026-12-05 14:10`.
fn run_timestamp(run: &str) -> Option<String> {
    let token = run.split('-').find(|part| {
        part.len() == 16
            && part.is_ascii()
            && part.as_bytes().get(8) == Some(&b'T')
            && part.ends_with('Z')
            && part[..8].bytes().all(|byte| byte.is_ascii_digit())
            && part[9..15].bytes().all(|byte| byte.is_ascii_digit())
    })?;
    Some(format!(
        "{}-{}-{} {}:{}",
        &token[..4],
        &token[4..6],
        &token[6..8],
        &token[9..11],
        &token[11..13],
    ))
}

/// Отображаемые метрики прогона: mAP с разбивкой на рамки и маски,
/// precision/recall, mIoU семантики.
fn display_metrics(metrics: Option<&Value>) -> Vec<(String, f64)> {
    let Some(metrics) = metrics.and_then(Value::as_object) else {
        return Vec::new();
    };
    // Для одной подписи провайдер может отдать обычную и EMA-метрику:
    // показываем обычную, а EMA оставляем запасным вариантом.
    let mut displayed: Vec<(String, f64, bool)> = Vec::new();
    for (key, value) in metrics {
        let Some(number) = value.as_f64().filter(|value| value.is_finite()) else {
            continue;
        };
        let low = key.to_ascii_lowercase();
        let label = if low.contains("miou") {
            "mIoU".to_string()
        } else if low.contains("map") {
            metric_label(key)
        } else if low.contains("pixel_acc") {
            "pixel acc".to_string()
        } else if low.contains("precision") {
            "precision".to_string()
        } else if low.contains("recall") {
            "recall".to_string()
        } else if low.contains("fitness") {
            "fitness".to_string()
        } else {
            continue;
        };
        let ema = low.contains("ema");
        match displayed
            .iter_mut()
            .find(|(existing, _, _)| existing == &label)
        {
            Some(existing) if existing.2 && !ema => *existing = (label, number, false),
            Some(_) => {}
            None => displayed.push((label, number, ema)),
        }
    }
    displayed
        .into_iter()
        .map(|(label, number, _)| (label, number))
        .collect()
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
            ..FpsRow::default()
        }
    }

    fn accuracy_row(model: &str, label: &str, value: f64) -> AccuracyRow {
        AccuracyRow {
            model: model.into(),
            label: label.into(),
            value,
            run: format!("{model}-20261205T000000Z-test"),
            ..AccuracyRow::default()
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
    fn accuracy_takes_latest_complete_run_and_keeps_each_choice() {
        let root = temp_root("accuracy");
        let write = |name: &str, status: &str, map50_95: &str, seconds: &str| {
            let directory = root.join(REPRODUCTIONS_DIR).join(name);
            fs::create_dir_all(&directory).unwrap();
            let model = name.split('-').next().unwrap();
            fs::write(
                directory.join("manifest.json"),
                format!(
                    r#"{{"status":"{status}",
                        "model":{{"id":"{model}","task":"detect"}},
                        "requested_config":{{"epochs":50,"imgsz":640,"batch":1,"device":"mps"}},
                        "metrics":{{"metrics/mAP50(B)":0.9,"metrics/mAP50-95(B)":{map50_95}}}}}"#
                ),
            )
            .unwrap();
            fs::write(
                directory.join("results.csv"),
                format!("epoch,time,metrics/mAP50-95(B)\n1,{seconds},0.5\n"),
            )
            .unwrap();
        };
        write("yolov8n-20260101T000000Z-aaaa", "complete", "0.5000", "64.2");
        write("yolov8n-20260202T000000Z-bbbb", "complete", "0.7000", "128.4");
        write("yolov8s-20260303T000000Z-cccc", "failed", "0.9000", "1.0");

        let rows = parse_accuracy(&root.join(REPRODUCTIONS_DIR));
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.model, "yolov8n");
        assert_eq!(row.label, "mAP50-95");
        assert!((row.value - 0.7).abs() < 1e-9);
        assert_eq!(row.run, "yolov8n-20260202T000000Z-bbbb");
        assert_eq!(row.runs.len(), 2, "оба завершённых прогона доступны для выбора");
        assert_eq!(row.runs[0].run, "yolov8n-20260202T000000Z-bbbb");
        assert_eq!(row.runs[1].run, "yolov8n-20260101T000000Z-aaaa");
        assert_eq!(row.runs[0].epochs, Some(50));
        assert_eq!(row.runs[0].image_size, Some(640));
        assert!((row.runs[0].duration_s.unwrap() - 128.4).abs() < 1e-9);
        assert_eq!(row.runs[0].modified, "2026-02-02 00:00");
        assert!(run_choice_title(&row.runs[0]).contains("mAP50-95 0.700"));
        assert!(run_choice_details(&row.runs[0]).contains("50 эпох"));
        assert!(run_choice_details(&row.runs[0]).contains("2:08"));
    }

    #[test]
    fn choosing_an_older_run_changes_the_accuracy_value() {
        let rows = vec![AccuracyRow {
            model: "yolov8n".into(),
            label: "mAP50-95".into(),
            value: 0.7,
            run: "run-new".into(),
            runs: vec![
                RunChoice {
                    run: "run-new".into(),
                    label: "mAP50-95".into(),
                    value: 0.7,
                    ..RunChoice::default()
                },
                RunChoice {
                    run: "run-old".into(),
                    label: "mAP50-95".into(),
                    value: 0.5,
                    ..RunChoice::default()
                },
            ],
            ..AccuracyRow::default()
        }];
        let mut selection = HashMap::new();
        selection.insert("yolov8n".to_string(), "run-old".to_string());
        let selected = selected_accuracy(&rows, &selection);
        assert_eq!(selected[0].run, "run-old");
        assert!((selected[0].value - 0.5).abs() < 1e-9);
        assert_eq!(selected[0].label, "mAP50-95");
    }

    #[test]
    fn fps_history_is_parsed_and_selection_changes_the_row() {
        let value: Value = serde_json::from_str(
            r#"{"yolov8n":{
                "fps":30.0,"median_ms":33.3,"measured_at":"2026-12-08T10:00:00+00:00",
                "elapsed_s":10.0,"frames":300,"history":[
                    {"fps":20.0,"median_ms":50.0,"measured_at":"2026-12-01T10:00:00+00:00",
                     "elapsed_s":5.0,"frames":100},
                    {"fps":25.0,"median_ms":40.0,"measured_at":"2026-12-05T10:00:00+00:00",
                     "elapsed_s":7.5,"frames":190}
                ]}}"#,
        )
        .unwrap();
        let rows = parse_fps(&value);
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.history.len(), 3);
        assert_eq!(row.history[0].measured_at, "2026-12-08T10:00:00+00:00");
        assert_eq!(row.history[2].fps, Some(20.0));
        assert_eq!(row.history[2].frames, Some(100));

        let mut selection = HashMap::new();
        selection.insert("yolov8n".to_string(), 2usize);
        let selected = selected_fps(&rows, &selection);
        assert_eq!(selected[0].fps, Some(20.0));
        assert_eq!(selected[0].frames, Some(100));
        assert!(fps_measurement_details(&selected[0]).contains("замер 5.0 с"));
        assert!(fps_measurement_details(&selected[0]).contains("100 кадров"));
        assert_eq!(selected[0].history.len(), 3);

        let used = HashMap::new();
        assert_eq!(selected_fps(&rows, &used)[0].fps, Some(30.0));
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
    fn pgf_export_has_plot_but_no_figure_environment() {
        let fps = vec![row("yolov8n", Some(29.231), Some(33.5))];
        let accuracy = vec![accuracy_row("yolov8n", "mAP50-95", 0.75)];
        let figure = fps_accuracy_figure(&fps, &accuracy);
        let pgf = figure.pgf();
        assert!(pgf.contains("\\begin{tikzpicture}"));
        assert!(pgf.contains("coordinates {(29.231,0.75) [yolov8n]}"));
        assert!(pgf.contains("% caption: Measured inference throughput against detection accuracy."));
        assert!(!pgf.contains("\\begin{figure}"));
        assert!(!pgf.contains("\\end{figure}"));
        assert_eq!(figure.pgf_file(), "fps_accuracy.pgf");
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
    fn readable_labels_use_russian_plural_forms() {
        let choice = RunChoice {
            label: "mAP50-95".into(),
            value: 0.5,
            epochs: Some(1),
            duration_s: Some(13.2),
            ..RunChoice::default()
        };
        let details = run_choice_details(&choice);
        assert!(details.contains("1 эпоха"), "{details}");
        assert!(details.contains("обучение 13.2 с"), "{details}");
        let measurement = FpsRow {
            fps: Some(30.0),
            elapsed_s: Some(10.0),
            frames: Some(21),
            image_count: Some(2),
            ..FpsRow::default()
        };
        let details = fps_measurement_details(&measurement);
        assert!(details.contains("замер 10.0 с"), "{details}");
        assert!(details.contains("21 кадр"), "{details}");
        assert!(details.contains("2 изображения"), "{details}");
    }

    #[test]
    fn stale_measurement_selection_falls_back_to_the_latest() {
        let mut row = row("yolov8n", Some(30.0), Some(33.0));
        row.history = vec![row.clone()];
        let mut selection = HashMap::new();
        selection.insert("yolov8n".to_string(), 99usize);
        assert_eq!(selected_fps(&[row], &selection)[0].fps, Some(30.0));
    }

    #[test]
    fn missing_metrics_become_dashes() {
        assert_eq!(metric_cell(None, 3), "---");
        assert_eq!(metric_cell(Some(0.5), 3), "0.500");
        assert_eq!(metric_cell(Some(f64::NAN), 3), "---");
    }
}
