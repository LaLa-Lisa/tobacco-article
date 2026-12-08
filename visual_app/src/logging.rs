//! Логи приложения: сессия интерфейса, журнал задачи и перехват паник.
//!
//! Приложение — GUI, а тяжёлая работа идёт в отдельном процессе моста,
//! поэтому диагностика разложена по трём файлам в `visual_app/logs`:
//!
//! * `app-<дата>-<pid>.log` — сессия интерфейса: запуск, обнаружение
//!   окружения, настройки, жизненный цикл задач, ошибки и паники;
//! * `jobs/<дата>-<действие>-<модель>.log` — события одной задачи: параметры
//!   запроса, стадии прогресса, stderr моста, трейсбек ошибки и код выхода;
//! * `jobs/<дата>-<действие>-<модель>.bridge.log` — то, что видел сам мост:
//!   весь захваченный вывод библиотек провайдера. Этот файл пишет отдельный
//!   процесс, поэтому он переживает падение интерпретатора.
//!
//! Правила, которые важнее формата:
//!
//! * логирование никогда не роняет приложение — ошибки ввода-вывода
//!   превращают лог в пустышку, а не в исключение;
//! * файлы ограничены по размеру (8 МиБ, ротация в `.1`), а старые сессии и
//!   задачи удаляются на старте: 20 сессионных файлов и 200 файлов задач;
//! * уровень задаётся переменной `VISUAL_APP_LOG` (`off`, `error`, `warn`,
//!   `info` по умолчанию, `debug`).
//!
//! Запись идёт синхронно под мьютексом и сразу сбрасывается на диск: при
//! падении процесса важнее последняя строка, чем пропускная способность.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Каталог логов внутри `visual_app`.
pub const DIR: &str = "logs";
const JOBS: &str = "jobs";
/// Сколько сессионных файлов и файлов задач хранить.
const SESSION_RETENTION: usize = 20;
const JOB_RETENTION: usize = 200;
/// Предел одного файла; при превышении текущий уезжает в `.1`.
const MAX_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// Переменная окружения с уровнем логирования.
pub const LEVEL_ENV: &str = "VISUAL_APP_LOG";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Error,
    Warn,
    Info,
    Debug,
}

impl Level {
    /// Сравнение по значимости: `Error` ниже `Info`, потому что фильтр
    /// пропускает уровни не выше выбранного.
    fn severity(self) -> u8 {
        match self {
            Level::Error => 0,
            Level::Warn => 1,
            Level::Info => 2,
            Level::Debug => 3,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Level::Error => "ERROR",
            Level::Warn => "WARN",
            Level::Info => "INFO",
            Level::Debug => "DEBUG",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "error" | "err" | "e" => Some(Level::Error),
            "warn" | "warning" | "w" => Some(Level::Warn),
            "info" | "i" => Some(Level::Info),
            "debug" | "trace" | "d" => Some(Level::Debug),
            _ => None,
        }
    }
}

/// Что писать в сессионный лог: выключено или всё не выше уровня.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Filter {
    Off,
    At(Level),
}

impl Filter {
    /// Разбирает значение переменной окружения; неизвестное значение — `info`,
    /// чтобы опечатка не отключала логирование молча.
    fn from_value(raw: Option<&str>) -> Self {
        let Some(raw) = raw else {
            return Filter::At(Level::Info);
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "" => Filter::At(Level::Info),
            "off" | "none" | "silent" | "0" => Filter::Off,
            other => Filter::At(Level::parse(other).unwrap_or(Level::Info)),
        }
    }

    fn allows(self, level: Level) -> bool {
        match self {
            Filter::Off => false,
            Filter::At(top) => level.severity() <= top.severity(),
        }
    }
}

/// Открытый файл с ограничением размера; при переполнении ротируется в `.1`.
struct Sink {
    path: PathBuf,
    file: BufWriter<File>,
    bytes: u64,
    limit: u64,
}

impl Sink {
    fn create(path: PathBuf, limit: u64) -> std::io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let bytes = file.metadata().map(|meta| meta.len()).unwrap_or(0);
        Ok(Self {
            path,
            file: BufWriter::new(file),
            bytes,
            limit,
        })
    }

    fn write_line(&mut self, line: &str) {
        if self.limit > 0 && self.bytes > 0 && self.bytes + line.len() as u64 > self.limit {
            self.rotate();
        }
        if self.file.write_all(line.as_bytes()).is_err() {
            return;
        }
        // Сброс на диск после каждой записи: при падении процесса хвост лога
        // важен больше, чем скорость записи.
        if self.file.flush().is_err() {
            return;
        }
        self.bytes += line.len() as u64;
    }

    fn rotate(&mut self) {
        let _ = self.file.flush();
        let backup = PathBuf::from(format!("{}.1", self.path.display()));
        let _ = fs::remove_file(&backup);
        if fs::rename(&self.path, &backup).is_err() {
            // Переименовать не удалось (например, файл занят другим
            // процессом): продолжаем писать в текущий, ничего не теряем.
            return;
        }
        match OpenOptions::new().create(true).append(true).open(&self.path) {
            Ok(file) => {
                self.file = BufWriter::new(file);
                self.bytes = 0;
            }
            Err(_) => {
                // Старый дескриптор указывает на переименованный файл —
                // записи продолжатся в `.1`, что лучше потери строк.
                self.bytes = 0;
            }
        }
    }
}

struct Session {
    filter: Filter,
    path: Option<PathBuf>,
    sink: Mutex<Option<Sink>>,
}

static SESSION: OnceLock<Session> = OnceLock::new();

/// Открывает сессионный лог. Повторный вызов ничего не делает; вызывается один
/// раз из `main` до создания окна.
pub fn init() {
    let dir = root();
    let filter = Filter::from_value(std::env::var(LEVEL_ENV).ok().as_deref());
    let mut sink = None;
    let mut path = None;
    if filter != Filter::Off {
        let jobs = dir.join(JOBS);
        if let Err(error) = fs::create_dir_all(&jobs) {
            eprintln!(
                "visual_app: не удалось создать каталог логов {}: {error}",
                dir.display()
            );
        }
        // Ретенция на старте: старые файлы удаляются до открытия нового,
        // чтобы каталог не рос от запуска к запуску.
        prune(&dir, SESSION_RETENTION, |name| name.starts_with("app-"));
        prune(&jobs, JOB_RETENTION, |name| name.ends_with(".log") || name.ends_with(".log.1"));
        let candidate = dir.join(format!("app-{}-{}.log", file_stamp(), std::process::id()));
        match Sink::create(candidate.clone(), MAX_FILE_BYTES) {
            Ok(created) => {
                sink = Some(created);
                path = Some(candidate);
            }
            Err(error) => {
                eprintln!(
                    "visual_app: не удалось открыть лог {}: {error}",
                    candidate.display()
                );
            }
        }
    }
    // `set` возвращает ошибку, если лог уже открыт: это не проблема.
    let _ = SESSION.set(Session {
        filter,
        path,
        sink: Mutex::new(sink),
    });
}

/// Каталог логов приложения.
pub fn root() -> PathBuf {
    crate::bridge::app_dir().join(DIR)
}

/// Каталог журналов задач.
pub fn jobs_dir() -> PathBuf {
    root().join(JOBS)
}

/// Путь к сессионному логу этой сессии, если он открыт.
pub fn session_path() -> Option<PathBuf> {
    SESSION.get().and_then(|session| session.path.clone())
}

/// Включён ли уровень: дешёвая проверка перед сборкой тяжёлого сообщения.
pub fn enabled(level: Level) -> bool {
    SESSION
        .get()
        .map(|session| session.filter.allows(level))
        .unwrap_or(false)
}

/// Пишет строку в сессионный лог; безопасен до `init` и после закрытия.
pub fn record(level: Level, target: &str, message: fmt::Arguments<'_>) {
    let Some(session) = SESSION.get() else {
        return;
    };
    if !session.filter.allows(level) {
        return;
    }
    let mut guard = lock(&session.sink);
    let Some(sink) = guard.as_mut() else {
        return;
    };
    sink.write_line(&format!(
        "{} {:<5} [{}] {}\n",
        now_iso(),
        level.label(),
        target,
        message
    ));
}

fn flush() {
    let Some(session) = SESSION.get() else {
        return;
    };
    let mut guard = lock(&session.sink);
    if let Some(sink) = guard.as_mut() {
        let _ = sink.file.flush();
    }
}

/// Перехватывает паники: строка с местом и сообщением попадает в лог, а
/// стандартный обработчик остаётся, чтобы панику было видно в терминале.
pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let payload = if let Some(text) = info.payload().downcast_ref::<&str>() {
            (*text).to_string()
        } else if let Some(text) = info.payload().downcast_ref::<String>() {
            text.clone()
        } else {
            "без сообщения".to_string()
        };
        let place = info
            .location()
            .map(|location| format!("{}:{}", location.file(), location.line()))
            .unwrap_or_else(|| "неизвестное место".to_string());
        record(
            Level::Error,
            "panic",
            format_args!("паника: {payload} ({place})"),
        );
        flush();
        previous(info);
    }));
}

/// Журнал одной задачи: путь для интерфейса и второй путь для «сырого» лога
/// моста. Обёрнут в `Arc`, потому что его читает и очередь, и обработчик
/// событий.
pub struct JobLog {
    path: PathBuf,
    bridge: PathBuf,
    /// Итог пишется один раз: результат, ошибка и код возврата приходят
    /// разными событиями, и последнее слово не должно переписывать первое.
    finished: AtomicBool,
    sink: Mutex<Option<Sink>>,
}

impl JobLog {
    /// Открывает журнал в каталоге по умолчанию.
    pub fn start(action: &str, model_id: &str) -> Arc<Self> {
        Self::start_in(&jobs_dir(), action, model_id)
    }

    /// Открывает журнал в заданном каталоге; отдельная функция нужна тестам,
    /// чтобы не писать в рабочий `logs`.
    pub fn start_in(dir: &Path, action: &str, model_id: &str) -> Arc<Self> {
        let stem = format!("{}-{}-{}", file_stamp(), slug(action), slug(model_id));
        let path = dir.join(format!("{stem}.log"));
        let bridge = dir.join(format!("{stem}.bridge.log"));
        let mut sink = None;
        match Sink::create(path.clone(), MAX_FILE_BYTES) {
            Ok(created) => sink = Some(created),
            Err(error) => eprintln!(
                "visual_app: не удалось открыть журнал задачи {}: {error}",
                path.display()
            ),
        }
        let log = Self {
            path,
            bridge,
            finished: AtomicBool::new(false),
            sink: Mutex::new(sink),
        };
        log.line(
            Level::Info,
            &format!("задача {action}:{model_id}, процесс {}", std::process::id()),
        );
        Arc::new(log)
    }

    /// Файл событий задачи для показа в интерфейсе.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Файл, в который мост пишет захваченный вывод библиотек.
    pub fn bridge_path(&self) -> &Path {
        &self.bridge
    }

    pub fn line(&self, level: Level, message: &str) {
        let mut guard = lock(&self.sink);
        let Some(sink) = guard.as_mut() else {
            return;
        };
        sink.write_line(&format!("{} {:<5} {}\n", now_iso(), level.label(), message));
    }

    /// Многострочный блок (трейсбек): текст пишется как есть, но с отступом,
    /// чтобы строки не путались с записями журнала.
    pub fn block(&self, header: &str, body: &str) {
        let mut guard = lock(&self.sink);
        let Some(sink) = guard.as_mut() else {
            return;
        };
        sink.write_line(&format!("{} {}:\n", now_iso(), header));
        for line in body.lines() {
            sink.write_line(&format!("    | {line}\n"));
        }
    }

    /// Итог задачи: закрывается строкой, по которой файл понятно искать.
    /// Повторный вызов ничего не делает — первый итог и есть настоящий.
    pub fn finish(&self, outcome: &str) {
        if self.finished.swap(true, Ordering::SeqCst) {
            return;
        }
        self.line(Level::Info, &format!("итог: {outcome}"));
    }
}

/// Открывает путь системным обработчиком: файл лога или каталог логов.
pub fn reveal(path: &Path) {
    #[cfg(target_os = "macos")]
    let spawned = Command::new("open").arg(path).spawn();
    #[cfg(target_os = "windows")]
    let spawned = Command::new("cmd")
        .args(["/C", "start", ""])
        .arg(path)
        .spawn();
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let spawned = Command::new("xdg-open").arg(path).spawn();

    match spawned {
        Ok(mut child) => {
            // Открытие не должно блокировать интерфейс; ожидание в отдельном
            // потоке заодно забирает код возврата, чтобы не копить зомби.
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        }
        Err(error) => record(
            Level::Warn,
            "ui",
            format_args!("не удалось открыть {}: {error}", path.display()),
        ),
    }
}

fn lock(sink: &Mutex<Option<Sink>>) -> MutexGuard<'_, Option<Sink>> {
    // Отравленный мьютекс означает, что паника случилась при записи; терять
    // из-за этого остаток лога не нужно.
    sink.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Оставляет `keep` самых новых файлов каталога; остальные удаляет.
fn prune(dir: &Path, keep: usize, matches: impl Fn(&str) -> bool) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|entry| entry.path().is_file())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| matches(name))
        .collect();
    // Имена начинаются с даты, поэтому лексикографический порядок совпадает
    // с хронологическим — отдельный вызов `modified()` не нужен.
    names.sort_by(|left, right| right.cmp(left));
    for name in names.into_iter().skip(keep) {
        let _ = fs::remove_file(dir.join(name));
    }
}

/// Имя файла задачи: идентификатор модели может содержать что угодно.
fn slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for character in raw.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
            out.push(character);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "model".to_string()
    } else {
        out
    }
}

fn unix_millis(at: SystemTime) -> u64 {
    at.duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0)
}

fn now_iso() -> String {
    iso(now_millis())
}

fn now_millis() -> u64 {
    unix_millis(SystemTime::now())
}

/// `20261208-123541` для имён файлов (UTC, как и строки журнала).
fn file_stamp() -> String {
    iso(now_millis())
        .replace(['-', ':'], "")
        .replace('T', "-")
        .chars()
        .take(15)
        .collect()
}

/// ISO-8601 в UTC с миллисекундами: `2026-12-08T12:35:41.123Z`.
fn iso(millis: u64) -> String {
    let days = (millis / 86_400_000) as i64;
    let rest = millis % 86_400_000;
    let (year, month, day) = civil_from_days(days);
    let hour = rest / 3_600_000;
    let minute = rest % 3_600_000 / 60_000;
    let second = rest % 60_000 / 1000;
    let milli = rest % 1000;
    format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{milli:03}Z"
    )
}

/// Дата по числу дней от 1970-01-01 (алгоритм Говарда Хиннанта).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719_468;
    let era = if shifted >= 0 { shifted } else { shifted - 146_096 } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_position = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_position + 2) / 5 + 1;
    let month = if month_position < 10 {
        month_position + 3
    } else {
        month_position - 9
    };
    let year = if month <= 2 { year + 1 } else { year };
    (year, month as u32, day as u32)
}

macro_rules! log_error {
    ($target:expr, $($arg:tt)*) => {
        $crate::logging::record($crate::logging::Level::Error, $target, format_args!($($arg)*))
    };
}

macro_rules! log_warn {
    ($target:expr, $($arg:tt)*) => {
        $crate::logging::record($crate::logging::Level::Warn, $target, format_args!($($arg)*))
    };
}

macro_rules! log_info {
    ($target:expr, $($arg:tt)*) => {
        $crate::logging::record($crate::logging::Level::Info, $target, format_args!($($arg)*))
    };
}

macro_rules! log_debug {
    ($target:expr, $($arg:tt)*) => {
        $crate::logging::record($crate::logging::Level::Debug, $target, format_args!($($arg)*))
    };
}

pub(crate) use {log_debug, log_error, log_info, log_warn};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "visual-app-logs-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::SeqCst)
            ));
            fs::create_dir_all(&path).expect("временный каталог");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn timestamps_are_utc_with_milliseconds() {
        assert_eq!(iso(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(iso(86_400_000), "1970-01-02T00:00:00.000Z");
        // Полдень с миллисекундами: время суток не должно терять разряды.
        assert_eq!(iso(1_700_000_000_123), "2023-11-14T22:13:20.123Z");
        // Високосный день проверяет арифметику месяцев, а не только год.
        assert_eq!(iso(1_709_164_800_000), "2024-02-29T00:00:00.000Z");
    }

    #[test]
    fn file_stamps_are_sortable_and_compact() {
        let stamp = file_stamp();
        assert_eq!(stamp.len(), 15, "{stamp}");
        assert!(stamp.chars().all(|ch| ch.is_ascii_digit() || ch == '-'), "{stamp}");
        assert!(stamp[8..].starts_with('-'), "{stamp}");
    }

    #[test]
    fn level_filter_accepts_known_values_only() {
        assert!(Filter::from_value(None).allows(Level::Info));
        assert!(!Filter::from_value(None).allows(Level::Debug));
        assert!(!Filter::from_value(Some("off")).allows(Level::Error));
        assert!(Filter::from_value(Some("error")).allows(Level::Error));
        assert!(!Filter::from_value(Some("error")).allows(Level::Warn));
        assert!(Filter::from_value(Some("DEBUG")).allows(Level::Debug));
        // Опечатка не должна отключать лог: неизвестное значение — это info.
        assert!(Filter::from_value(Some("verbose")).allows(Level::Info));
        assert!(!Filter::from_value(Some("verbose")).allows(Level::Debug));
    }

    #[test]
    fn slug_keeps_readable_model_ids() {
        assert_eq!(slug("yolov8n"), "yolov8n");
        assert_eq!(slug("rf-detr-seg-n"), "rf-detr-seg-n");
        assert_eq!(slug("a/b c"), "a_b_c");
        assert_eq!(slug(""), "model");
    }

    #[test]
    fn sink_rotates_when_the_limit_is_reached() {
        let dir = TempDir::new();
        let path = dir.path().join("app-test.log");
        let mut sink = Sink::create(path.clone(), 64).expect("лог");
        sink.write_line("первая строка\n");
        sink.write_line("вторая строка, которая переполнит предел файла\n");
        sink.write_line("третья\n");
        let backup = PathBuf::from(format!("{}.1", path.display()));
        assert!(backup.is_file(), "старый файл должен уехать в .1");
        let current = fs::read_to_string(&path).expect("текущий файл");
        assert!(current.contains("третья"), "{current}");
    }

    #[test]
    fn prune_keeps_the_newest_files_by_name() {
        let dir = TempDir::new();
        for stamp in ["20260101-000000-1", "20260102-000000-1", "20260103-000000-1"] {
            fs::write(dir.path().join(format!("app-{stamp}.log")), "x").expect("файл");
        }
        fs::write(dir.path().join("settings.json"), "{}").expect("чужой файл");
        prune(dir.path(), 2, |name| name.starts_with("app-"));
        assert!(!dir.path().join("app-20260101-000000-1.log").exists());
        assert!(dir.path().join("app-20260102-000000-1.log").exists());
        assert!(dir.path().join("app-20260103-000000-1.log").exists());
        // Файлы другого назначения не трогаются.
        assert!(dir.path().join("settings.json").exists());
    }

    #[test]
    fn job_log_names_both_files_and_writes_the_outcome() {
        let dir = TempDir::new();
        let log = JobLog::start_in(dir.path(), "fps", "yolov8n");
        log.line(Level::Error, "RuntimeError: нет памяти");
        log.block("трейсбек", "Traceback (most recent call last):\n  File \"x.py\", line 1");
        log.finish("ошибка");

        let name = log.path().file_name().unwrap().to_string_lossy();
        assert!(name.ends_with("-fps-yolov8n.log"), "{name}");
        let bridge = log.bridge_path().file_name().unwrap().to_string_lossy();
        assert!(bridge.ends_with("-fps-yolov8n.bridge.log"), "{bridge}");
        assert_eq!(log.path().parent(), Some(dir.path()));

        let written = fs::read_to_string(log.path()).expect("журнал задачи");
        assert!(written.contains("fps:yolov8n"), "{written}");
        assert!(written.contains("ERROR RuntimeError: нет памяти"), "{written}");
        // Трейсбек сохраняется построчно, чтобы читался как в консоли.
        assert!(written.contains("| Traceback (most recent call last):"), "{written}");
        assert!(written.contains("итог: ошибка"), "{written}");
    }

    #[test]
    fn job_outcome_is_written_once() {
        let dir = TempDir::new();
        let log = JobLog::start_in(dir.path(), "fps", "yolov8n");
        log.finish("успех");
        log.finish("ошибка");
        let written = fs::read_to_string(log.path()).expect("журнал задачи");
        assert_eq!(written.matches("итог:").count(), 1, "{written}");
        assert!(written.contains("итог: успех"), "{written}");
    }

    #[test]
    fn job_log_survives_an_unwritable_directory() {
        // Каталог внутри файла создать нельзя: журнал становится пустышкой,
        // но не мешает задаче выполняться.
        let dir = TempDir::new();
        let blocker = dir.path().join("file");
        fs::write(&blocker, "x").expect("файл");
        let log = JobLog::start_in(&blocker, "fps", "yolov8n");
        log.line(Level::Info, "строка");
        log.finish("успех");
        assert!(log.path().starts_with(&blocker));
    }
}
