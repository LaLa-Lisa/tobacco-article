//! Interface localization (Russian and English).
//!
//! The application has one active interface language. It comes from
//! `--lang` / `DATASET_REVIEW_LANG`, then from `state/language.txt` written by
//! the in-app switch, and finally falls back to Russian. User data (method
//! names, prompts, file names and paths) is never translated; only interface
//! text and error messages are.
//!
//! `t` selects a literal pair at the call site. `tr!` does the same for a
//! formatted message, so both language variants keep their own formatting
//! placeholders and grammar.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Lang {
    Ru = 0,
    En = 1,
}

impl Lang {
    pub const ALL: [Lang; 2] = [Lang::Ru, Lang::En];

    pub fn id(self) -> &'static str {
        match self {
            Lang::Ru => "ru",
            Lang::En => "en",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Lang::Ru => "RU",
            Lang::En => "EN",
        }
    }

    /// Pick the variant matching this language.
    pub fn pick(self, ru: &'static str, en: &'static str) -> &'static str {
        match self {
            Lang::Ru => ru,
            Lang::En => en,
        }
    }

    pub fn plural(
        self,
        count: usize,
        ru_one: &'static str,
        ru_few: &'static str,
        ru_many: &'static str,
        en_one: &'static str,
        en_many: &'static str,
    ) -> &'static str {
        if self == Lang::En {
            return if count == 1 { en_one } else { en_many };
        }
        let last_two = count % 100;
        let last = count % 10;
        if (11..=14).contains(&last_two) {
            ru_many
        } else if last == 1 {
            ru_one
        } else if (2..=4).contains(&last) {
            ru_few
        } else {
            ru_many
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        let value = value.trim().to_lowercase();
        if value.is_empty() {
            return None;
        }
        if value == "ru" || value.starts_with("ru-") || value.starts_with("ru_") {
            return Some(Lang::Ru);
        }
        if value == "en" || value.starts_with("en-") || value.starts_with("en_") {
            return Some(Lang::En);
        }
        match value.as_str() {
            "russian" | "русский" => Some(Lang::Ru),
            "english" | "английский" => Some(Lang::En),
            _ => None,
        }
    }
}

static CURRENT: AtomicU8 = AtomicU8::new(Lang::Ru as u8);

pub fn lang() -> Lang {
    match CURRENT.load(Ordering::Relaxed) {
        1 => Lang::En,
        _ => Lang::Ru,
    }
}

pub fn set_lang(lang: Lang) {
    CURRENT.store(lang as u8, Ordering::Relaxed);
}

/// Current-language selection of two literal variants.
pub fn t(ru: &'static str, en: &'static str) -> &'static str {
    lang().pick(ru, en)
}

/// Current-language plural of a counted noun. English needs one/many, Russian
/// needs one/few/many; callers pass all five literal forms.
pub fn plural(
    count: usize,
    ru_one: &'static str,
    ru_few: &'static str,
    ru_many: &'static str,
    en_one: &'static str,
    en_many: &'static str,
) -> &'static str {
    lang().plural(count, ru_one, ru_few, ru_many, en_one, en_many)
}

/// Format a message with the current language. Both variants must contain the
/// same placeholders; named captures from the surrounding scope work normally.
macro_rules! tr {
    ($ru:literal, $en:literal $(, $arg:expr)* $(,)?) => {{
        if $crate::i18n::lang() == $crate::i18n::Lang::Ru {
            format!($ru $(, $arg)*)
        } else {
            format!($en $(, $arg)*)
        }
    }};
}
pub(crate) use tr;

pub fn window_title() -> &'static str {
    t("Разметка табака — просмотр", "Tobacco annotation — review")
}

/// Remembered language choice, inside the ignored `state` directory.
pub fn saved_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("state")
        .join("language.txt")
}

/// Resolve the startup language: command line, environment, saved file, then
/// Russian. The explicit overrides take priority over the in-app switch.
pub fn resolve() -> Lang {
    if let Some(value) = setting("--lang", "DATASET_REVIEW_LANG")
        && let Some(lang) = Lang::parse(&value)
    {
        return lang;
    }
    if let Ok(saved) = fs::read_to_string(saved_path())
        && let Some(lang) = Lang::parse(&saved)
    {
        return lang;
    }
    Lang::Ru
}

/// Resolve and install the startup language.
pub fn initialize() -> Lang {
    let lang = resolve();
    set_lang(lang);
    lang
}

/// Persist the language picked in the interface.
pub fn remember(lang: Lang) -> Result<(), String> {
    let path = saved_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            tr!(
                "Не удалось создать {}: {error}",
                "Could not create {}: {error}",
                parent.display()
            )
        })?;
    }
    fs::write(&path, lang.id()).map_err(|error| {
        tr!(
            "Не удалось сохранить {}: {error}",
            "Could not save {}: {error}",
            path.display()
        )
    })
}

fn setting(flag: &str, environment: &str) -> Option<String> {
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        if argument == flag {
            return arguments.next();
        }
        if let Some(value) = argument.strip_prefix(&format!("{flag}=")) {
            return Some(value.to_string());
        }
    }
    std::env::var(environment)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_aliases_are_recognized() {
        assert_eq!(Lang::parse("en"), Some(Lang::En));
        assert_eq!(Lang::parse("EN-us"), Some(Lang::En));
        assert_eq!(Lang::parse("english"), Some(Lang::En));
        assert_eq!(Lang::parse("ru-RU"), Some(Lang::Ru));
        assert_eq!(Lang::parse("русский"), Some(Lang::Ru));
        assert_eq!(Lang::parse("de"), None);
        assert_eq!(Lang::parse(""), None);
    }

    #[test]
    fn english_selection_changes_literals_and_messages() {
        let previous = lang();
        set_lang(Lang::En);
        assert_eq!(t("Применить", "Apply"), "Apply");
        assert_eq!(tr!("Ошибок: {}", "Errors: {}", 2), "Errors: 2");
        set_lang(previous);
    }

    #[test]
    fn variants_and_plural_forms_follow_the_language() {
        assert_eq!(Lang::Ru.pick("Применить", "Apply"), "Применить");
        assert_eq!(Lang::En.pick("Применить", "Apply"), "Apply");

        // Russian plural rules: 1, 2..4, 5..20 and 11..14.
        let ru = |count| Lang::Ru.plural(count, "бокс", "бокса", "боксов", "box", "boxes");
        assert_eq!(ru(0), "боксов");
        assert_eq!(ru(1), "бокс");
        assert_eq!(ru(3), "бокса");
        assert_eq!(ru(11), "боксов");
        assert_eq!(ru(21), "бокс");
        assert_eq!(ru(22), "бокса");

        let en = |count| Lang::En.plural(count, "бокс", "бокса", "боксов", "box", "boxes");
        assert_eq!(en(0), "boxes");
        assert_eq!(en(1), "box");
        assert_eq!(en(2), "boxes");
    }
}
