//! Палитра приложения: тёмная тема, близкая к исходному фону окна.

use gpui::{Rgba, rgb};

pub const BG: u32 = 0x0f0f13;
pub const PANEL: u32 = 0x16161d;
pub const PANEL_HI: u32 = 0x1c1c25;
pub const PANEL_SOFT: u32 = 0x131319;
pub const BORDER: u32 = 0x292935;
pub const TRACK: u32 = 0x22222c;
pub const TEXT: u32 = 0xe9e9f2;
pub const MUTED: u32 = 0x9a9aae;
pub const FAINT: u32 = 0x62627a;
pub const ACCENT: u32 = 0x8b7cf5;
pub const ACCENT_SOFT: u32 = 0x241f3d;
pub const SELECTED: u32 = 0x1b1a2b;
pub const OK: u32 = 0x4ade80;
pub const WARN: u32 = 0xfbbf24;
pub const WARN_SOFT: u32 = 0x2b2312;
pub const BAD: u32 = 0xf87171;
pub const BAD_SOFT: u32 = 0x2c1618;
pub const BLUE: u32 = 0x60a5fa;
pub const BLUE_SOFT: u32 = 0x152436;
pub const VIOLET: u32 = 0xc084fc;

pub fn bg() -> Rgba {
    rgb(BG)
}

pub fn panel() -> Rgba {
    rgb(PANEL)
}

pub fn panel_hi() -> Rgba {
    rgb(PANEL_HI)
}

pub fn panel_soft() -> Rgba {
    rgb(PANEL_SOFT)
}

pub fn border() -> Rgba {
    rgb(BORDER)
}

pub fn track() -> Rgba {
    rgb(TRACK)
}

pub fn text() -> Rgba {
    rgb(TEXT)
}

pub fn muted() -> Rgba {
    rgb(MUTED)
}

pub fn faint() -> Rgba {
    rgb(FAINT)
}

pub fn accent() -> Rgba {
    rgb(ACCENT)
}

pub fn accent_soft() -> Rgba {
    rgb(ACCENT_SOFT)
}

pub fn selected() -> Rgba {
    rgb(SELECTED)
}

pub fn ok() -> Rgba {
    rgb(OK)
}

pub fn warn() -> Rgba {
    rgb(WARN)
}

pub fn warn_soft() -> Rgba {
    rgb(WARN_SOFT)
}

pub fn bad() -> Rgba {
    rgb(BAD)
}

pub fn bad_soft() -> Rgba {
    rgb(BAD_SOFT)
}

pub fn blue() -> Rgba {
    rgb(BLUE)
}

pub fn blue_soft() -> Rgba {
    rgb(BLUE_SOFT)
}

pub fn violet() -> Rgba {
    rgb(VIOLET)
}
