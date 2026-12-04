//! Native folder chooser for the export destination.
//!
//! `SHBrowseForFolderW` keeps this dependency-free on the Rust side and opens
//! the Windows folder dialog on the UI thread. The dialog is modal, exactly like
//! a normal desktop "choose folder" command.

use std::path::PathBuf;

use crate::i18n;

#[cfg(target_os = "windows")]
pub fn pick_folder() -> Option<PathBuf> {
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::System::Com::{
        CoInitializeEx, CoTaskMemFree, CoUninitialize, COINIT_APARTMENTTHREADED,
    };
    use windows_sys::Win32::UI::Shell::{
        BIF_EDITBOX, BIF_NEWDIALOGSTYLE, BIF_RETURNONLYFSDIRS, BROWSEINFOW, SHBrowseForFolderW,
        SHGetPathFromIDListW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

    let title: Vec<u16> = format!(
        "{}\0",
        i18n::t(
            "Выберите папку для выгрузки датасета",
            "Choose a folder for the dataset export"
        )
    )
    .encode_utf16()
    .collect();
    let mut display_name = [0u16; 260];
    let mut path_buffer = [0u16; 1024];

    // The modern dialog style needs COM on the calling thread. GPUI normally
    // leaves the UI thread uninitialised, but tolerate an existing apartment.
    let initialized = unsafe { CoInitializeEx(null(), COINIT_APARTMENTTHREADED as u32) } >= 0;
    let mut flags = BIF_RETURNONLYFSDIRS | BIF_EDITBOX;
    if initialized {
        flags |= BIF_NEWDIALOGSTYLE;
    }

    let browse = BROWSEINFOW {
        hwndOwner: unsafe { GetForegroundWindow() },
        pidlRoot: null_mut(),
        pszDisplayName: display_name.as_mut_ptr(),
        lpszTitle: title.as_ptr(),
        ulFlags: flags,
        lpfn: None,
        lParam: 0,
        iImage: 0,
    };

    let pidl = unsafe { SHBrowseForFolderW(&browse) };
    let mut result = None;
    if !pidl.is_null() {
        let ok = unsafe { SHGetPathFromIDListW(pidl, path_buffer.as_mut_ptr()) };
        unsafe { CoTaskMemFree(pidl as *const core::ffi::c_void) };
        if ok != 0 {
            let length = path_buffer
                .iter()
                .position(|value| *value == 0)
                .unwrap_or(path_buffer.len());
            if length > 0 {
                result = Some(PathBuf::from(String::from_utf16_lossy(
                    &path_buffer[..length],
                )));
            }
        }
    }
    if initialized {
        unsafe { CoUninitialize() };
    }
    result
}

#[cfg(not(target_os = "windows"))]
pub fn pick_folder() -> Option<PathBuf> {
    None
}
