//! The D3D12 Agility SDK exports: Windows 10 support that leaves Windows 11 alone.
//!
//! Windows 10's built-in Direct3D 12 stops at Shader Model 6.5 and refuses
//! the root signatures with directly indexed descriptor heaps that every
//! translated shader uses. With `D3D12SDKVersion` and `D3D12SDKPath` exported,
//! Direct3D 12 loads Microsoft's newer runtime (`D3D12Core.dll`) from a
//! `D3D12` folder beside victory.exe (`victory get-d3d12` fetches it).
//!
//! The version is not a constant: a version above Windows' own runtime makes
//! Direct3D 12 insist on the redistributable, and without the folder the start
//! fails with `D3D12_ERROR_INVALID_REDIST` (Windows 11, readmet3xt-lab/foxhound#26).
//! So [`match_d3d12_core`] sets it before Direct3D 12 is first used: the
//! version of the `D3D12Core.dll` in the folder when there is one, else
//! Windows' own (System32's `D3D12Core.dll`, at most 614), so Windows 11
//! keeps its own runtime. `d3d12.dll` is delay-loaded (`build.rs`) so that it
//! reads the version set here and not the static's first value.
//!
//! The version matching follows trustno1-coder/VIctory-NVIDIA (apps/victory/src/main.rs,
//! GPL-3.0-or-later), where the same Windows 11 case was solved.

#![allow(non_upper_case_globals)]

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Read by Direct3D 12 when `d3d12.dll` loads; set by [`match_d3d12_core`] first.
#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKVersion: AtomicU32 = AtomicU32::new(614);

/// `D3D12SDKPath`'s value: a pointer to a C string.
#[repr(transparent)]
pub struct SdkPath(*const std::ffi::c_char);
// SAFETY: it points at a string literal, never written.
unsafe impl Sync for SdkPath {}

/// Where `D3D12Core.dll` is, from victory.exe's folder.
#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKPath: SdkPath = SdkPath(c".\\D3D12\\".as_ptr());

/// The highest version asked for Windows' own runtime: the one this is tested with.
const TESTED: u32 = 614;

/// The Agility SDK version of a `D3D12Core.dll` (file version `1.<sdk>.<patch>.0`,
/// e.g. 1.620.2.0), from its VS_FIXEDFILEINFO.
fn agility_version(dll: &[u8]) -> Option<u32> {
    let signature = 0xFEEF_04BD_u32.to_le_bytes();
    let at = dll.windows(4).position(|w| w == signature)?;
    let most = u32::from_le_bytes(dll.get(at + 8..at + 12)?.try_into().ok()?);
    let (major, minor) = (most >> 16, most & 0xffff);
    (major == 1 && minor >= 600).then_some(minor)
}

/// The `D3D12SDKVersion` a `D3D12Core.dll` exports (Windows' own in System32
/// says which version it is).
fn exported_sdk_version(dll: &[u8]) -> Option<u32> {
    let u16_at = |at: usize| Some(u16::from_le_bytes(dll.get(at..at + 2)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(dll.get(at..at + 4)?.try_into().ok()?));
    let pe = u32_at(0x3c)? as usize;
    (dll.get(pe..pe + 4)? == b"PE\0\0").then_some(())?;
    let sections = usize::from(u16_at(pe + 6)?);
    let optional = pe + 24;
    let table = optional + usize::from(u16_at(pe + 20)?);
    // PE32+ only: the export directory is the first data directory, at 112.
    (u16_at(optional)? == 0x20b).then_some(())?;
    let offset = |rva: u32| -> Option<usize> {
        (0..sections).find_map(|i| {
            let s = table + i * 40;
            let (size, va, raw_size, raw) = (u32_at(s + 8)?, u32_at(s + 12)?, u32_at(s + 16)?, u32_at(s + 20)?);
            (va <= rva && rva < va + size.max(raw_size)).then(|| (rva - va + raw) as usize)
        })
    };
    let exports = offset(u32_at(optional + 112)?)?;
    let count = u32_at(exports + 24)? as usize;
    let functions_at = offset(u32_at(exports + 28)?)?;
    let names_at = offset(u32_at(exports + 32)?)?;
    let ordinals_at = offset(u32_at(exports + 36)?)?;
    (0..count).find_map(|i| {
        let name = offset(u32_at(names_at + 4 * i)?)?;
        if dll.get(name..name + 16)? != b"D3D12SDKVersion\0" {
            return None;
        }
        let ordinal = usize::from(u16_at(ordinals_at + 2 * i)?);
        u32_at(offset(u32_at(functions_at + 4 * ordinal)?)?)
    })
}

/// Windows' own runtime's version (System32's `D3D12Core.dll`), at most
/// [`TESTED`]; 4 (the first Agility SDK's) where there is none to read
/// (Windows 10 before 2004 reads no `D3D12SDKVersion` at all).
fn os_runtime() -> u32 {
    let system = std::env::var_os("SystemRoot").map(std::path::PathBuf::from).unwrap_or_else(|| r"C:\Windows".into());
    std::fs::read(system.join("System32").join("D3D12Core.dll"))
        .ok()
        .and_then(|dll| exported_sdk_version(&dll))
        .map_or(4, |v| v.min(TESTED))
}

/// Asks Direct3D 12 for the version of the `D3D12\D3D12Core.dll` beside this
/// program, or for Windows' own where there is none. First thing in `main`,
/// and again after `victory get-d3d12` fetched the file.
pub fn match_d3d12_core() {
    let core = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("D3D12").join("D3D12Core.dll")));
    let version = match core.as_deref().map(std::fs::read) {
        Some(Ok(bytes)) => agility_version(&bytes).unwrap_or_else(|| {
            println!("D3D12\\D3D12Core.dll is not a D3D12 Agility SDK runtime: Windows' own is used.");
            os_runtime()
        }),
        _ => os_runtime(),
    };
    D3D12SDKVersion.store(version, Relaxed);
}

/// `scripts\get-d3d12.ps1`, carried in the program: the release has no scripts.
const FETCH: &str = include_str!("../../../scripts/get-d3d12.ps1");

/// `victory get-d3d12`: runs the fetcher into `D3D12` beside this program
/// (the launcher asks first, on Windows 10 without it).
pub fn get_d3d12() -> anyhow::Result<()> {
    use anyhow::Context;
    let program = std::env::current_exe().context("this program's own path")?;
    let dir = program.parent().context("this program's folder")?.to_path_buf();
    let script = std::env::temp_dir().join(format!("victory-get-d3d12-{}.ps1", std::process::id()));
    std::fs::write(&script, FETCH).with_context(|| format!("writing {}", script.display()))?;
    let status = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .arg("-Dir")
        .arg(&dir)
        .status()
        .context("starting Windows PowerShell");
    let _ = std::fs::remove_file(&script);
    anyhow::ensure!(
        status?.success() && dir.join("D3D12").join("D3D12Core.dll").is_file(),
        "Microsoft's Direct3D 12 runtime did not arrive (see above)"
    );
    match_d3d12_core();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn os_runtime_never_asks_above_the_tested_version() {
        assert!(os_runtime() <= TESTED);
    }

    #[test]
    fn a_file_without_version_info_is_not_an_agility_runtime() {
        assert_eq!(agility_version(b"not a dll"), None);
        assert_eq!(exported_sdk_version(b"not a dll"), None);
    }
}
