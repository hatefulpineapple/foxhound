//! Sony pads (DualShock 4, DualSense, DualSense Edge) over raw HID, for
//! titles whose gamepads come from XInput only. The report layouts, button
//! bits, hat values and the Bluetooth CRC follow the Linux kernel's
//! `hid-playstation` driver (GPL-2.0, as this repository's licence allows
//! porting facts from): input reports 0x01 (USB) and 0x11/0x31 (Bluetooth),
//! output reports 0x05/0x02 (USB) and 0x11/0x31 (Bluetooth).
//!
//! The parsing and the report building are plain functions over bytes, so
//! they are tested with synthetic reports. The device side (enumeration,
//! a reader thread per pad, rumble) is Windows-only and lives in
//! [`devices`].

use super::{
    PadState, A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP, VIEW, X, Y,
};

/// Which Sony pad a report belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kind {
    Ds4,
    DualSense,
}

/// The pads we know, by their USB ids (Sony `0x054c`): DualShock 4 v1
/// (`0x05c4`) and v2 (`0x09cc`), DualSense (`0x0ce6`) and Edge (`0x0df2`).
pub(super) fn kind(vid: u16, pid: u16) -> Option<Kind> {
    if vid != 0x054c {
        return None;
    }
    match pid {
        0x05c4 | 0x09cc => Some(Kind::Ds4),
        0x0ce6 | 0x0df2 => Some(Kind::DualSense),
        _ => None,
    }
}

/// The CRC-32 of the bytes (IEEE, reflected, init `0xFFFFFFFF`, final xor).
fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    crc
}

/// The plain CRC-32 of `data` (only the tests use it, against the standard check value).
#[cfg(test)]
fn crc32(data: &[u8]) -> u32 {
    !crc32_update(0xFFFF_FFFF, data)
}

/// The signed CRC of a Bluetooth report: the kernel seeds the CRC with one
/// byte (`0xA1` input, `0xA2` output) before the report's own bytes, and
/// stores the result little-endian in the report's last four bytes.
fn signed_crc(seed: u8, data: &[u8]) -> u32 {
    let crc = crc32_update(0xFFFF_FFFF, &[seed]);
    !crc32_update(crc, data)
}

/// The hat switch's value as the console's d-pad bits: 0 is up, then
/// clockwise to 7 (up-left); 8 and above is neutral.
fn hat(value: u8) -> u32 {
    match value {
        0 => UP,
        1 => UP | RIGHT,
        2 => RIGHT,
        3 => DOWN | RIGHT,
        4 => DOWN,
        5 => DOWN | LEFT,
        6 => LEFT,
        7 => UP | LEFT,
        _ => 0,
    }
}

/// A stick's byte (0 to 255, 128 centred) as -1 to 1; `up` flips the axis,
/// whose report value grows downwards.
fn stick(value: u8, up: bool) -> f32 {
    let v = (f32::from(value) - 128.0) / 127.0;
    if up { -v } else { v }.clamp(-1.0, 1.0)
}

/// The buttons common to both pads: `b0`'s high nibble (square, cross,
/// circle, triangle), `b1` (shoulders, trigger buttons, share/create,
/// options, stick clicks), the hat in `b0`'s low nibble, and the touchpad
/// click in `b2`, which reads as View: titles bind their map to it, as the
/// PlayStation layout does. The PS home button has no console bit and is
/// dropped.
fn buttons(b0: u8, b1: u8, b2: u8) -> u32 {
    let mut all = hat(b0 & 0xF);
    for (bit, button) in [
        (0x10, X),     // square
        (0x20, A),     // cross
        (0x40, B),     // circle
        (0x80, Y),     // triangle
    ] {
        if b0 & bit != 0 {
            all |= button;
        }
    }
    for (bit, button) in [
        (0x01, LEFT_SHOULDER),
        (0x02, RIGHT_SHOULDER),
        (0x10, VIEW), // share / create
        (0x20, MENU), // options
        (0x40, LEFT_STICK),
        (0x80, RIGHT_STICK),
    ] {
        if b1 & bit != 0 {
            all |= button;
        }
    }
    if b2 & 0x02 != 0 {
        all |= VIEW; // the touchpad click
    }
    all
}

/// One input report as a pad reading, `None` when the report is not one of
/// ours (another report id, too short, or a Bluetooth CRC that does not
/// match). The DualShock's minimal Bluetooth report (0x01, 10 bytes, sent
/// before the calibration feature read switches the pad to 0x11) carries no
/// triggers: they read 0.
pub(super) fn parse(kind: Kind, data: &[u8]) -> Option<PadState> {
    // Where the common bytes start, and where the triggers and buttons lie
    // within them: the DualShock has buttons then triggers, the DualSense
    // triggers, a sequence byte, then buttons.
    let (common, triggers, b0) = match kind {
        Kind::Ds4 => match data.first()? {
            0x01 if data.len() >= 64 => (1, 7, 4), // USB: x y rx ry b0 b1 b2 z rz
            0x01 if data.len() >= 10 => return parse_minimal_ds4(data),
            0x11 if data.len() >= 78 => {
                if signed_crc(0xA1, &data[..74]) != u32::from_le_bytes(data[74..78].try_into().ok()?) {
                    return None;
                }
                (3, 7, 4) // Bluetooth: two reserved bytes after the id
            }
            _ => return None,
        },
        Kind::DualSense => match data.first()? {
            0x01 if data.len() >= 64 => (1, 4, 7), // USB: x y rx ry z rz seq b0 b1 b2 b3
            0x31 if data.len() >= 78 => {
                if signed_crc(0xA1, &data[..74]) != u32::from_le_bytes(data[74..78].try_into().ok()?) {
                    return None;
                }
                (2, 4, 7) // Bluetooth: one reserved byte after the id
            }
            _ => return None,
        },
    };
    let c = &data[common..];
    Some(PadState {
        buttons: buttons(c[b0], c[b0 + 1], c[b0 + 2]),
        left_trigger: f32::from(c[triggers]) / 255.0,
        right_trigger: f32::from(c[triggers + 1]) / 255.0,
        left_x: stick(c[0], false),
        left_y: stick(c[1], true),
        right_x: stick(c[2], false),
        right_y: stick(c[3], true),
    })
}

/// The DualShock's minimal Bluetooth report: sticks and buttons only.
fn parse_minimal_ds4(data: &[u8]) -> Option<PadState> {
    let c = &data[1..];
    Some(PadState {
        buttons: buttons(c[4], c[5], c[6]),
        left_x: stick(c[0], false),
        left_y: stick(c[1], true),
        right_x: stick(c[2], false),
        right_y: stick(c[3], true),
        ..Default::default()
    })
}

/// An output report setting the two motors (0 to 255 each), for the pad's
/// bus. Bluetooth reports carry the signed CRC; the DualShock's also says
/// how often to report (4 ms, as USB) and that HID data and a CRC follow;
/// the DualSense's carries a sequence number that turns over 0 to 15.
pub(super) fn rumble(kind: Kind, bt: bool, left: u8, right: u8, seq: u8) -> Vec<u8> {
    let mut data = match (kind, bt) {
        (Kind::Ds4, false) => {
            let mut d = vec![0u8; 32];
            d[0] = 0x05;
            d[1] = 0x01; // motor speeds valid
            d[4] = right;
            d[5] = left;
            d
        }
        (Kind::Ds4, true) => {
            let mut d = vec![0u8; 78];
            d[0] = 0x11;
            d[1] = 0x80 | 0x40 | 4; // HID data, CRC, 4 ms poll
            d[3] = 0x01;
            d[6] = right;
            d[7] = left;
            d
        }
        (Kind::DualSense, false) => {
            let mut d = vec![0u8; 63];
            d[0] = 0x02;
            d[1] = 0x02 | 0x01; // classic haptics, motor speeds valid
            d[3] = right;
            d[4] = left;
            d
        }
        (Kind::DualSense, true) => {
            let mut d = vec![0u8; 78];
            d[0] = 0x31;
            d[1] = (seq & 0xF) << 4;
            d[2] = 0x10; // the tag the pad asks for
            d[3] = 0x02 | 0x01;
            d[5] = right;
            d[6] = left;
            d
        }
    };
    if bt {
        let crc = signed_crc(0xA2, &data[..data.len() - 4]).to_le_bytes();
        let n = data.len();
        data[n - 4..].copy_from_slice(&crc);
    }
    data
}

/// The pads' device side: enumeration, one reader thread per pad, rumble.
#[cfg(windows)]
pub(super) mod devices {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
        DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, SP_DEVICE_INTERFACE_DATA, SP_DEVICE_INTERFACE_DETAIL_DATA_W,
        SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW, SetupDiGetDeviceInterfaceDetailW,
    };
    use windows_sys::Win32::Devices::HumanInterfaceDevice::{
        GUID_DEVINTERFACE_HID, HIDD_ATTRIBUTES, HidD_GetAttributes, HidD_GetFeature, HidD_SetOutputReport,
    };
    use windows_sys::Win32::Foundation::{CloseHandle, GENERIC_READ, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, ReadFile,
    };
    use windows_sys::Win32::System::IO::CancelIoEx;

    use super::{Kind, PadState, kind, parse, rumble};

    /// How often to look for pads plugged in or taken out.
    const ENUM_EVERY: std::time::Duration = std::time::Duration::from_secs(1);
    /// A reading older than this is a pad that stopped reporting (asleep or
    /// gone): the slot reads empty until a fresh one arrives.
    const STALE_MS: u128 = 500;

    /// One pad: its reader thread's latest reading, and the handle rumble
    /// writes to. The thread owns the reading loop; the handle stays open
    /// until the thread has been cancelled and joined.
    struct Pad {
        kind: Kind,
        bt: bool,
        path: String,
        /// As a number, so the pad (and the host source holding it) is Send.
        handle: usize,
        state: Arc<Mutex<Option<(PadState, Instant)>>>,
        alive: Arc<AtomicBool>,
        reader: Option<std::thread::JoinHandle<()>>,
        seq: u8,
    }

    impl Drop for Pad {
        fn drop(&mut self) {
            self.alive.store(false, Ordering::Relaxed);
            // SAFETY: our handle; unblocks the reader's ReadFile.
            unsafe { CancelIoEx(self.handle as HANDLE, std::ptr::null()) };
            if let Some(reader) = self.reader.take() {
                let _ = reader.join();
            }
            // SAFETY: our handle, the reader has left.
            unsafe { CloseHandle(self.handle as HANDLE) };
        }
    }

    #[derive(Default)]
    pub(in crate::modules::gameinput) struct Pads {
        pads: Vec<Pad>,
        enumerated: Option<Instant>,
    }

    impl Pads {
        /// The pad in `slot`, `None` while the slot is empty. Sony pads
        /// take the slots XInput leaves free, in enumeration order.
        pub(in crate::modules::gameinput) fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.enumerate();
            let pad = self.pads.get(slot)?;
            let state = pad.state.lock().unwrap_or_else(|e| e.into_inner());
            let (state, at) = state.as_ref()?;
            if at.elapsed().as_millis() > STALE_MS {
                return None;
            }
            Some(*state)
        }

        /// Motor speeds (0 to 255 each) to the pad in `slot`.
        pub(in crate::modules::gameinput) fn rumble(&mut self, slot: usize, left: u8, right: u8) {
            self.enumerate();
            let Some(pad) = self.pads.get_mut(slot) else { return };
            let data = rumble(pad.kind, pad.bt, left, right, pad.seq);
            pad.seq = (pad.seq + 1) & 0xF;
            // SAFETY: our handle and a report of the pad's own size.
            let ok = unsafe { HidD_SetOutputReport(pad.handle as HANDLE, data.as_ptr().cast(), data.len() as u32) };
            if !ok {
                tracing::debug!(path = %pad.path, "a Sony pad took no rumble report");
            }
        }

        /// Look for new pads, drop the ones whose reader has left.
        fn enumerate(&mut self) {
            self.pads.retain(|p| p.alive.load(Ordering::Relaxed));
            if self.enumerated.is_some_and(|at| at.elapsed() < ENUM_EVERY) {
                return;
            }
            self.enumerated = Some(Instant::now());
            // SAFETY: the HID interface class, present devices only.
            let set = unsafe { SetupDiGetClassDevsW(&GUID_DEVINTERFACE_HID, std::ptr::null(), std::ptr::null_mut(), DIGCF_PRESENT | DIGCF_DEVICEINTERFACE) };
            if set == INVALID_HANDLE_VALUE as isize {
                return;
            }
            for index in 0.. {
                let mut iface = SP_DEVICE_INTERFACE_DATA { cbSize: std::mem::size_of::<SP_DEVICE_INTERFACE_DATA>() as u32, ..Default::default() };
                // SAFETY: the set and a sized interface datum.
                if unsafe { SetupDiEnumDeviceInterfaces(set, std::ptr::null(), &GUID_DEVINTERFACE_HID, index, &mut iface) } == 0 {
                    break;
                }
                let Some(path) = path_of(set, &iface) else { continue };
                // Sony's vendor id is in the device path (USB `vid_054c`,
                // Bluetooth `vid&0002054c`): every other HID device (keyboards,
                // mice, headsets) is passed over without being opened, which
                // this once-a-second look would otherwise do to each of them.
                if !path.to_ascii_lowercase().contains("054c") {
                    continue;
                }
                if self.pads.iter().any(|p| p.path == path) {
                    continue;
                }
                if let Some(pad) = open(&path) {
                    tracing::info!(path = %path, kind = ?pad.kind, bt = pad.bt, "a Sony pad on raw HID");
                    self.pads.push(pad);
                }
            }
            // SAFETY: the set we made.
            unsafe { SetupDiDestroyDeviceInfoList(set) };
        }
    }

    /// The device path of one interface, `None` when it cannot be read.
    fn path_of(set: isize, iface: &SP_DEVICE_INTERFACE_DATA) -> Option<String> {
        let mut needed = 0u32;
        // SAFETY: sizing call with a null buffer.
        unsafe { SetupDiGetDeviceInterfaceDetailW(set, iface, std::ptr::null_mut(), 0, &mut needed, std::ptr::null_mut()) };
        if needed == 0 {
            return None;
        }
        // A u32 buffer: the detail starts with a u32 and must be aligned.
        let mut buf = vec![0u32; needed as usize / 4 + 2];
        // SAFETY: the buffer is sized for the detail the call writes.
        let detail = buf.as_mut_ptr().cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
        unsafe { (*detail).cbSize = std::mem::size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32 };
        // SAFETY: the sized buffer and detail.
        if unsafe { SetupDiGetDeviceInterfaceDetailW(set, iface, detail, needed, std::ptr::null_mut(), std::ptr::null_mut()) } == 0 {
            return None;
        }
        // SAFETY: the path the call wrote, a wide string at the detail's end.
        let path = unsafe { (*detail).DevicePath.as_ptr() };
        let len = (0..).take_while(|&i| unsafe { *path.add(i) } != 0).count();
        // SAFETY: the path's own bytes, just measured.
        Some(String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(path, len) }))
    }

    /// Open one HID device; `None` when it is not a Sony pad we know or
    /// cannot be opened. A Bluetooth pad is asked for its full reports (the
    /// feature read switches the DualShock from the minimal report; the
    /// DualSense starts reporting after a feature read and an output).
    fn open(path: &str) -> Option<Pad> {
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        // SAFETY: a null-terminated path; shared read/write, as other HID
        // clients (Steam, DS4Windows) open it too.
        let handle = unsafe {
            CreateFileW(wide.as_ptr(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut())
        };
        if handle == INVALID_HANDLE_VALUE {
            return None;
        }
        let mut attrs = HIDD_ATTRIBUTES { Size: std::mem::size_of::<HIDD_ATTRIBUTES>() as u32, ..Default::default() };
        // SAFETY: our handle and a sized attributes block.
        let ok = unsafe { HidD_GetAttributes(handle, &mut attrs) };
        let kind = ok.then(|| kind(attrs.VendorID, attrs.ProductID)).flatten();
        let Some(kind) = kind else {
            // SAFETY: our handle, not a pad we know.
            unsafe { CloseHandle(handle) };
            return None;
        };
        let bt = path.to_uppercase().contains("BTHENUM");
        if bt {
            // The feature read that switches the pad to its full reports:
            // 0x05 (41 bytes) for the DualShock, 0x20 (64) for the DualSense.
            let (id, len) = match kind {
                Kind::Ds4 => (0x05u8, 41usize),
                Kind::DualSense => (0x20, 64),
            };
            let mut feature = vec![0u8; len];
            feature[0] = id;
            // SAFETY: our handle and a feature buffer of the report's size.
            if !unsafe { HidD_GetFeature(handle, feature.as_mut_ptr().cast(), len as u32) } {
                tracing::debug!(path, "a Sony pad gave no calibration/firmware feature; reading on");
            }
            // An output report too: the DualShock's sets the 4 ms poll, the
            // DualSense's starts its Bluetooth reporting.
            let init = rumble(kind, true, 0, 0, 0);
            // SAFETY: our handle and a report of the pad's own size.
            unsafe { HidD_SetOutputReport(handle, init.as_ptr().cast(), init.len() as u32) };
        }
        let state = Arc::new(Mutex::new(None));
        let alive = Arc::new(AtomicBool::new(true));
        let reader = {
            let (state, alive) = (Arc::clone(&state), Arc::clone(&alive));
            let handle_num = handle as usize;
            let spawned = std::thread::Builder::new().name("hid-pad".into()).spawn(move || {
                let handle = handle_num as HANDLE;
                let mut buf = [0u8; 128];
                while alive.load(Ordering::Relaxed) {
                    let mut got = 0u32;
                    // SAFETY: our handle and buffer; blocks until a report.
                    if unsafe { ReadFile(handle, buf.as_mut_ptr(), buf.len() as u32, &mut got, std::ptr::null_mut()) } == 0 {
                        break;
                    }
                    if let Some(parsed) = parse(kind, &buf[..got as usize]) {
                        *state.lock().unwrap_or_else(|e| e.into_inner()) = Some((parsed, Instant::now()));
                    }
                }
                alive.store(false, Ordering::Relaxed);
            });
            match spawned {
                Ok(reader) => reader,
                Err(e) => {
                    tracing::warn!(error = %e, path, "no reader thread for a Sony pad");
                    // SAFETY: our handle, no reader was started.
                    unsafe { CloseHandle(handle) };
                    return None;
                }
            }
        };
        Some(Pad { kind, bt, path: path.to_string(), handle: handle as usize, state, alive, reader: Some(reader), seq: 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CRC-32 of the standard check string.
    #[test]
    fn crc32_matches_the_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    /// A Bluetooth report's CRC: the seed byte goes before the report's own
    /// bytes, and the result lies little-endian in the last four.
    fn sign_input(data: &mut [u8]) {
        let crc = signed_crc(0xA1, &data[..data.len() - 4]).to_le_bytes();
        let n = data.len();
        data[n - 4..].copy_from_slice(&crc);
    }

    fn ds4_usb() -> Vec<u8> {
        let mut d = vec![0u8; 64];
        d[0] = 0x01;
        d[1..5].fill(128); // centred sticks
        d[5] = 0x08; // hat neutral
        d
    }

    fn dualsense_usb() -> Vec<u8> {
        let mut d = vec![0u8; 64];
        d[0] = 0x01;
        d[1..5].fill(128);
        d[8] = 0x08; // hat neutral
        d
    }

    #[test]
    fn a_neutral_report_is_a_centred_pad() {
        for kind in [Kind::Ds4, Kind::DualSense] {
            let d = if kind == Kind::Ds4 { ds4_usb() } else { dualsense_usb() };
            assert_eq!(parse(kind, &d), Some(PadState::default()));
        }
    }

    #[test]
    fn buttons_map_to_the_console_bits() {
        // DualSense USB: buttons0 at 8, buttons1 at 9.
        let mut d = dualsense_usb();
        d[8] = 0x20 | 0x08; // cross, hat neutral
        d[9] = 0x20; // options
        let p = parse(Kind::DualSense, &d).unwrap();
        assert_eq!(p.buttons, A | MENU);
        // DualShock USB: buttons0 at 5, buttons1 at 6.
        let mut d = ds4_usb();
        d[5] = 0x10 | 0x80 | 0x08; // square, triangle, hat neutral
        d[6] = 0x01 | 0x40; // L1, L3
        let p = parse(Kind::Ds4, &d).unwrap();
        assert_eq!(p.buttons, X | Y | LEFT_SHOULDER | LEFT_STICK);
    }

    #[test]
    fn the_touchpad_click_reads_as_view() {
        let mut d = dualsense_usb();
        d[10] = 0x02; // buttons2: touchpad
        assert_eq!(parse(Kind::DualSense, &d).unwrap().buttons, VIEW);
        let mut d = ds4_usb();
        d[7] = 0x02;
        assert_eq!(parse(Kind::Ds4, &d).unwrap().buttons, VIEW);
        // The PS home button stays dropped.
        let mut d = dualsense_usb();
        d[10] = 0x01;
        assert_eq!(parse(Kind::DualSense, &d).unwrap().buttons, 0);
    }

    #[test]
    fn the_hat_covers_eight_directions_and_neutral() {
        let mut d = dualsense_usb();
        for (value, bits) in [(0u8, UP), (2, RIGHT), (4, DOWN), (6, LEFT), (1, UP | RIGHT), (8, 0), (15, 0)] {
            d[8] = value;
            assert_eq!(parse(Kind::DualSense, &d).unwrap().buttons, bits, "hat {value}");
        }
    }

    #[test]
    fn sticks_and_triggers_span_their_ranges() {
        let mut d = dualsense_usb();
        d[1] = 0; // left x: full left
        d[2] = 255; // left y: full down
        d[3] = 255; // right x: full right
        d[5] = 255; // left trigger
        d[6] = 128; // right trigger: half
        let p = parse(Kind::DualSense, &d).unwrap();
        assert_eq!(p.left_x, -1.0);
        assert_eq!(p.left_y, -1.0); // down is negative
        assert_eq!(p.right_x, 1.0);
        assert_eq!(p.left_trigger, 1.0);
        assert!((p.right_trigger - 128.0 / 255.0).abs() < 1e-6);
        // DualShock: triggers after the buttons.
        let mut d = ds4_usb();
        d[8] = 255;
        d[9] = 255;
        let p = parse(Kind::Ds4, &d).unwrap();
        assert_eq!((p.left_trigger, p.right_trigger), (1.0, 1.0));
    }

    #[test]
    fn bluetooth_reports_parse_with_their_offsets_and_crc() {
        // DualShock 0x11: common at 3, buttons0 at 7, triggers at 10.
        let mut d = vec![0u8; 78];
        d[0] = 0x11;
        d[3..7].fill(128);
        d[7] = 0x40 | 0x08; // circle, hat neutral
        d[10] = 255;
        sign_input(&mut d);
        let p = parse(Kind::Ds4, &d).unwrap();
        assert_eq!(p.buttons, B);
        assert_eq!(p.left_trigger, 1.0);
        // A flipped byte fails the CRC.
        d[7] ^= 0x01;
        assert_eq!(parse(Kind::Ds4, &d), None);
        // DualSense 0x31: common at 2, buttons0 at 9.
        let mut d = vec![0u8; 78];
        d[0] = 0x31;
        d[2..6].fill(128);
        d[9] = 0x20 | 0x08; // cross, hat neutral
        sign_input(&mut d);
        assert_eq!(parse(Kind::DualSense, &d).unwrap().buttons, A);
    }

    #[test]
    fn the_minimal_ds4_bluetooth_report_has_no_triggers() {
        let mut d = vec![0u8; 10];
        d[0] = 0x01;
        d[1..5].fill(128);
        d[5] = 0x20 | 0x08; // cross, hat neutral
        let p = parse(Kind::Ds4, &d).unwrap();
        assert_eq!(p.buttons, A);
        assert_eq!((p.left_trigger, p.right_trigger), (0.0, 0.0));
    }

    #[test]
    fn rumble_reports_carry_the_motors_and_a_valid_crc() {
        // DualShock USB: id 0x05, motors at 4 and 5.
        let d = rumble(Kind::Ds4, false, 0x12, 0x34, 0);
        assert_eq!((d[0], d[1], d[4], d[5]), (0x05, 0x01, 0x34, 0x12));
        // DualShock Bluetooth: id 0x11, hw control, motors at 6 and 7, CRC.
        let d = rumble(Kind::Ds4, true, 0x12, 0x34, 0);
        assert_eq!((d[0], d[1], d[3], d[6], d[7]), (0x11, 0xC4, 0x01, 0x34, 0x12));
        assert_eq!(u32::from_le_bytes(d[74..78].try_into().unwrap()), signed_crc(0xA2, &d[..74]));
        // DualSense USB: id 0x02, haptics flags, motors at 3 and 4.
        let d = rumble(Kind::DualSense, false, 0x12, 0x34, 0);
        assert_eq!((d[0], d[1], d[3], d[4]), (0x02, 0x03, 0x34, 0x12));
        // DualSense Bluetooth: id 0x31, tag, sequence, motors at 5 and 6.
        let d = rumble(Kind::DualSense, true, 0x12, 0x34, 5);
        assert_eq!((d[0], d[1], d[2], d[3], d[5], d[6]), (0x31, 0x50, 0x10, 0x03, 0x34, 0x12));
        assert_eq!(u32::from_le_bytes(d[74..78].try_into().unwrap()), signed_crc(0xA2, &d[..74]));
    }

    #[test]
    fn only_sony_pads_we_know_are_taken() {
        assert_eq!(kind(0x054c, 0x05c4), Some(Kind::Ds4));
        assert_eq!(kind(0x054c, 0x09cc), Some(Kind::Ds4));
        assert_eq!(kind(0x054c, 0x0ce6), Some(Kind::DualSense));
        assert_eq!(kind(0x054c, 0x0df2), Some(Kind::DualSense));
        assert_eq!(kind(0x054c, 0x0ba0), None); // the wireless dongle
        assert_eq!(kind(0x045e, 0x028e), None); // an Xbox pad
    }

    #[test]
    fn foreign_reports_are_refused() {
        assert_eq!(parse(Kind::Ds4, &[]), None);
        assert_eq!(parse(Kind::Ds4, &[0x02; 64]), None);
        assert_eq!(parse(Kind::DualSense, &[0x31; 78]), None); // CRC all zeros
    }
}
