//! Lower the wave-wide allocation of two transmission tile lists on wave32.
//!
//! `water_shading:CS_TransmissionVolumetrics_GenerateTiles` (GTA VI 1.0.2.1) puts each 8x8
//! tile with water in one of two lists (plain, and with local lights) for the tiled light
//! programs after it. It reserves the list slots for the whole console wave at once: the
//! first lane adds the wave's count to the list's counter and every lane takes its slot
//! from that base and its place among the running lanes. On a host of 32-lane waves the
//! console wave is two host waves, and that hand-over across them went wrong for some
//! waves: two tiles in one slot, a tile in none. Seen in capture-4 (RTX 4070 SUPER): 28 of
//! the plain list's 3,334 entries were repeats, and the tiles left out (those that also
//! hold a boat, a person, a shore) kept no light: the dark rectangles on the water.
//!
//! Here each lane reserves its own slot with an atomic add of one: right at any wave
//! size; only the order within a list changes, which the tiled programs do not depend on.
//!
//! Port of VIctory-NVIDIA 69e7e009 (xss3009, "Fix transmission tile allocation on wave32
//! hosts", GPL-3.0). `VICTORY_WATER_TILE_APPEND=0` leaves the program as it is.

use std::ops::Range;

use crate::native::{HwStage, NativeProgram};
use crate::ShaderError;

pub(super) const CONTAINER_ID: [u8; 16] = [
    0xf5, 0xd1, 0x0c, 0xde, 0x74, 0x33, 0x37, 0x82, 0xf3, 0x0f, 0x9b, 0xb5, 0x56, 0xc0, 0x73, 0xd4,
];
const PROGRAM_ID: u64 = 0x377a_8d97_4fb8_631f;
const PROGRAM_BYTES: usize = 2112;

/// Whether the rewrite is on (`VICTORY_WATER_TILE_APPEND=0`: off).
pub(super) fn on() -> bool {
    std::env::var("VICTORY_WATER_TILE_APPEND").map_or(true, |v| v.trim() != "0")
}

/// Whether the tiles with local lights go to the plain list (`VICTORY_WATER_LOCAL_PLAIN=0`:
/// to their own list, as built).
///
/// `_Tiled_LocalLights` (`6f225b641c5b0708`), which lights those tiles, does not end on a host
/// of 32-lane waves: its lanes loop until the translation's round limit stops the program,
/// so the tiles keep no light at all (capture-4, RTX 4070 SUPER: 35 of 49, the dark block
/// beside a lit boat) and the one dispatch costs 8.5 ms of the card. In the plain list
/// `_Tiled` lights them as any other water tile, without the local lights' share (their
/// glow in the water's volume). Replayed: the block gone from the frame's scene colour, the
/// frame 55.6 -> 45.9 ms on the card.
pub(super) fn local_plain() -> bool {
    std::env::var("VICTORY_WATER_LOCAL_PLAIN").map_or(true, |v| v.trim() != "0")
}

/// The class test at 0x6a0, `v_cmpx_eq_u32 exec, 0, v10` (the lanes whose tile has no local
/// light take the plain list), becomes `v_cmpx_eq_u32 exec, v10, v10`: every lane does. The
/// local list's append then runs for no lane and its count stays 0.
pub(super) fn local_to_plain(native: &mut NativeProgram) -> Result<(), ShaderError> {
    const AT: usize = 0x6a0;
    const WAS: u32 = 0x7DA4_1480;
    const NOW: u32 = 0x7DA4_150A;
    if native.code.len() != PROGRAM_BYTES || u32::from_le_bytes(native.code[AT..AT + 4].try_into().unwrap()) != WAS {
        return Err(ShaderError::Malformed("unexpected transmission tile program class test"));
    }
    native.code[AT..AT + 4].copy_from_slice(&NOW.to_le_bytes());
    Ok(())
}

pub(super) fn rewrite(native: &mut NativeProgram) -> Result<(), ShaderError> {
    if native.stage != HwStage::Cs || !native.wave64 || native.code.len() != PROGRAM_BYTES {
        return Err(ShaderError::Malformed("unexpected transmission tile program"));
    }
    let code = &mut native.code;
    let fingerprint = code.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    if fingerprint != PROGRAM_ID {
        return Err(ShaderError::Malformed("unexpected transmission tile program body"));
    }

    // The incoming EXEC masks already select the two disjoint classes. Keep
    // those masks and the original counters, but reserve one slot per lane.
    // The original v_mov_b32 source is inline constant 0; its low bit makes
    // it inline constant 1. Keep every address, atomic, and wait from the
    // input program. Its branch targets and index reversal stay in place.
    let mut unit_move: [u8; 4] = code[0x6c4..0x6c8].try_into().unwrap();
    unit_move[0] |= 1;
    let nop: [u8; 4] = code[0x6d8..0x6dc].try_into().unwrap();
    inline_append(code, 0x6a8..0x704, unit_move, nop, &[0x6dc..0x6e4, 0x6f0..0x6f4]);
    inline_append(
        code,
        0x70c..0x774,
        unit_move,
        nop,
        &[0x740..0x748, 0x74c..0x754, 0x75c..0x760, 0x770..0x774],
    );
    Ok(())
}

fn inline_append(code: &mut [u8], body: Range<usize>, unit_move: [u8; 4], nop: [u8; 4], kept: &[Range<usize>]) {
    let mut append = Vec::with_capacity(body.len());
    append.extend_from_slice(&unit_move);
    for range in kept {
        append.extend_from_slice(&code[range.clone()]);
    }
    let written = append.len();
    let body = &mut code[body];
    body[..written].copy_from_slice(&append);
    for slot in body[written..].chunks_exact_mut(4) {
        slot.copy_from_slice(&nop);
    }
}
