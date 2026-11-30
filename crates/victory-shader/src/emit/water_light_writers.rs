//! Every lane still in the water's tiled light programs writes the tile's froxel column, not
//! the one lane the program picks (`VICTORY_WATER_ALL_WRITE=0`: as built).
//!
//! `water_shading:CS_TransmissionVolumetrics_Tiled` (`5dc3b25986622949`) and `_Tiled_LocalLights`
//! (`6f225b641c5b0708`), GTA VI 1.0.2.1: each 8x8 tile works out its light per depth slab with
//! wave sums, and the lane that holds the tile's farthest depth (found through the least /
//! greatest depth the group keeps in LDS) stores the column's slices; the values stored are
//! the sums over the wave, the same in every lane. On a host of 32-lane waves that lane's mask
//! selected none of the lanes in many tiles (capture-4: 384 of the plain program's 3,334, all
//! of their pixels water and lit; cause in the translation not found). The tiles with local
//! lights have another fault (`water_tile_append::local_plain`). Here the `s_and_saveexec` that narrows EXEC to that lane
//! becomes `s_mov` of EXEC, so the lanes in the slab loop all store the same values, each at
//! its own pixel's column. Replayed (capture-4): the plain program's tiles left without
//! light 384 of 3,334 -> 10, at 0.38 ms of the card for the dispatch.

use crate::native::{HwStage, NativeProgram};

pub(super) const TILED: [u8; 16] = [0x24, 0x12, 0x6c, 0x14, 0xdc, 0x76, 0x19, 0xb0, 0x82, 0xef, 0x57, 0x12, 0x96, 0x03, 0x88, 0x90];
pub(super) const LOCAL_LIGHTS: [u8; 16] =
    [0x70, 0x99, 0xa5, 0x7f, 0xde, 0xd1, 0x42, 0x61, 0x3b, 0x44, 0xf4, 0x10, 0x46, 0x3d, 0x6b, 0xe6];

/// (offset, the instruction there, what it becomes): `s_and_saveexec_b64 sD, sM` ->
/// `s_mov_b64 sD, exec`.
const TILED_SITES: [(usize, u32, u32); 3] =
    [(0x2da4, 0xBE86_2406, 0xBE86_047E), (0x31c0, 0xBE98_2400, 0xBE98_047E), (0x3644, 0xBE98_2400, 0xBE98_047E)];
const LOCAL_SITES: [(usize, u32, u32); 3] =
    [(0x4d20, 0xBE86_244A, 0xBE86_047E), (0x5128, 0xBE98_244A, 0xBE98_047E), (0x55a8, 0xBE98_244A, 0xBE98_047E)];

pub(super) fn on() -> bool {
    std::env::var("VICTORY_WATER_ALL_WRITE").map_or(true, |v| v.trim() != "0")
}

/// Patches `native` if it is one of the two programs, as built for the console; else leaves it.
pub(super) fn rewrite(digest: &[u8; 16], native: &mut NativeProgram) {
    let (sites, len) = match *digest {
        TILED => (&TILED_SITES, 14528),
        LOCAL_LIGHTS => (&LOCAL_SITES, 22592),
        _ => return,
    };
    if native.stage != HwStage::Cs || !native.wave64 || native.code.len() != len {
        return;
    }
    let word = |code: &[u8], at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    if sites.iter().any(|&(at, was, _)| word(&native.code, at) != was) {
        return;
    }
    for &(at, _, now) in sites {
        native.code[at..at + 4].copy_from_slice(&now.to_le_bytes());
    }
}
