//! Memory `allocate_upload` (`list.rs`) hands out: the title's CPU writes
//! it and its shaders read it at the same address (the structure builder's
//! instance descriptions lie there).
//!
//! The console's GPU addresses have 40 bits, and a translated shader that
//! reads by address has no more (`victory_shader`'s `Lower::memory`): memory
//! from the process heap lies above 2^40 and was read at another address, as
//! zeros. So this memory is taken in blocks of 64 KiB out of arenas in
//! [4 GiB, 2^37), as upstream VIctory 0f637570 and 6d021fe3 place it (there
//! an allocation of its own each). An arena keeps its address and host
//! copy ([`crate::shadow`]) for the life of the process: the directory
//! ([`crate::memory`]) keeps the copy it found at that address. When RAM
//! is low, an empty arena can give its committed CPU pages back to Windows.
//! `VICTORY_UPLOAD_LOW=0`: from the process heap, as before.

use std::sync::{Arc, Mutex, OnceLock};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, PAGE_READWRITE, VirtualAlloc, VirtualFree};

/// What blocks are cut on: a page of the directory of memory by address.
const BLOCK: usize = 64 << 10;
/// An arena's size, if one request does not need more.
const ARENA: usize = 4 << 20;

struct Arena {
    at: usize,
    /// Per block whether it is handed out.
    taken: Vec<bool>,
    committed: bool,
    empty_since: Option<u64>,
    /// Held by a CPU scan of an upload block while it reads the arena.
    readers: Arc<()>,
}

impl Arena {
    fn new(at: usize, blocks: usize) -> Self {
        Self {
            at,
            taken: vec![false; blocks],
            committed: true,
            empty_since: None,
            readers: Arc::new(()),
        }
    }

    fn take(&mut self, n: usize) -> Option<usize> {
        let first = gap(&self.taken, n)?;
        if !self.committed {
            // SAFETY: this is the same reserved, write-watched arena.
            let at = unsafe {
                VirtualAlloc(self.at as *const _, self.taken.len() * BLOCK, MEM_COMMIT, PAGE_READWRITE)
            };
            if at.is_null() {
                return None;
            }
            self.committed = true;
        }
        self.taken[first..first + n].fill(true);
        self.empty_since = None;
        Some(self.at + first * BLOCK)
    }

    fn give(&mut self, at: usize, n: usize, now: u64) {
        let first = (at - self.at) / BLOCK;
        self.taken[first..first + n].fill(false);
        if !self.taken.contains(&true) {
            self.empty_since = Some(now);
        }
    }

    fn trim(&mut self, now: u64, idle_ms: u64) -> usize {
        if !self.committed
            || !self.empty_since.is_some_and(|since| now.saturating_sub(since) >= idle_ms)
            || Arc::strong_count(&self.readers) != 1
        {
            return 0;
        }
        // SAFETY: the arena has no live uploads or CPU scans. Keep its reservation.
        if unsafe { VirtualFree(self.at as *mut _, 0, MEM_DECOMMIT) } == 0 {
            return 0;
        }
        self.committed = false;
        self.taken.len() * BLOCK
    }
}

static ARENAS: Mutex<Vec<Arena>> = Mutex::new(Vec::new());

/// Called by the submission sweep while the host is under memory pressure.
pub(crate) fn trim_idle() {
    // The raw-copy timing mode assumes title addresses stay committed.
    #[cfg(feature = "diagnostics")]
    if crate::copystat::mode() == 1 {
        return;
    }
    let now = crate::host::coarse_ms();
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    let bytes: usize = ARENAS.lock().unwrap_or_else(|e| e.into_inner())
        .iter_mut()
        .map(|arena| arena.trim(now, idle_ms))
        .sum();
    if bytes != 0 {
        tracing::info!(bytes, "idle list upload pages decommitted");
    }
}

/// Upload memory of one request, zeroed, given back when dropped.
pub(crate) struct Upload(Kind);

enum Kind {
    /// Address, bytes.
    Low(usize, usize),
    Heap(Vec<u8>),
}

fn low() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_LOW").is_none_or(|v| v != "0"))
}

/// The first place of `n` free blocks side by side.
fn gap(taken: &[bool], n: usize) -> Option<usize> {
    let mut free = 0;
    for (i, &t) in taken.iter().enumerate() {
        free = if t { 0 } else { free + 1 };
        if free == n {
            return Some(i + 1 - n);
        }
    }
    None
}

/// Fresh zeroed memory in [4 GiB, 2^37) (where the directory of memory by
/// address reaches, `MEMORY_PAGES`), write-watched as the title's own
/// pools are (copies then take only written pages).
fn reserve(len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MEM_RESERVE, MemExtendedParameterAddressRequirements, VirtualAlloc2,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: (1usize << 32) as *mut _,
        HighestEndingAddress: ((1usize << 37) - 1) as *mut _,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a fresh allocation; the parameter points at `requirements`,
    // which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            std::ptr::null_mut(),
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    } as usize;
    (at != 0).then_some(at)
}

/// Owns a low-address allocation while its GPU copy is being set up and
/// while the address directory uses it.
pub(crate) struct Reservation(usize);

impl Reservation {
    pub(crate) fn new(len: usize) -> Option<Self> {
        reserve(len).map(Self)
    }

    pub(crate) fn address(&self) -> usize {
        self.0
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::MEM_RELEASE;
        // SAFETY: this is the base of the allocation owned by this value.
        unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
    }
}

impl Upload {
    pub(crate) fn new(len: usize) -> Option<Upload> {
        if !low() {
            return Some(Upload(Kind::Heap(vec![0; len])));
        }
        let n = len.max(1).div_ceil(BLOCK);
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        let found = arenas.iter_mut()
            .filter(|arena| arena.committed)
            .find_map(|arena| arena.take(n))
            .or_else(|| arenas.iter_mut().filter(|arena| !arena.committed).find_map(|arena| arena.take(n)));
        let at = match found {
            Some(at) => at,
            None => {
                let blocks = n.max(ARENA / BLOCK);
                let bytes = blocks.checked_mul(BLOCK)?;
                let at = reserve(bytes)?;
                crate::shadow::register(at, at as u64, bytes as u64);
                tracing::info!(at = format_args!("{at:#x}"), bytes, "memory for lists' uploads, where shaders reach it by address");
                let mut arena = Arena::new(at, blocks);
                arena.taken[..n].fill(true);
                arenas.push(arena);
                at
            }
        };
        // SAFETY: the blocks are the arena's and nobody else's now.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
        Some(Upload(Kind::Low(at, len)))
    }

    pub(crate) fn start(&mut self) -> *mut u8 {
        match &mut self.0 {
            Kind::Low(at, _) => *at as *mut u8,
            Kind::Heap(block) => block.as_mut_ptr(),
        }
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        let Kind::Low(at, len) = self.0 else { return };
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(arena) = arenas.iter_mut().find(|a| (a.at..a.at + a.taken.len() * BLOCK).contains(&at)) {
            arena.give(at, len.max(1).div_ceil(BLOCK), crate::host::coarse_ms());
        }
    }
}

/// Blocks handed out at an address, with their CPU pages pinned for the scan.
pub(crate) struct Block {
    pub(crate) at: usize,
    pub(crate) len: usize,
    _reader: Arc<()>,
}

pub(crate) fn block(address: usize) -> Option<Block> {
    let arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
    let arena = arenas.iter().find(|a| (a.at..a.at + a.taken.len() * BLOCK).contains(&address))?;
    let first = (address - arena.at) / BLOCK;
    let n = arena.taken[first..].iter().take_while(|t| **t).count();
    (n > 0).then(|| Block { at: arena.at + first * BLOCK, len: n * BLOCK, _reader: arena.readers.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_arena_releases_commit_and_keeps_the_address_write_watched() {
        use windows_sys::Win32::System::Memory::{
            GetWriteWatch, MEMORY_BASIC_INFORMATION, MEM_RESERVE, ResetWriteWatch, VirtualQuery,
        };

        let reservation = Reservation::new(2 * BLOCK).unwrap();
        let base = reservation.address();
        let mut arena = Arena::new(base, 2);
        let first = arena.take(1).unwrap();
        let second = arena.take(1).unwrap();
        // SAFETY: the first block is committed and held by this test.
        unsafe {
            (first as *mut u8).write_volatile(0xff);
            assert_eq!(ResetWriteWatch(base as *const _, 2 * BLOCK), 0);
        }
        arena.give(first, 1, 10);
        assert_eq!(arena.trim(30, 10), 0);
        let reader = arena.readers.clone();
        arena.give(second, 1, 30);
        assert_eq!(arena.trim(50, 10), 0);
        drop(reader);
        assert_eq!(arena.trim(39, 10), 0);
        assert_eq!(arena.trim(40, 10), 2 * BLOCK);
        assert_eq!(arena.trim(50, 10), 0);

        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a sized output structure; the arena is still reserved.
        assert_ne!(unsafe { VirtualQuery(base as *const _, &mut info, size_of_val(&info)) }, 0);
        assert_eq!(info.State, MEM_RESERVE);
        assert_eq!(arena.take(1), Some(base));
        // SAFETY: the test holds the recommitted block.
        unsafe {
            assert_eq!((base as *const u8).read_volatile(), 0);
            (base as *mut u8).write_volatile(1);
        }
        let mut pages = [std::ptr::null_mut(); 16];
        let mut count = pages.len();
        let mut granularity = 0;
        // SAFETY: the output has room for count addresses from the committed block.
        let result = unsafe { GetWriteWatch(0, base as *const _, BLOCK, pages.as_mut_ptr(), &mut count, &mut granularity) };
        assert_eq!(result, 0);
        assert!(pages[..count].contains(&(base as *mut _)));
    }

    #[test]
    fn blocks_lie_below_40_bits_and_are_used_again_zeroed() {
        let mut a = Upload::new(100).unwrap();
        let mut b = Upload::new(BLOCK + 1).unwrap();
        let (pa, pb) = (a.start(), b.start());
        assert!((pa as usize) >= 1 << 32 && (pb as usize) + 2 * BLOCK <= 1 << 40);
        assert!((pa as usize).is_multiple_of(BLOCK) && pa != pb);
        // SAFETY: 100 bytes were handed out.
        unsafe { pa.write_bytes(0xab, 100) };
        drop(a);
        // The lowest free place (another test may have taken it meanwhile;
        // zeroed either way).
        let mut c = Upload::new(100).unwrap();
        // SAFETY: as above.
        assert!(unsafe { std::slice::from_raw_parts(c.start(), 100) }.iter().all(|&x| x == 0));
        // More than an arena.
        let mut d = Upload::new(ARENA + 1).unwrap();
        // SAFETY: the bytes were handed out.
        unsafe { d.start().add(ARENA).write(1) };
        drop(b);
    }

    #[test]
    fn a_gap_is_blocks_side_by_side() {
        assert_eq!(gap(&[true, false, true, false, false, true], 1), Some(1));
        assert_eq!(gap(&[true, false, true, false, false, true], 2), Some(3));
        assert_eq!(gap(&[true, false, true, false, false, true], 3), None);
    }
}
