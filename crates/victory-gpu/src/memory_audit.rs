//! An opt-in census of the backing of live copies and the lifetime of
//! colour and depth targets. This path reads accounting data.

use std::collections::BTreeMap;

/// A live copy's named range: the title bytes it mirrors, and the D3D12
/// placement that holds them. `buffer` is the placement's resource identity
/// (its GPU virtual address, one per live buffer); `placed_at` is the GPU
/// address of `start`'s first byte. One buffer shared by two paths carries
/// the same identity and offset in both, so the census can tell it apart
/// from two placements over the same source pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub(crate) start: u64,
    pub(crate) bytes: u64,
    pub(crate) buffer: u64,
    pub(crate) placed_at: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Backing {
    pub(crate) generation: u64,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
    /// The D3D12 buffer this piece sits in (its GPU virtual address).
    pub(crate) buffer: u64,
    /// The GPU address of this piece's first byte.
    pub(crate) placed_at: u64,
}

/// Intersect copy ranges with the live views and translate to section
/// offsets. Holes and sections whose generation is gone contribute nothing.
/// Each piece keeps its span's placement, advanced by the piece's offset
/// from the span's start.
pub(crate) fn resolve_backings(
    spans: &[Span],
    views: &BTreeMap<usize, (usize, usize, u64)>,
    section: impl Fn(usize) -> Option<(u64, u64)>,
) -> Vec<Backing> {
    let mut out = Vec::new();
    for span in spans {
        let (start, bytes) = (span.start, span.bytes);
        let at = start as usize;
        let end = at.saturating_add(bytes as usize);
        if at >= end {
            continue;
        }
        let first = views
            .range(..=at)
            .next_back()
            .filter(|(base, (len, ..))| base.saturating_add(*len) > at)
            .map_or(at, |(&base, _)| base);
        for (&base, &(len, handle, offset)) in views.range(first..end) {
            let Some((generation, section_bytes)) = section(handle) else {
                continue;
            };
            let from = at.max(base);
            let to = end.min(base.saturating_add(len));
            let offset = offset.saturating_add((from - base) as u64);
            let bytes = ((to - from) as u64).min(section_bytes.saturating_sub(offset));
            if bytes != 0 {
                out.push(Backing {
                    generation,
                    offset,
                    bytes,
                    buffer: span.buffer,
                    placed_at: span.placed_at.saturating_add((from - at) as u64),
                });
            }
        }
    }
    out
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Coverage {
    /// Source XMem bytes each path names (a byte named twice counts twice).
    mapped: [u64; 2],
    /// Source bytes two or more distinct buffers of one path hold.
    repeated: [u64; 2],
    /// Source bytes both paths name through distinct buffers: real duplicates.
    shared: u64,
    /// Source bytes both paths name through one and the same buffer: a single
    /// physical placement, not a duplicate.
    shared_same_buffer: u64,
    /// GPU bytes of the placements themselves, each buffer range counted once
    /// however many paths name it.
    placed: u64,
}

/// Count the source pages each path's copies cover, and the physical D3D12
/// placements behind them. A buffer both paths name is one placement; two
/// buffers over the same source bytes are a duplicate. Generations never
/// meet: a remapped page's old backing is of the section as it was.
fn coverage(backings: [&[Backing]; 2]) -> Coverage {
    let mut events = Vec::new();
    let mut placed = Vec::new();
    for (kind, ranges) in backings.into_iter().enumerate() {
        for range in ranges.iter().filter(|range| range.bytes != 0) {
            events.push((range.generation, range.offset, kind, 1i64, range.buffer));
            events.push((range.generation, range.offset + range.bytes, kind, -1i64, range.buffer));
            placed.push((range.placed_at, 1i64));
            placed.push((range.placed_at + range.bytes, -1i64));
        }
    }
    events.sort_unstable();
    let mut result = Coverage::default();
    let mut previous = None;
    let mut active = [0i64; 2];
    // Per buffer: how many ranges of each path are over it right now.
    let mut buffers: std::collections::HashMap<u64, [i64; 2]> = std::collections::HashMap::new();
    let mut distinct = [0i64; 2];
    let mut total = 0i64;
    for (generation, offset, kind, change, buffer) in events {
        if let Some((before, at)) = previous {
            if before == generation {
                let bytes = offset - at;
                for k in 0..2 {
                    result.mapped[k] += bytes * active[k] as u64;
                    result.repeated[k] += bytes * distinct[k].saturating_sub(1).max(0) as u64;
                }
                if active.iter().all(|&n| n > 0) {
                    if total >= 2 {
                        result.shared += bytes;
                    } else {
                        result.shared_same_buffer += bytes;
                    }
                }
            } else {
                debug_assert_eq!(active, [0; 2]);
                debug_assert_eq!(distinct, [0; 2]);
                debug_assert_eq!(total, 0);
            }
        }
        let refs = buffers.entry(buffer).or_default();
        let any_before = refs.iter().any(|&n| n > 0);
        let kind_before = refs[kind];
        refs[kind] += change;
        if kind_before == 0 && refs[kind] > 0 {
            distinct[kind] += 1;
        } else if kind_before > 0 && refs[kind] == 0 {
            distinct[kind] -= 1;
        }
        let any_after = refs.iter().any(|&n| n > 0);
        if !any_before && any_after {
            total += 1;
        } else if any_before && !any_after {
            total -= 1;
        }
        active[kind] += change;
        previous = Some((generation, offset));
    }
    // The placements' own bytes: the union of their GPU ranges.
    placed.sort_unstable();
    let mut depth = 0i64;
    let mut previous = None;
    for (at, change) in placed {
        if let Some(before) = previous
            && depth > 0
        {
            result.placed += at - before;
        }
        depth += change;
        previous = Some(at);
    }
    result
}

#[cfg(windows)]
mod runtime {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    pub(crate) fn enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("VICTORY_MEMORY_AUDIT").is_some_and(|v| v == "1"))
    }

    #[derive(Clone, Copy, Default)]
    struct Targets {
        live: u64,
        bytes: u64,
        peak: u64,
        dropped: [u64; 4],
        dropped_bytes: [u64; 4],
        still_referenced: u64,
        max_retire_ms: u64,
    }

    static TARGETS: Mutex<[Targets; 2]> = Mutex::new(
        [Targets {
            live: 0,
            bytes: 0,
            peak: 0,
            dropped: [0; 4],
            dropped_bytes: [0; 4],
            still_referenced: 0,
            max_retire_ms: 0,
        }; 2],
    );

    pub(crate) struct TargetLifetime {
        born: u64,
        bytes: u64,
        depth: bool,
        released: AtomicU64,
    }

    impl TargetLifetime {
        pub(crate) fn new(bytes: u64, flags: u32) -> Option<Self> {
            if flags & 3 == 0 || !enabled() {
                return None;
            }
            let depth = flags & 2 != 0;
            let mut groups = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
            let targets = &mut groups[usize::from(depth)];
            targets.live += 1;
            targets.bytes += bytes;
            targets.peak = targets.peak.max(targets.bytes);
            Some(Self {
                born: crate::host::coarse_ms(),
                bytes,
                depth,
                released: AtomicU64::new(0),
            })
        }

        pub(crate) fn title_released(&self) {
            self.released
                .store(crate::host::coarse_ms().max(1), Relaxed);
        }

        pub(crate) fn owner_dropped(self, texture: &ID3D12Resource) {
            let now = crate::host::coarse_ms();
            let bucket = [1_000, 10_000, 60_000]
                .partition_point(|&limit| limit <= now.saturating_sub(self.born));
            let other_refs = crate::host::references(texture) > 1;
            let mut groups = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
            let targets = &mut groups[usize::from(self.depth)];
            targets.live -= 1;
            targets.bytes -= self.bytes;
            targets.dropped[bucket] += 1;
            targets.dropped_bytes[bucket] += self.bytes;
            targets.still_referenced += u64::from(other_refs);
            let released = self.released.into_inner();
            if released != 0 {
                targets.max_retire_ms = targets.max_retire_ms.max(now.saturating_sub(released));
            }
        }
    }

    fn report() {
        let shadow = crate::shadow::audit_spans();
        let raw = crate::memory::audit_spans();
        let [shadow, raw] = crate::inplace::physical_backings([&shadow, &raw]);
        let copies = super::coverage([&shadow, &raw]);
        tracing::info!(
            shadow_mapped_bytes = copies.mapped[0],
            raw_mapped_bytes = copies.mapped[1],
            shadow_repeated_bytes = copies.repeated[0],
            raw_repeated_bytes = copies.repeated[1],
            shadow_raw_shared_bytes = copies.shared,
            shadow_raw_same_buffer_bytes = copies.shared_same_buffer,
            gpu_placed_bytes = copies.placed,
            "XMem physical backing of live GPU copies"
        );

        let targets = *TARGETS.lock().unwrap_or_else(|e| e.into_inner());
        for (target, sample) in ["colour", "depth"].into_iter().zip(targets) {
            tracing::info!(
                target,
                live = sample.live,
                live_payload_bytes = sample.bytes,
                peak_payload_bytes = sample.peak,
                owner_drops = ?sample.dropped,
                dropped_payload_bytes = ?sample.dropped_bytes,
                drops_with_other_refs = sample.still_referenced,
                max_retire_ms = sample.max_retire_ms,
                "render target lifetimes (under 1 s, under 10 s, under 60 s, 60 s or more)"
            );
        }
    }

    /// Called by the submission sweep. Take the snapshots off that thread.
    pub(crate) fn tick() {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        static BUSY: AtomicBool = AtomicBool::new(false);
        if !enabled() {
            return;
        }
        let now = crate::host::coarse_ms();
        if now < NEXT.load(Relaxed) || BUSY.swap(true, Relaxed) {
            return;
        }
        NEXT.store(now.saturating_add(10_000), Relaxed);
        if std::thread::Builder::new()
            .name("victory-memory-audit".into())
            .spawn(|| {
                report();
                BUSY.store(false, Relaxed);
            })
            .is_err()
        {
            BUSY.store(false, Relaxed);
        }
    }
}

#[cfg(windows)]
pub(crate) use runtime::{TargetLifetime, enabled, tick};

#[cfg(test)]
mod tests {
    use super::*;

    const K64: u64 = 64 << 10;

    /// A backing of `bytes` source bytes at `offset`, placed at `placed_at`
    /// in the buffer whose GPU address is `buffer`.
    fn backing(generation: u64, offset: u64, bytes: u64, buffer: u64, placed_at: u64) -> Backing {
        Backing {
            generation,
            offset,
            bytes,
            buffer,
            placed_at,
        }
    }

    #[test]
    fn backing_resolution_excludes_holes_and_clips_to_the_live_section() {
        let views = BTreeMap::from([
            (0x1000, (0x1000, 7, 0)),
            (0x3000, (0x1000, 8, 0)),
            (0x4000, (0x1000, 7, 0x1000)),
        ]);
        let span = Span {
            start: 0x1ff8,
            bytes: 0x2080,
            buffer: 0x9000,
            placed_at: 0x9000,
        };
        let found = resolve_backings(&[span], &views, |h| (h == 7).then_some((9, 0x1030)));
        assert_eq!(
            found,
            [
                Backing {
                    generation: 9,
                    offset: 0xff8,
                    bytes: 8,
                    buffer: 0x9000,
                    placed_at: 0x9000,
                },
                Backing {
                    generation: 9,
                    offset: 0x1000,
                    bytes: 0x30,
                    buffer: 0x9000,
                    placed_at: 0x9000 + 0x2008,
                },
            ]
        );
    }

    #[test]
    fn physical_overlap_counts_extra_copies_and_cross_directory_bytes_once() {
        let shadows = [
            backing(1, 0, 128, 0x1000, 0x1000),
            backing(1, 64, 128, 0x2000, 0x2000),
            backing(2, 0, 64, 0x3000, 0x3000),
        ];
        let raw = [
            backing(1, 96, 32, 0x4000, 0x4000),
            backing(1, 96, 32, 0x5000, 0x5000),
            backing(3, 0, 64, 0x6000, 0x6000),
        ];
        assert_eq!(
            coverage([&shadows, &raw]),
            Coverage {
                mapped: [320, 128],
                repeated: [64, 32],
                shared: 32,
                shared_same_buffer: 0,
                placed: 448,
            }
        );
    }

    #[test]
    fn touching_ranges_and_reused_handles_in_new_generations_do_not_overlap() {
        let old = backing(1, 0, 64, 0x1000, 0x1000);
        let next = backing(1, 64, 64, 0x2000, 0x2000);
        let reused = backing(2, 0, 64, 0x3000, 0x3000);
        assert_eq!(
            coverage([&[old], &[next, reused]]),
            Coverage {
                mapped: [64, 128],
                placed: 192,
                ..Coverage::default()
            }
        );
        assert_eq!(coverage([&[], &[]]), Coverage::default());
    }

    /// The raw-address directory numbered the same `Arc<Shadow>` the shadow
    /// census reports: one D3D12 buffer, one placement, however many paths
    /// name its bytes.
    #[test]
    fn one_buffer_named_by_both_paths_is_one_placement() {
        let whole = backing(1, 0, K64, 0xa000, 0xa000);
        assert_eq!(
            coverage([&[whole], &[whole]]),
            Coverage {
                mapped: [K64, K64],
                shared_same_buffer: K64,
                placed: K64,
                ..Coverage::default()
            }
        );
        // A page of a bigger shared buffer: the raw path names a sub-range
        // at its own offset in the same buffer.
        let buffer = backing(1, 0, 2 * K64, 0xa000, 0xa000);
        let page = backing(1, K64, K64, 0xa000, 0xa000 + K64);
        assert_eq!(
            coverage([&[buffer], &[page]]),
            Coverage {
                mapped: [2 * K64, K64],
                shared_same_buffer: K64,
                placed: 2 * K64,
                ..Coverage::default()
            }
        );
    }

    /// Two distinct buffers over the same source pages are a duplicate, even
    /// though the source ranges alone cannot tell that from a shared buffer.
    #[test]
    fn two_placements_over_one_page_are_a_duplicate() {
        let shadow = backing(1, 0, K64, 0x10_0000, 0x10_0000);
        let raw = backing(1, 0, K64, 0x20_0000, 0x20_0000);
        assert_eq!(
            coverage([&[shadow], &[raw]]),
            Coverage {
                mapped: [K64, K64],
                shared: K64,
                placed: 2 * K64,
                ..Coverage::default()
            }
        );
    }

    /// One arena holds many pages at different offsets: each page's bytes
    /// count once, a page named again adds nothing, and a page the shadow
    /// path also names through the same arena is not a duplicate.
    #[test]
    fn one_arena_at_different_offsets_counts_each_page_once() {
        let page = backing(1, 0, K64, 0xa000, 0xa000);
        let next = backing(1, K64, K64, 0xa000, 0xa000 + K64);
        assert_eq!(
            coverage([&[page], &[page, next, page]]),
            Coverage {
                mapped: [K64, 3 * K64],
                shared_same_buffer: K64,
                placed: 2 * K64,
                ..Coverage::default()
            }
        );
    }

    /// A remap: the same buffer's source pages are of a new generation, so
    /// the old and new backings never meet in the source census.
    #[test]
    fn a_remap_separates_generations_of_the_same_buffer() {
        let old = backing(1, 0, K64, 0xa000, 0xa000);
        let new = backing(2, 0, K64, 0xa000, 0xa000);
        assert_eq!(
            coverage([&[old], &[new]]),
            Coverage {
                mapped: [K64, K64],
                placed: K64,
                ..Coverage::default()
            }
        );
    }
}
