//! Can the title's 32-bit graphics heap (185 MB, which the title asks for
//! below 4 GiB) be card memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`)?
//! That needs the driver's mapping where the title wants its heap, and that
//! mapping to take what `xmem` does to the heap (protection changes). This
//! makes such a buffer and prints where the mapping lies, what Windows says
//! of it, whether its protection can change, and the CPU's write and read
//! speed through it.
//!
//!     cargo run --release -p victory-gpu --example upload_heap_probe -- [MB, default 185] [vendor id in hex, default 10de]
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::*;
use windows_sys::Win32::System::Memory as mem;

fn main() -> windows::core::Result<()> {
    let mb = std::env::args().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(185);
    let vendor = std::env::args().nth(2).and_then(|v| u32::from_str_radix(&v, 16).ok()).unwrap_or(0x10de);
    // SAFETY: plain creation, queries, and accesses inside the mapping.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let mut adapter = None;
        for i in 0.. {
            let Ok(a) = factory.EnumAdapters1(i) else { break };
            let d = a.GetDesc1()?;
            if d.VendorId == vendor && adapter.is_none() {
                println!("adapter {i}: {}", String::from_utf16_lossy(&d.Description).trim_end_matches('\0'));
                adapter = Some(a);
            }
        }
        let mut device: Option<ID3D12Device> = None;
        match &adapter {
            Some(a) => D3D12CreateDevice(a, D3D_FEATURE_LEVEL_12_0, &mut device)?,
            None => D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?,
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
        let _ = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, (&raw mut options).cast(), size_of_val(&options) as u32);
        println!("GPU upload heaps supported: {}", options.GPUUploadHeapSupported.as_bool());
        if !options.GPUUploadHeapSupported.as_bool() {
            return Ok(());
        }
        let size = mb << 20;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        // Five buffers, as the title cuts its heap in five: where does each
        // mapping fall?
        let mut kept = Vec::new();
        for n in 0..5 {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() };
            let mut buffer: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)?;
            let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
            let mut data = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut data))?;
            let at = data as usize;
            let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            mem::VirtualQuery(data, &mut info, size_of_val(&info));
            println!(
                "buffer {n}: {mb} MB mapped at {at:#x} ({}), region {:#x}+{:#x} state {:#x} type {:#x} protect {:#x} (allocation base {:#x}, its protect {:#x})",
                if (at as u64) + size <= 1 << 32 { "below 4 GiB" } else { "ABOVE 4 GiB" },
                info.BaseAddress as usize,
                info.RegionSize,
                info.State,
                info.Type,
                info.Protect,
                info.AllocationBase as usize,
                info.AllocationProtect
            );
            kept.push((buffer, data.cast::<u8>()));
        }
        let (_, data) = kept[0];
        // Protection changes, as the title's heap gets.
        let mut old = 0u32;
        let ro = mem::VirtualProtect(data.cast(), 64 << 10, mem::PAGE_READONLY, &mut old);
        println!("VirtualProtect to read-only: {} (was {old:#x}) {}", ro != 0, if ro == 0 { std::io::Error::last_os_error().to_string() } else { String::new() });
        if ro != 0 {
            let back = mem::VirtualProtect(data.cast(), 64 << 10, old, &mut old);
            println!("VirtualProtect back: {}", back != 0);
        }
        let freed = mem::VirtualFree(data.cast(), 64 << 10, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
        println!("split as a placeholder (VirtualFree MEM_PRESERVE_PLACEHOLDER): {} {}", freed != 0, if freed == 0 { std::io::Error::last_os_error().to_string() } else { String::new() });
        // The CPU's speed through the mapping.
        let n = (16u64 << 20).min(size) as usize;
        let src = vec![0x5au8; n];
        let t = std::time::Instant::now();
        for _ in 0..8 {
            std::ptr::copy_nonoverlapping(src.as_ptr(), data, n);
        }
        let write = (8 * n) as f64 / t.elapsed().as_secs_f64() / 1e9;
        let mut back = vec![0u8; n];
        let t = std::time::Instant::now();
        std::ptr::copy_nonoverlapping(data, back.as_mut_ptr(), n);
        let read = n as f64 / t.elapsed().as_secs_f64() / 1e9;
        let t = std::time::Instant::now();
        let mut sum = 0u64;
        for i in (0..n).step_by(4096) {
            sum = sum.wrapping_add(u64::from(std::ptr::read_volatile(data.add(i))));
        }
        let per = t.elapsed().as_secs_f64() * 1e9 / (n / 4096) as f64;
        println!("CPU through the mapping: write {write:.1} GB/s, read {read:.2} GB/s, a scattered byte read {per:.0} ns ({sum})");
    }
    Ok(())
}
