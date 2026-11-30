// victory.exe exports `D3D12SDKVersion` and `D3D12SDKPath` (src/agility.rs):
// Direct3D 12 reads them from the process's executable to load Microsoft's
// newer runtime from `D3D12\` beside it (Windows 10). An executable exports
// nothing by itself, so the linker is told to. `d3d12.dll` is delay-loaded:
// imported the usual way it loads before `main`, and would read the version
// before `agility::match_d3d12_core` has set it (Windows 11 without the
// folder would then be asked for a runtime it does not have).
fn main() {
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        println!("cargo:rustc-link-arg-bins=/DELAYLOAD:d3d12.dll");
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
