use cudaforge::{detect_compute_cap, KernelBuilder, Result};
use std::env;
use std::path::PathBuf;

const CUTILE_FEATURE: &str = "CARGO_FEATURE_CUTILE";
const LEGACY_BF16_FEATURE: &str = "CARGO_FEATURE_CUDA_LEGACY_BF16";
const LEGACY_FP8_FEATURE: &str = "CARGO_FEATURE_CUDA_LEGACY_FP8";
const LEGACY_FP4_FEATURE: &str = "CARGO_FEATURE_CUDA_LEGACY_FP4";
const CATALOG_FEATURE: &str = "CARGO_FEATURE_CUDA_DKR_CATALOG";

const HYBRID_STATIC_FEATURE: &str = "CARGO_FEATURE_CUDA_DKR_HYBRID_STATIC";

fn builtin_ptx_enabled(catalog: bool, hybrid_static: bool) -> bool {
    !catalog || hybrid_static
}

fn main() -> Result<()> {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src");
    println!("cargo::rerun-if-changed=src/compatibility.cuh");
    println!("cargo::rerun-if-changed=src/cuda_utils.cuh");
    println!("cargo::rerun-if-changed=src/binary_op_macros.cuh");
    println!("cargo::rerun-if-env-changed=CUDA_COMPUTE_CAP");
    println!("cargo::rerun-if-env-changed={LEGACY_BF16_FEATURE}");
    println!("cargo::rerun-if-env-changed={LEGACY_FP8_FEATURE}");
    println!("cargo::rerun-if-env-changed={LEGACY_FP4_FEATURE}");
    println!("cargo::rerun-if-env-changed={CATALOG_FEATURE}");
    println!("cargo::rerun-if-env-changed={HYBRID_STATIC_FEATURE}");
    println!("cargo::rustc-check-cfg=cfg(candle_builtin_ptx)");
    let compile_ptx = builtin_ptx_enabled(
        env::var_os(CATALOG_FEATURE).is_some(),
        env::var_os(HYBRID_STATIC_FEATURE).is_some(),
    );

    const SEALED_INPUTS: [&str; 2] = ["DKR_EMBED_CUBIN_DIR", "DKR_EMBED_S55C_CUDAFORGE_DIR"];
    for name in SEALED_INPUTS {
        println!("cargo::rerun-if-env-changed={name}");
    }
    println!("cargo::rerun-if-env-changed=CARGO_FEATURE_CUDA_DKR_EMBEDDED");
    let sealed = env::var_os("CARGO_FEATURE_CUDA_DKR_EMBEDDED").is_some()
        || (env::var_os("CARGO_FEATURE_CUDA_KERNEL_CATALOG").is_some()
            && SEALED_INPUTS
                .into_iter()
                .any(|name| env::var_os(name).is_some()));
    if sealed && compile_ptx {
        panic!("sealed CUDA catalogue forbids built-in CUDA producer features");
    }
    println!("cargo:rustc-check-cfg=cfg(candle_static_ffi)");
    println!("cargo:rustc-check-cfg=cfg(candle_moe_wmma)");
    // The native consumer needs module identities only, not a CUDA
    // architecture probe, NVCC, a static archive or a cudart link directive.
    if !compile_ptx {
        if env::var_os(CUTILE_FEATURE).is_some() {
            panic!("this CUDA catalogue does not provide the cuTile MoE alignment module");
        }
        println!("cargo:warning=CANDLE_DKR_BUILTIN_PTX=disabled; compiled_ptx_modules=0");
        println!("cargo:warning=CANDLE_DKR_STATIC_FFI=disabled; compiled_static_units=0");
        println!("cargo:warning=CANDLE_DKR_CUDA_BUILD=skipped");
        return Ok(());
    }
    println!("cargo:rustc-cfg=candle_static_ffi");
    println!("cargo:warning=CANDLE_DKR_STATIC_FFI=enabled");

    let compute_cap = detect_compute_cap().map(|arch| arch.base()).unwrap_or(80);
    println!("cargo:rustc-env=CANDLE_CUDA_COMPUTE_CAP={compute_cap}");
    if compute_cap >= 70 {
        println!("cargo:rustc-cfg=candle_moe_wmma");
    }
    let legacy_bf16 = compute_cap < 80 && env::var_os(LEGACY_BF16_FEATURE).is_some();
    let legacy_fp8 = compute_cap < 89 && env::var_os(LEGACY_FP8_FEATURE).is_some();

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rustc-cfg=candle_builtin_ptx");
    println!("cargo:warning=CANDLE_DKR_BUILTIN_PTX=enabled");
    let ptx_path = out_dir.join("ptx.rs");
    let mut ptx_builder = KernelBuilder::new()
        .compute_cap(compute_cap)
        .source_dir("src")
        .exclude(&["moe_*.cu", "mmvq_gguf.cu", "mmq_*.cu"])
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3");

    if legacy_bf16 {
        ptx_builder = ptx_builder.arg("-DCANDLE_CUDA_BF16_FALLBACK=1");
    }
    if legacy_fp8 {
        ptx_builder = ptx_builder.arg("-DCANDLE_CUDA_LEGACY_FP8=1");
    }
    // Software NVFP4 is opt-in. MXFP4 remains on the standard GGUF path.
    if env::var_os(LEGACY_FP4_FEATURE).is_some() {
        ptx_builder = ptx_builder.arg("-DCANDLE_CUDA_LEGACY_FP4=1");
    }

    let bindings = ptx_builder.build_ptx()?;
    bindings.write(&ptx_path)?;

    // cuTile uses the original device kernels through the CUDA driver. Its
    // alignment launcher must not be added back to the static MoE archive.
    if env::var_os(CUTILE_FEATURE).is_some() {
        KernelBuilder::new()
            .compute_cap(compute_cap)
            .source_files(["src/moe/moe_align.cu"])
            .arg("--expt-relaxed-constexpr")
            .arg("-std=c++17")
            .arg("-O3")
            .build_ptx()?
            .write(out_dir.join("moe_align_ptx.rs"))?;
    }

    if compute_cap >= 70 {
        let mut wmma = KernelBuilder::new()
            .compute_cap(compute_cap)
            .source_files(["src/moe/moe_wmma.cu"])
            .watch(["src/moe/moe_utils.cuh"])
            .arg("--expt-relaxed-constexpr")
            .arg("-std=c++17")
            .arg("-O3")
            .arg("-DCANDLE_DENSE_WMMA_PTX");
        if compute_cap < 80 {
            wmma = wmma.arg("-DNO_BF16_KERNEL");
        }
        wmma.build_ptx()?.write(out_dir.join("moe_wmma_ptx.rs"))?;
        let mut gguf = KernelBuilder::new()
            .compute_cap(compute_cap)
            .source_files(["src/moe/moe_wmma_gguf.cu"])
            .watch(["src/moe/gguf.cuh"])
            .arg("--expt-relaxed-constexpr")
            .arg("-std=c++17")
            .arg("-O3")
            .arg("-DCANDLE_GGUF_WMMA_PTX");
        if compute_cap < 80 {
            gguf = gguf.arg("-DNO_BF16_KERNEL");
        }
        gguf.build_ptx()?
            .write(out_dir.join("moe_wmma_gguf_ptx.rs"))?;
    }

    // Static/hybrid compatibility only: native catalogue returned above.
    let mut moe_sources = vec![
        "src/moe/moe_gguf.cu",
        "src/moe/moe_simt_f16.cu",
        "src/moe/moe_wmma.cu",
        "src/moe/moe_wmma_gguf.cu",
        "src/mmvq_gguf.cu",
        "src/mmq_gguf/mmq_quantize.cu",
        "src/mmq_gguf/mmq_instance_q4_0.cu",
        "src/mmq_gguf/mmq_instance_q4_1.cu",
        "src/mmq_gguf/mmq_instance_q5_0.cu",
        "src/mmq_gguf/mmq_instance_q5_1.cu",
        "src/mmq_gguf/mmq_instance_q8_0.cu",
        "src/mmq_gguf/mmq_instance_q2_k.cu",
        "src/mmq_gguf/mmq_instance_q3_k.cu",
        "src/mmq_gguf/mmq_instance_q4_k.cu",
        "src/mmq_gguf/mmq_instance_q5_k.cu",
        "src/mmq_gguf/mmq_instance_q6_k.cu",
    ];

    // The previously GPU-validated pre-Volta policy omits static WMMA objects.
    if compute_cap < 70 {
        moe_sources.retain(|source| {
            !matches!(*source, "src/moe/moe_wmma.cu" | "src/moe/moe_wmma_gguf.cu")
        });
    }

    let mut moe_builder = KernelBuilder::new()
        .compute_cap(compute_cap)
        .source_files(moe_sources)
        .watch(["src/mmq_gguf/mmq_launch.cuh"])
        .arg("--expt-relaxed-constexpr")
        .arg("-std=c++17")
        .arg("-O3");

    if legacy_bf16 {
        moe_builder = moe_builder.arg("-DCANDLE_CUDA_BF16_FALLBACK=1");
    }

    // BF16 WMMA fragments require Ampere.
    if compute_cap < 80 {
        moe_builder = moe_builder.arg("-DNO_BF16_KERNEL");
    }

    let mut is_target_msvc = false;
    if let Ok(target) = std::env::var("TARGET") {
        if target.contains("msvc") {
            is_target_msvc = true;
            moe_builder = moe_builder.arg("-D_USE_MATH_DEFINES");
        }
    }

    if !is_target_msvc {
        moe_builder = moe_builder.arg("-Xcompiler").arg("-fPIC");
    }

    moe_builder.build_lib(out_dir.join("libmoe.a"))?;
    println!("cargo:rustc-link-search={}", out_dir.display());
    println!("cargo:rustc-link-lib=moe");
    println!("cargo:rustc-link-lib=dylib=cudart");
    if !is_target_msvc {
        println!("cargo:rustc-link-lib=stdc++");
    }
    Ok(())
}
