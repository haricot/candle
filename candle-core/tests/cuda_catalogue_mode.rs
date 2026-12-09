//! Explicit process-level qualification for the catalogue feature.
//! Invoke the ignored missing-provider test with all catalogue env vars unset
//! and without CANDLE_CUDA_KERNEL_CATALOG_EMBED_DIR at build time.
#![cfg(feature = "cuda-kernel-catalog")]

use candle_core::Device;

#[cfg(not(candle_cuda_catalogue_embedded))]
#[test]
#[ignore = "requires a build without embedded catalogue and no filesystem provider"]
fn catalogue_missing_provider_is_error() {
    match Device::new_cuda(0) {
        Ok(_) => panic!("decoupled catalogue mode must not create a static-only device"),
        Err(e) => assert!(
            e.to_string()
                .contains("cuda-kernel-catalog requires CANDLE_CUDA_KERNEL_CATALOG_DIR"),
            "unexpected CUDA device failure: {e}"
        ),
    }
}

#[test]
#[ignore = "requires selected verified native catalogue"]
fn catalogue_selected_provider() -> candle_core::Result<()> {
    let gpu = Device::new_cuda(0)?;
    let dev = gpu.as_cuda_device()?;
    assert!(
        dev.cuda_kernel_catalogue_enabled(),
        "native catalogue not selected"
    );
    Ok(())
}

#[test]
fn catalogue_builtin_ptx_omitted() {
    use candle_core::cuda_backend::kernels;
    assert!(
        !kernels::BUILTIN_PTX_ENABLED,
        "catalogue build must omit the traditional producer"
    );
    let modules = [
        kernels::AFFINE,
        kernels::BINARY,
        kernels::CAST,
        kernels::CONV,
        kernels::FILL,
        kernels::INDEXING,
        kernels::QUANTIZED,
        kernels::REDUCE,
        kernels::SORT,
        kernels::TERNARY,
        kernels::UNARY,
        kernels::MOE_ALIGN,
        kernels::MOE_WMMA,
        kernels::MOE_WMMA_GGUF,
    ];
    assert_eq!(modules.len(), kernels::ALL_IDS.len());
    for (index, module) in modules.iter().enumerate() {
        assert_eq!(module.index(), index);
        assert!(
            module.static_ptx().is_none(),
            "static PTX remains at index {index}"
        );
    }
}

#[test]
fn catalogue_static_ffi_omitted() {
    use candle_core::cuda_backend::kernels;
    assert!(
        !kernels::STATIC_FFI_ENABLED,
        "static FFI producer unexpectedly enabled"
    );
    assert!(!kernels::BUILTIN_PTX_ENABLED);
}

#[test]
#[ignore = "requires a selected native catalogue"]
fn catalogue_device_sample() -> candle_core::Result<()> {
    #[cfg(candle_cuda_catalogue_embedded)]
    assert!(std::env::var_os("CANDLE_CUDA_KERNEL_CATALOG_DIR").is_none());
    let started = std::time::Instant::now();
    let gpu = Device::new_cuda(0)?;
    println!(
        "CUDA_CATALOGUE_DEVICE_INIT_US={}",
        started.elapsed().as_micros()
    );
    assert!(gpu.as_cuda_device()?.cuda_kernel_catalogue_enabled());
    let started = std::time::Instant::now();
    let x = candle_core::Tensor::from_vec(vec![1f32, 2., 3., 4.], (2, 2), &gpu)?;
    assert_eq!(
        x.affine(2., 1.)?.flatten_all()?.to_vec1::<f32>()?,
        vec![3., 5., 7., 9.]
    );
    println!(
        "CUDA_CATALOGUE_FIRST_OPERATION_US={}",
        started.elapsed().as_micros()
    );
    Ok(())
}

#[cfg(candle_cuda_catalogue_embedded)]
#[test]
#[ignore = "run in a process with CANDLE_CUDA_KERNEL_CATALOG_DIR set"]
fn embedded_rejects_directory_override() {
    assert!(std::env::var_os("CANDLE_CUDA_KERNEL_CATALOG_DIR").is_some());
    match Device::new_cuda(0) {
        Ok(_) => panic!("runtime directory override admitted"),
        Err(e) => assert!(
            e.to_string()
                .contains("sealed CUDA catalogue forbids CANDLE_CUDA_KERNEL_CATALOG_DIR"),
            "{e}"
        ),
    }
}
