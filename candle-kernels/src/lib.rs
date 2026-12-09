#[cfg(candle_builtin_ptx)]
mod ptx {
    include!(concat!(env!("OUT_DIR"), "/ptx.rs"));
}

#[cfg(all(feature = "cutile", candle_builtin_ptx))]
mod moe_align_ptx {
    include!(concat!(env!("OUT_DIR"), "/moe_align_ptx.rs"));
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Id {
    Affine,
    Binary,
    Cast,
    Conv,
    Fill,
    Indexing,
    Quantized,
    Reduce,
    Sort,
    Ternary,
    Unary,
    MoeAlign,
    MoeWmma,
    MoeWmmaGguf,
}

pub const ALL_IDS: [Id; 14] = [
    Id::Affine,
    Id::Binary,
    Id::Cast,
    Id::Conv,
    Id::Fill,
    Id::Indexing,
    Id::Quantized,
    Id::Reduce,
    Id::Sort,
    Id::Ternary,
    Id::Unary,
    Id::MoeAlign,
    Id::MoeWmma,
    Id::MoeWmmaGguf,
];

pub struct Module {
    index: usize,
    ptx: Option<&'static str>,
}

impl Module {
    pub fn index(&self) -> usize {
        self.index
    }

    /// Static payload, if this feature configuration built one.
    pub fn static_ptx(&self) -> Option<&'static str> {
        self.ptx
    }

    /// Compatibility accessor for callers using the static CUDA build.
    /// Catalogue consumers should resolve the module identifier via DKR.
    pub fn ptx(&self) -> &'static str {
        self.static_ptx()
            .expect("built-in PTX omitted in DKR catalogue mode")
    }
}

const fn module_index(id: Id) -> usize {
    let mut i = 0;
    while i < ALL_IDS.len() {
        if ALL_IDS[i] as u32 == id as u32 {
            return i;
        }
        i += 1;
    }
    panic!("id not found")
}

macro_rules! mdl {
    ($cst:ident, $id:ident) => {
        pub const $cst: Module = Module {
            index: module_index(Id::$id),
            #[cfg(candle_builtin_ptx)]
            ptx: Some(ptx::$cst),
            #[cfg(not(candle_builtin_ptx))]
            ptx: None,
        };
    };
}

mdl!(AFFINE, Affine);
mdl!(BINARY, Binary);
mdl!(CAST, Cast);
mdl!(CONV, Conv);
mdl!(FILL, Fill);
mdl!(INDEXING, Indexing);
mdl!(QUANTIZED, Quantized);
mdl!(REDUCE, Reduce);
mdl!(SORT, Sort);
mdl!(TERNARY, Ternary);
mdl!(UNARY, Unary);

/// cuTile route-alignment module; not part of the frozen SM61 catalogue.
pub const MOE_ALIGN: Module = Module {
    index: module_index(Id::MoeAlign),
    #[cfg(all(feature = "cutile", candle_builtin_ptx))]
    ptx: Some(moe_align_ptx::MOE_ALIGN),
    #[cfg(not(all(feature = "cutile", candle_builtin_ptx)))]
    ptx: None,
};

#[cfg(candle_moe_wmma)]
mod moe_wmma_ptx {
    include!(concat!(env!("OUT_DIR"), "/moe_wmma_ptx.rs"));
}

/// Dense WMMA PTX for the traditional producer, never built on Pascal.
pub const MOE_WMMA: Module = Module {
    index: module_index(Id::MoeWmma),
    #[cfg(candle_moe_wmma)]
    ptx: Some(moe_wmma_ptx::MOE_WMMA),
    #[cfg(not(candle_moe_wmma))]
    ptx: None,
};

#[cfg(candle_moe_wmma)]
mod moe_wmma_gguf_ptx {
    include!(concat!(env!("OUT_DIR"), "/moe_wmma_gguf_ptx.rs"));
}
/// Modern WMMA GGUF prefill, distinct from the native Pascal DP4A catalogue.
pub const MOE_WMMA_GGUF: Module = Module {
    index: module_index(Id::MoeWmmaGguf),
    #[cfg(candle_moe_wmma)]
    ptx: Some(moe_wmma_gguf_ptx::MOE_WMMA_GGUF),
    #[cfg(not(candle_moe_wmma))]
    ptx: None,
};

/// Build-time evidence: no static PTX payload is linked in the decoupled mode.
pub const BUILTIN_PTX_ENABLED: bool = cfg!(candle_builtin_ptx);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dkr_builtin_ptx_inventory() {
        let modules = [
            AFFINE, BINARY, CAST, CONV, FILL, INDEXING, QUANTIZED, REDUCE, SORT, TERNARY, UNARY,
        ];
        for (index, module) in modules.iter().enumerate() {
            assert_eq!(module.index(), index);
            assert_eq!(module.static_ptx().is_some(), BUILTIN_PTX_ENABLED);
            if let Some(ptx) = module.static_ptx() {
                assert!(!ptx.is_empty());
            }
        }
        let expected =
            !cfg!(feature = "cuda-dkr-catalog") || cfg!(feature = "cuda-dkr-hybrid-static");
        assert_eq!(BUILTIN_PTX_ENABLED, expected);
        assert_eq!(STATIC_FFI_ENABLED, expected);
        assert_eq!(MOE_ALIGN.index(), modules.len());
        assert_eq!(MOE_WMMA.index(), modules.len() + 1);
        assert_eq!(ALL_IDS.len(), modules.len() + 3);
        assert_eq!(MOE_WMMA.static_ptx().is_some(), cfg!(candle_moe_wmma));
        assert_eq!(
            MOE_ALIGN.static_ptx().is_some(),
            expected && cfg!(feature = "cutile")
        );
    }

    #[cfg(any(feature = "cutile", candle_moe_wmma))]
    fn widths(ptx: &str, name: &str) -> Vec<u32> {
        let signature = ptx.split_once(&format!(".entry {name}(")).unwrap().1;
        let (params, _) = signature.split_once(')').unwrap();
        params
            .split(',')
            .map(|p| {
                let mut words = p.split_whitespace();
                assert_eq!(words.next(), Some(".param"));
                match words.next().unwrap() {
                    ".u64" | ".b64" => 64,
                    ".u32" | ".b32" => 32,
                    other => panic!("unexpected PTX parameter type: {other}"),
                }
            })
            .collect()
    }

    #[cfg(candle_moe_wmma)]
    #[test]
    fn moe_dense_wmma_ptx_entry_widths_and_target() {
        let ptx = MOE_WMMA.ptx();
        let launch = [64, 64, 64, 64, 64, 64, 32, 32, 32, 32, 32];
        assert_eq!(widths(ptx, "candle_wmma_decode_count"), [64, 64, 32, 32]);
        assert_eq!(widths(ptx, "candle_wmma_decode_scan"), [64, 64, 32]);
        assert_eq!(widths(ptx, "candle_wmma_scan_tiles"), [64, 64, 64, 32]);
        assert_eq!(widths(ptx, "candle_wmma_add_tiles"), [64, 64, 32]);
        assert_eq!(widths(ptx, "candle_wmma_decode_f16"), launch);
        assert_eq!(widths(ptx, "candle_wmma_prefill_f16"), launch);
        let cc: u32 = env!("CANDLE_CUDA_COMPUTE_CAP").parse().unwrap();
        assert_eq!(
            ptx.lines()
                .filter(|line| line.starts_with(".target "))
                .count(),
            1
        );
        assert!(ptx.contains(&format!(".target sm_{cc}")));
        if cc >= 80 {
            assert_eq!(widths(ptx, "candle_wmma_decode_bf16"), launch);
            assert_eq!(widths(ptx, "candle_wmma_prefill_bf16"), launch);
        } else {
            assert!(!ptx.contains(".entry candle_wmma_decode_bf16("));
            assert!(!ptx.contains(".entry candle_wmma_prefill_bf16("));
        }
    }

    #[cfg(candle_moe_wmma)]
    #[test]
    fn moe_gguf_wmma_entry_abi() {
        let ptx = MOE_WMMA_GGUF.ptx();
        let has_bf16 = env!("CANDLE_CUDA_COMPUTE_CAP").parse::<u32>().unwrap() >= 80;
        for codec in ["q8_0", "q4_k", "q2_k", "q3_k", "q5_k", "q6_k"] {
            for (ty, present) in [("f16", true), ("bf16", has_bf16)] {
                let name = format!("candle_gguf_wmma_{codec}_{ty}");
                if present {
                    assert_eq!(
                        widths(ptx, &name),
                        [64, 64, 64, 64, 64, 64, 32, 32, 32, 32, 32]
                    );
                } else {
                    assert!(!ptx.contains(&name));
                }
            }
        }
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn moe_alignment_ptx_entry_parameter_widths() {
        let ptx = MOE_ALIGN.ptx();
        assert_eq!(
            widths(ptx, "candle_moe_align_block_size"),
            [64, 64, 64, 64, 32, 32, 32, 32, 64, 64, 32]
        );
        assert_eq!(
            widths(ptx, "candle_moe_align_scatter"),
            [64, 64, 64, 64, 32]
        );
    }
}

pub use candle_kernel_catalog as catalog;
pub use catalog::s31 as dkr_s31_contract;

/// Static CUDA host launchers are not linked in native catalogue mode.
pub const STATIC_FFI_ENABLED: bool = cfg!(candle_static_ffi);
#[cfg(candle_static_ffi)]
pub mod ffi;
#[cfg(candle_static_ffi)]
pub mod moe_selection;
