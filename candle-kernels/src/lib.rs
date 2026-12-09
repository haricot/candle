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
}

pub const ALL_IDS: [Id; 12] = [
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
    /// Catalogue consumers should resolve the module identifier via the CUDA catalogue.
    pub fn ptx(&self) -> &'static str {
        self.static_ptx()
            .expect("built-in PTX omitted in CUDA catalogue mode")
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

/// Build-time evidence: no static PTX payload is linked in the decoupled mode.
pub const BUILTIN_PTX_ENABLED: bool = cfg!(candle_builtin_ptx);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn builtin_ptx_inventory() {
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
        let expected = !cfg!(feature = "cuda-kernel-catalog");
        assert_eq!(BUILTIN_PTX_ENABLED, expected);
        assert_eq!(STATIC_FFI_ENABLED, expected);
        assert_eq!(MOE_ALIGN.index(), modules.len());
        assert_eq!(ALL_IDS.len(), modules.len() + 1);
        assert_eq!(
            MOE_ALIGN.static_ptx().is_some(),
            expected && cfg!(feature = "cutile")
        );
    }

    #[cfg(feature = "cutile")]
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
    fn moe_static_wmma_launchers_link() {
        // Keep both references live so the host linker resolves the CUDA
        // launchers without running them on CI.
        std::hint::black_box(ffi::moe_gemm_wmma as *const ());
        std::hint::black_box(ffi::moe_gemm_gguf_prefill as *const ());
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

/// Static CUDA host launchers are not linked in native catalogue mode.
pub const STATIC_FFI_ENABLED: bool = cfg!(candle_builtin_ptx);
#[cfg(candle_builtin_ptx)]
pub mod ffi;
#[cfg(candle_builtin_ptx)]
pub mod moe_selection;
