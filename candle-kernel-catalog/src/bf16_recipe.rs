//! BF16 host dispatch contract, independent of tensor storage and CUDA APIs.
//! The S3.1 package implements BF16 operations in software and uses exact
//! BF16 -> F32 casts, cuBLAS SGEMM and a single BF16 rounding for GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bf16MatmulRoute {
    Native,
    WidenF32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16Recipe {
    pub matmul: Bf16MatmulRoute,
    pub cast_to_f32: &'static str,
    pub cast_from_f32: &'static str,
}

pub const S31_BF16: Bf16Recipe = Bf16Recipe {
    matmul: Bf16MatmulRoute::WidenF32,
    cast_to_f32: "cast_bf16_f32",
    cast_from_f32: "cast_f32_bf16",
};

impl Bf16Recipe {
    pub fn route_id(self) -> &'static str {
        match self.matmul {
            Bf16MatmulRoute::Native => "cublas-native-bf16",
            Bf16MatmulRoute::WidenF32 => "cublas-sgemm-f32-round-bf16",
        }
    }

    pub fn cast_symbols(self) -> [&'static str; 2] {
        [self.cast_to_f32, self.cast_from_f32]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dkr_bf16_s31_recipe_preserves_widening_and_cast_abi() {
        assert_eq!(S31_BF16.matmul, Bf16MatmulRoute::WidenF32);
        assert_eq!(S31_BF16.route_id(), "cublas-sgemm-f32-round-bf16");
        assert_eq!(S31_BF16.cast_symbols(), ["cast_bf16_f32", "cast_f32_bf16"]);
    }
}
