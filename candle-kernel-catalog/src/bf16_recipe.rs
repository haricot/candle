//! BF16 host dispatch contract, independent of tensor storage and CUDA APIs.
//! A provider may expose native GEMM or exact widening casts and SGEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bf16MatmulRoute {
    Native,
    WidenF32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16Recipe<S = &'static str> {
    pub matmul: Bf16MatmulRoute,
    pub cast_to_f32: S,
    pub cast_from_f32: S,
}

impl<S: AsRef<str>> Bf16Recipe<S> {
    pub fn borrowed(&self) -> Bf16Recipe<&str> {
        Bf16Recipe {
            matmul: self.matmul,
            cast_to_f32: self.cast_to_f32.as_ref(),
            cast_from_f32: self.cast_from_f32.as_ref(),
        }
    }
}

#[cfg(test)]
const BF16_FIXTURE: Bf16Recipe = Bf16Recipe {
    matmul: Bf16MatmulRoute::WidenF32,
    cast_to_f32: "cast_bf16_f32",
    cast_from_f32: "cast_f32_bf16",
};

impl<'a> Bf16Recipe<&'a str> {
    pub fn route_id(self) -> &'static str {
        match self.matmul {
            Bf16MatmulRoute::Native => "cublas-native-bf16",
            Bf16MatmulRoute::WidenF32 => "cublas-sgemm-f32-round-bf16",
        }
    }

    pub fn cast_symbols(self) -> [&'a str; 2] {
        [self.cast_to_f32, self.cast_from_f32]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalogue_bf16_recipe_preserves_widening_and_cast_abi() {
        assert_eq!(BF16_FIXTURE.matmul, Bf16MatmulRoute::WidenF32);
        assert_eq!(BF16_FIXTURE.route_id(), "cublas-sgemm-f32-round-bf16");
        assert_eq!(
            BF16_FIXTURE.cast_symbols(),
            ["cast_bf16_f32", "cast_f32_bf16"]
        );
    }
}
