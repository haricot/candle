//! Pure host-launch ABI for the F8E native package.
//! Shared by the catalogue producer, build verifier and generic executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Recipe<S = &'static str> {
    pub simt_gemv: S,
    pub simt_prefill: S,
    pub dp4a_gemv: S,
    pub dp4a_prefill: S,
    pub quantize: S,
    pub prefill_tokens: usize,
    pub rows_per_block: usize,
    pub threads: u32,
    pub k_alignment: usize,
    pub groups: [usize; 3],
}

impl<S: AsRef<str>> Fp8Recipe<S> {
    pub fn borrowed(&self) -> Fp8Recipe<&str> {
        Fp8Recipe {
            simt_gemv: self.simt_gemv.as_ref(),
            simt_prefill: self.simt_prefill.as_ref(),
            dp4a_gemv: self.dp4a_gemv.as_ref(),
            dp4a_prefill: self.dp4a_prefill.as_ref(),
            quantize: self.quantize.as_ref(),
            prefill_tokens: self.prefill_tokens,
            rows_per_block: self.rows_per_block,
            threads: self.threads,
            k_alignment: self.k_alignment,
            groups: self.groups,
        }
    }
}

#[cfg(test)]
const FP8_FIXTURE: Fp8Recipe = Fp8Recipe {
    simt_gemv: "fp8_sm61_w8a16_gemv",
    simt_prefill: "fp8_sm61_w8a16_prefill4",
    dp4a_gemv: "fp8_sm61_dp4a_gemv",
    dp4a_prefill: "fp8_sm61_dp4a_prefill4",
    quantize: "fp8_sm61_quant_x",
    prefill_tokens: 4,
    rows_per_block: 4,
    threads: 128,
    k_alignment: 128,
    groups: [32, 64, 128],
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Launch<'a> {
    pub symbol: &'a str,
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
}

impl<'a> Fp8Recipe<&'a str> {
    pub fn symbols(self) -> [&'a str; 5] {
        [
            self.simt_gemv,
            self.simt_prefill,
            self.dp4a_gemv,
            self.dp4a_prefill,
            self.quantize,
        ]
    }

    pub fn matrix_symbol(self, dp4a: bool, tokens: usize) -> (&'a str, usize) {
        match (dp4a, tokens >= self.prefill_tokens) {
            (false, false) => (self.simt_gemv, 1),
            (false, true) => (self.simt_prefill, self.prefill_tokens),
            (true, false) => (self.dp4a_gemv, 1),
            (true, true) => (self.dp4a_prefill, self.prefill_tokens),
        }
    }

    pub fn matrix(
        self,
        dp4a: bool,
        tokens: usize,
        rows: usize,
    ) -> Result<Fp8Launch<'a>, &'static str> {
        if tokens == 0 || tokens > 65535 || rows == 0 || rows > i32::MAX as usize {
            return Err("F8E matrix launch dimensions outside ABI");
        }
        let (symbol, tile) = self.matrix_symbol(dp4a, tokens);
        Ok(Fp8Launch {
            symbol,
            grid: (
                rows.div_ceil(self.rows_per_block) as u32,
                tokens.div_ceil(tile) as u32,
                1,
            ),
            block: (self.threads, 1, 1),
        })
    }

    pub fn activation(
        self,
        tokens: usize,
        k: usize,
        group: usize,
    ) -> Result<Fp8Launch<'a>, &'static str> {
        if tokens == 0
            || tokens > 65535
            || k == 0
            || !self.groups.contains(&group)
            || !k.is_multiple_of(group)
            || !k.is_multiple_of(self.k_alignment)
        {
            return Err("F8E activation launch dimensions outside ABI");
        }
        let elements = tokens
            .checked_mul(k)
            .filter(|&v| v <= i32::MAX as usize)
            .ok_or("F8E activation launch overflow")?;
        Ok(Fp8Launch {
            symbol: self.quantize,
            grid: ((elements / group) as u32, 1, 1),
            block: (self.threads, 1, 1),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalogue_fp8_recipe_legacy_geometry() {
        let r = FP8_FIXTURE;
        for tokens in [1, 2, 3, 4, 5, 8, 16, 127, 65535] {
            for rows in [1, 4, 5, 127, 4096] {
                for dp4a in [false, true] {
                    let plan = r.matrix(dp4a, tokens, rows).unwrap();
                    let expected = match (dp4a, tokens >= 4) {
                        (false, false) => "fp8_sm61_w8a16_gemv",
                        (false, true) => "fp8_sm61_w8a16_prefill4",
                        (true, false) => "fp8_sm61_dp4a_gemv",
                        (true, true) => "fp8_sm61_dp4a_prefill4",
                    };
                    assert_eq!(plan.symbol, expected);
                    assert_eq!(
                        plan.grid,
                        (
                            rows.div_ceil(4) as u32,
                            if tokens >= 4 {
                                tokens.div_ceil(4) as u32
                            } else {
                                tokens as u32
                            },
                            1
                        )
                    );
                    assert_eq!(plan.block, (128, 1, 1));
                }
            }
        }
        for group in [32, 64, 128] {
            let plan = r.activation(17, 1024, group).unwrap();
            assert_eq!(plan.grid, ((17 * 1024 / group) as u32, 1, 1));
            assert_eq!(plan.block, (128, 1, 1));
            assert_eq!(plan.symbol, "fp8_sm61_quant_x");
        }
        assert!(r.activation(1, 128, 0).is_err());
        assert!(r.activation(1, 129, 32).is_err());
        assert!(r.activation(65535, 131072, 128).is_err());
        assert!(r.matrix(false, 65536, 1).is_err());
        assert!(r.matrix(true, 1, 0).is_err());
    }
}
