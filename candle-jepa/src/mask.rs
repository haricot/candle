//! Indices refer to the unmasked, row-major patch grid.
use candle_core::{Result, Tensor};

#[derive(Debug, Clone)]
pub struct PatchMask {
    batch: usize,
    count: usize,
    visible: Vec<u32>,
    targets: Vec<u32>,
}

impl PatchMask {
    /// Each row can have different locations. The two sets must be nonempty,
    /// disjoint and duplicate-free. Omitted positions are allowed.
    pub fn new(count: usize, visible: &[Vec<usize>], targets: &[Vec<usize>]) -> Result<Self> {
        let batch = visible.len();
        if batch == 0
            || targets.len() != batch
            || count < 2
            || batch
                .checked_mul(count)
                .is_none_or(|n| n > u32::MAX as usize)
        {
            candle_core::bail!("invalid grid or batch size")
        }
        let mut v = vec![];
        let mut t = vec![];
        for (i, (a, b)) in visible.iter().zip(targets).enumerate() {
            if a.is_empty()
                || b.is_empty()
                || a.len() != visible[0].len()
                || b.len() != targets[0].len()
            {
                candle_core::bail!("empty or ragged mask row {i}")
            }
            let mut seen = std::collections::HashSet::new();
            for (row, dst) in [(a, &mut v), (b, &mut t)] {
                for &j in row {
                    if j >= count || !seen.insert(j) {
                        candle_core::bail!("invalid, overlapping or repeated index {j} in row {i}")
                    }
                    dst.push((i * count + j) as u32);
                }
            }
        }
        Ok(Self {
            batch,
            count,
            visible: v,
            targets: t,
        })
    }

    /// Mask one or more rectangles shared by the batch. Tuples specify
    /// (top, left, height, width) in patches. All other positions are visible.
    pub fn rectangles(
        batch: usize,
        grid: usize,
        blocks: &[(usize, usize, usize, usize)],
    ) -> Result<Self> {
        let Some(count) = grid.checked_mul(grid) else {
            candle_core::bail!("grid overflow")
        };
        if batch == 0
            || count < 2
            || batch
                .checked_mul(count)
                .is_none_or(|n| n > u32::MAX as usize)
            || blocks.is_empty()
        {
            candle_core::bail!("invalid grid, batch or blocks")
        }
        let mut hidden = vec![false; count];
        for &(top, left, h, w) in blocks {
            if h == 0 || w == 0 || top >= grid || left >= grid || h > grid - top || w > grid - left
            {
                candle_core::bail!("rectangle outside the patch grid")
            }
            for y in top..top + h {
                for x in left..left + w {
                    if std::mem::replace(&mut hidden[y * grid + x], true) {
                        candle_core::bail!("overlapping rectangles")
                    }
                }
            }
        }
        let (t, v): (Vec<_>, Vec<_>) = (0..count).partition(|&i| hidden[i]);
        Self::new(count, &vec![v; batch], &vec![t; batch])
    }

    pub fn batch(&self) -> usize {
        self.batch
    }
    pub fn visible_count(&self) -> usize {
        self.visible.len() / self.batch
    }
    pub fn target_count(&self) -> usize {
        self.targets.len() / self.batch
    }
    pub fn visible(&self, x: &Tensor) -> Result<Tensor> {
        self.select(x, &self.visible)
    }
    pub fn targets(&self, x: &Tensor) -> Result<Tensor> {
        self.select(x, &self.targets)
    }
    fn select(&self, x: &Tensor, ids: &[u32]) -> Result<Tensor> {
        let (b, n, d) = x.dims3()?;
        if (b, n) != (self.batch, self.count) {
            candle_core::bail!("mask does not match input shape")
        }
        let idx = Tensor::from_slice(ids, ids.len(), x.device())?;
        x.contiguous()?
            .reshape((b * n, d))?
            .index_select(&idx, 0)?
            .reshape((b, ids.len() / b, d))
    }
}
