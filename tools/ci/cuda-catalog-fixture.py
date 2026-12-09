"""Generate declaration-only PTX for the catalogue admission test, not for execution."""

import hashlib
import json
from pathlib import Path
import sys

CODECS = "q4_0 q4_1 q5_0 q5_1 q8_0 q2_k q3_k q4_k q5_k q6_k".split()
MOE_CODECS = "q8_0 q4_k q2_k q3_k q5_k q6_k".split()


def write_fixture(root, cc):
    images, symbols = {}, {}

    def entry(family, name, args="", *, key=None):
        params = ", ".join(
            f".param .{'u64' if width == 'p' else 'u32'} a{i}"
            for i, width in enumerate(args)
        )
        images.setdefault(family, []).append(f".visible .entry {name}({params}) {{ ret; }}")
        if key is not None:
            symbols.setdefault(family, {})[key] = name
        return name

    def quant_entries(prefix, specs):
        return {key: entry("quantized", f"{prefix}_{key}", args) for key, args in specs.items()}

    fp8 = quant_entries("fp8", dict(
        simt_gemv="ppppiiiii", simt_prefill="ppppiiiii",
        dp4a_gemv="pppppiiii", dp4a_prefill="pppppiiii", quantize="pppiii",
    ))
    fp8.update(prefill_tokens=2, rows_per_block=1, threads=32, k_alignment=128, groups=[32, 64, 128])
    fp4 = quant_entries("fp4", dict(
        scalar="ppippiii", cast="ppi", quantize="ppii", reference="ppippiiiii",
        tiled="ppippiiiii", mx_mat="pppiiiii", mx_moe="ppppiiiiii",
    ))
    fp4.update(
        mx_vec=[entry("quantized", f"fp4_vec_{i}", "pppiiii") for i in range(8)],
        auto_cc=cc, min_dp4a_cc=cc, auto_min_n=32, auto_min_k=32, auto_min_batch=2,
        scalar_threads=32, cast_threads=32, quant_threads=32, warp=32,
        matrix_warps=1, tile_n=4, tile_m=4,
    )
    bf16 = dict(matmul="cublas-native-bf16",
                cast_to_f32=entry("cast", "to_f32", "ppppp"),
                cast_from_f32=entry("cast", "from_f32", "ppppp"))
    routed = dict(
        max_batch=1, quant_threads=32, warp=32, small_warps=1, large_warps=1,
        small_batch=1, row_padding=32, q8_block=32, q8_bytes=36, max_experts=8,
        simt_threads=32, simt_tile_n=4, simt_shared=128, gguf_tile_n=4,
        gguf_shared_base=128, gguf_shared_limit=1024, mmvq_family="mmvq_gguf",
        simt_family="moe_simt_f16", gguf_family="moe_gguf", simt_input="f16",
        gguf_input="f32", gguf_abi="moe-gguf-warp-tail-v1",
    )
    mmq = dict(
        row_tile=32, quant_padding=32, warp=32, max_shared_bytes=1024,
        grid_x_limit=65535, batch_limit=65535, quant_block=[32, 1, 1],
        matrix_block=[32, 1, 1], codecs={},
    )
    for dtype in ("bf16", "f16", "f32"):
        entry("mmvq_gguf", f"mmvq_gguf_quantize_q8_1_{dtype}", "ppii")
        for codec in CODECS:
            entry("mmvq_gguf", f"mmvq_gguf_{codec}_{dtype}_plain_cuda1", "pppiiii")
    for codec in CODECS:
        mmq["codecs"][codec] = {"tiles": [{"width": 32, "shared_bytes": 128}]}
        for checked in range(2):
            entry(f"mmq_instance_{codec}", f"mmq_{checked}", "p" * 6 + "i" * 17, key=f"32:{checked}")
    for key in ("D4", "DS4", "D2S6"):
        entry("mmq_quantize", f"quantize_{key}", "ppppppppii", key=key)
    for key, args in (("count", "ppi"), ("scan", "ppi"), ("gemm", "ppppppiiiii")):
        entry("moe_simt_f16", key, args, key=key)
    # This name is the wire ABI marker, not a selectable architecture.
    entry("moe_gguf", "candle_dkr_moe_gguf_warp_tail_v1")
    entry("moe_gguf", "quantize", "ppii", key="quantize")
    for codec in MOE_CODECS:
        entry("moe_gguf", codec, "ppppppiiiiii", key=codec)
    entry("unary", "fixture")
    families = {}
    for family, declarations in images.items():
        path = root / family
        path.mkdir()
        data = (f".version 8.0\n.target sm_{cc}\n.address_size 64\n" + "\n".join(declarations) + "\n").encode()
        (path / f"{family}.ptx").write_bytes(data)
        families[family] = dict(sha256=hashlib.sha256(data).hexdigest())
        if family in symbols:
            families[family]["symbols"] = symbols[family]
    manifest = dict(schema="CANDLE-CUDA-KERNEL-CATALOG-V2", abi="candle.native.ptx.v1",
                    target_cc=cc, image_policy="ptx", families=families, mmq=mmq,
                    recipes=dict(fp8=fp8, fp4=fp4, bf16=bf16, routed=routed))
    (root / "native-catalog.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
    write_fixture(Path(sys.argv[1]), 80)
