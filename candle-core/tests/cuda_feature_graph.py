#!/usr/bin/env python3
"""Check CUDA selection with Cargo's actual resolved feature graph (no toolkit/GPU)."""

import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CARGO = os.environ.get("CARGO", "cargo")
CORE = "candle-core"
NN = "candle-nn"
KERNELS = "candle-kernels"
CATALOG = "candle-kernel-catalog"
REGISTRY = "dkr-kernel-registry"
TRADITIONAL_ONLY = {
    "cuda-dkr-hybrid-static",
    "cuda-legacy-bf16",
    "cuda-legacy-fp4",
    "cuda-legacy-fp8",
}
CANONICAL = "cuda-kernel-catalog"
COMPAT_CATALOG = "cuda-dkr-catalog"
WRAPPERS = ("candle-transformers", "candle-pyo3")


def resolved(package, feature=None):
    cmd = [
        CARGO,
        "tree",
        "--package",
        package,
        "--no-default-features",
        "--edges",
        "normal,build",
        "--prefix",
        "none",
        "--format",
        "{p}\t{f}",
    ]
    if os.environ.get("CARGO_NET_OFFLINE"):
        cmd.append("--offline")
    if feature:
        cmd.extend(["--features", feature])
    output = subprocess.check_output(cmd, cwd=ROOT, text=True)
    by_name = {}
    for line in output.splitlines():
        # Cargo's repeated-node marker is not a feature.
        match = re.match(r"^(\S+) v[^\t]+\t([^ ]*)", line)
        if match:
            name, features = match.groups()
            by_name.setdefault(name, set()).update(filter(None, features.split(",")))
    assert package in by_name, (cmd, output)
    return by_name


def expect(graph, package, *required):
    assert set(required) <= graph.get(package, set()), (package, required, graph.get(package))


def reject(graph, package, *forbidden):
    assert not (set(forbidden) & graph.get(package, set())), (package, forbidden, graph.get(package))


def classic(graph):
    expect(graph, CORE, "cuda")
    assert KERNELS in graph
    reject(graph, CORE, CANONICAL, COMPAT_CATALOG)
    reject(graph, KERNELS, CANONICAL, COMPAT_CATALOG)


def catalog(graph):
    expect(graph, CORE, "cuda", CANONICAL, COMPAT_CATALOG)
    expect(graph, KERNELS, CANONICAL, COMPAT_CATALOG)
    assert {CATALOG, REGISTRY} <= graph.keys()
    reject(graph, KERNELS, *TRADITIONAL_ONLY)


def main():
    for package in (CORE, NN, *WRAPPERS):
        cpu = resolved(package)
        reject(cpu, CORE, "cuda", CANONICAL)
        cuda_packages = {KERNELS, CATALOG, REGISTRY} & cpu.keys()
        assert not cuda_packages, (package, "CPU build pulled in CUDA dependencies", cuda_packages)
        classic(resolved(package, "cuda"))
        feature_graph = resolved(package, CANONICAL)
        catalog(feature_graph)
        expect(feature_graph, package, CANONICAL)
        if package != CORE:
            expect(feature_graph, NN, CANONICAL)

    # Typed-image loading alone must continue to coexist with the classic producer.
    typed = resolved(CORE, "cuda-dkr-typed-image")
    classic(typed)
    expect(typed, CORE, "cuda-dkr-typed-image")

    legacy = resolved(NN, "cuda-dkr-s31")
    expect(legacy, CORE, "cuda-dkr-s31", COMPAT_CATALOG)
    expect(legacy, KERNELS, COMPAT_CATALOG, *TRADITIONAL_ONLY)

    qualified = resolved(NN, "cuda-dkr-qualified-default")
    expect(qualified, CORE, "cuda-dkr-embedded", "cuda-dkr-qualified-default")
    expect(qualified, KERNELS, COMPAT_CATALOG, "cuda-dkr-embedded")
    reject(qualified, KERNELS, *TRADITIONAL_ONLY)
    print("Candle CUDA feature graph: CPU, classic, catalogue and legacy compatibility passed")


if __name__ == "__main__":
    main()
