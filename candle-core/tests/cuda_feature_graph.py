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
CANONICAL = "cuda-kernel-catalog"
TELEMETRY = "cuda-kernel-telemetry"
RECORDER = "candle-kernel-telemetry"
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
    reject(graph, CORE, CANONICAL, TELEMETRY)
    assert RECORDER not in graph
    reject(graph, KERNELS, CANONICAL)


def catalog(graph):
    expect(graph, CORE, "cuda", CANONICAL)
    expect(graph, KERNELS, CANONICAL)
    assert CATALOG in graph


def main():
    for package in (CORE, NN, *WRAPPERS):
        cpu = resolved(package)
        reject(cpu, CORE, "cuda", CANONICAL, TELEMETRY)
        cuda_packages = {KERNELS, CATALOG, RECORDER} & cpu.keys()
        assert not cuda_packages, (package, "CPU build pulled in CUDA dependencies", cuda_packages)
        classic(resolved(package, "cuda"))
        feature_graph = resolved(package, CANONICAL)
        catalog(feature_graph)
        assert RECORDER not in feature_graph, (package, "catalogue build pulled in telemetry")
        standalone = resolved(package, TELEMETRY)
        expect(standalone, CORE, "cuda", TELEMETRY)
        reject(standalone, CORE, CANONICAL)
        assert RECORDER in standalone
        combined = resolved(package, f"{CANONICAL},{TELEMETRY}")
        catalog(combined)
        expect(combined, CORE, TELEMETRY)
        expect(combined, CATALOG, "telemetry")
        assert RECORDER in combined
        expect(feature_graph, package, CANONICAL)
        if package != CORE:
            expect(feature_graph, NN, CANONICAL)

    import json
    manifest = json.loads(subprocess.check_output(
        [CARGO, "metadata", "--offline", "--no-deps", "--format-version", "1"],
        cwd=ROOT, text=True,
    ))
    for pkg in manifest["packages"]:
        retired = [f for f in pkg["features"] if f.startswith(("cuda-dkr-", "cuda-legacy-"))]
        assert not retired, (pkg["name"], retired)

    print("Candle CUDA feature graph: CPU, classic, catalogue and opt-in telemetry passed")


if __name__ == "__main__":
    main()
