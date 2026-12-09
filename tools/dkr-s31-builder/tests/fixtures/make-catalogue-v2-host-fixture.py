#!/usr/bin/env python3
"""Archive a V2 PTX-only catalogue with test stubs instead of kernel bodies.

Usage: python3 make-catalogue-v2-host-fixture.py INPUT_V2_DIRECTORY OUTPUT_B64
The result is a deterministic base64-encoded tar.gz. Never deploy or execute it.
"""
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile


def digest(b):
    return hashlib.sha256(b).hexdigest()


def make_stub(path, target):
    text = path.read_text(encoding="utf-8")
    entries = re.findall(r"^\s*(?:\.visible\s+|\.weak\s+)?\.entry\s+([^\s(]+)\s*\(([^)]*)\)", text, re.M)
    if not entries or len(entries) != len(set(name for name, _ in entries)):
        raise ValueError(f"{path}: incomplete or duplicate declaration inventory")
    version = re.search(r"^\.version\s+([0-9.]+)$", text, re.M)[1]
    result = [
        "// HOST-ONLY ADMISSION FIXTURE. Empty kernels; never deploy or execute.",
        f".version {version}", f".target sm_{target}", ".address_size 64",
    ]
    for name, params in entries:
        fields = []
        for i, declaration in enumerate(params.split(",")):
            if not declaration.strip():
                continue
            match = re.fullmatch(r"\s*(\.param\s+(?:\.align\s+\d+\s+)?\.\w+)\s+\S*?((?:\[\d+\])?)\s*", declaration)
            if not match:
                raise ValueError(f"{path}: unsupported declaration {declaration!r}")
            fields.append(f"  {' '.join(match[1].split())} p{i}{match[2]}")
        result.append(f".visible .entry {name}(\n" + ",\n".join(fields) + "\n) { ret; }")
    return ("\n".join(result) + "\n").encode()


def main():
    source, output = map(Path, sys.argv[1:])
    index = json.loads((source / "native-catalog.json").read_bytes())
    if (index["schema"], index["image_policy"]) != ("CANDLE-CUDA-KERNEL-CATALOG-V2", "ptx"):
        raise ValueError("expected a V2 PTX-only input catalogue")
    files = {}
    for family, metadata in index["families"].items():
        if not re.fullmatch(r"[a-z0-9_]+", family):
            raise ValueError(f"unsafe family: {family!r}")
        path = f"{family}/{family}.ptx"
        if digest((source / path).read_bytes()) != metadata["sha256"]:
            raise ValueError(f"input digest mismatch: {path}")
        stub = files[path] = make_stub(source / path, index["target_cc"])
        metadata["sha256"] = digest(stub)
    files["native-catalog.json"] = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode()
    archive = io.BytesIO()
    with gzip.GzipFile(fileobj=archive, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as tar:
            for name, data in sorted(files.items()):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
    output.write_bytes(base64.encodebytes(archive.getvalue()))


if __name__ == "__main__":
    main()
