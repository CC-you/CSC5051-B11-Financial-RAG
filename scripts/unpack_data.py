#!/usr/bin/env python3
"""Unpack GitHub-friendly compressed data files under data/experiment/ and verify SHA-256."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "experiment"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack_single_gz(gz_path: Path, out_path: Path) -> None:
    print(f"Unpacking {gz_path.name} -> {out_path.name} ...")
    with gzip.open(gz_path, "rb") as f_in, out_path.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=1024 * 1024)


def unpack_split_gz(prefix: str, out_path: Path) -> None:
    parts = sorted(DATA_DIR.glob(f"{prefix}.part*"))
    if not parts:
        raise FileNotFoundError(f"No split parts found matching {prefix}.part* in {DATA_DIR}")
    tmp_gz = DATA_DIR / f".{prefix}.tmp"
    try:
        print(f"Reassembling {len(parts)} parts -> {out_path.name} ...")
        with tmp_gz.open("wb") as merged:
            for part in parts:
                with part.open("rb") as f_part:
                    shutil.copyfileobj(f_part, merged, length=1024 * 1024)
        unpack_single_gz(tmp_gz, out_path)
    finally:
        if tmp_gz.exists():
            tmp_gz.unlink()


def verify_manifest(files: list[str]) -> None:
    if not MANIFEST_PATH.exists():
        print("Warning: manifest.json not found; skipping hash check.")
        return
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_map = {}
    if isinstance(manifest.get("files"), dict):
        for k, v in manifest["files"].items():
            if isinstance(v, dict) and "sha256" in v:
                expected_map[Path(k).name] = v["sha256"]
            elif isinstance(v, str):
                expected_map[Path(k).name] = v
    for name in files:
        path = DATA_DIR / name
        actual = sha256_file(path)
        expected = expected_map.get(name)
        if expected:
            if actual != expected:
                raise RuntimeError(f"SHA-256 mismatch for {name}: got {actual}, expected {expected}")
            print(f"[OK] {name} SHA-256 verified: {actual}")
        else:
            print(f"[INFO] {name} SHA-256: {actual}")


def main() -> None:
    sft_out = DATA_DIR / "sft.jsonl"
    rag_out = DATA_DIR / "rag_corpus.jsonl"

    if not sft_out.exists():
        unpack_single_gz(DATA_DIR / "sft.jsonl.gz", sft_out)
    else:
        print(f"[SKIP] {sft_out.name} already exists.")

    if not rag_out.exists():
        unpack_split_gz("rag_corpus.jsonl.gz", rag_out)
    else:
        print(f"[SKIP] {rag_out.name} already exists.")

    verify_manifest(["sft.jsonl", "rag_corpus.jsonl"])
    print("Done. You can now run: python -m finance_llm.verify")


if __name__ == "__main__":
    main()
