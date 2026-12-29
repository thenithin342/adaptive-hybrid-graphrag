"""Download public BEIR SciFact and HotpotQA dev_distractor into ignored data/."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

BEIR_SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
HOTPOTQA_DEV_URL = "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, target: Path) -> None:
    # Use OS certificate store when available (uv CPython on Windows may lack CA bundle).
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(target)


def prepare_datasets(data_dir: Path, *, include_beir: bool = True, include_hotpot: bool = True) -> dict[str, object]:
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {}

    if include_beir:
        zip_path = data_dir / "scifact.zip"
        scifact_dir = data_dir / "scifact"
        if not (scifact_dir / "corpus.jsonl").is_file():
            if not zip_path.is_file():
                print(f"Downloading BEIR SciFact from {BEIR_SCIFACT_URL}...")
                _download(BEIR_SCIFACT_URL, zip_path)
            print(f"Extracting {zip_path}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(data_dir)
        manifest["beir_scifact"] = {
            "url": BEIR_SCIFACT_URL,
            "corpus_sha256": _sha256_file(scifact_dir / "corpus.jsonl"),
            "queries_sha256": _sha256_file(scifact_dir / "queries.jsonl"),
            "qrels_test_sha256": _sha256_file(scifact_dir / "qrels" / "test.tsv"),
        }

    if include_hotpot:
        hp_path = data_dir / "hotpot_dev_distractor_v1.json"
        if not hp_path.is_file():
            print(f"Downloading HotpotQA dev_distractor from {HOTPOTQA_DEV_URL}...")
            _download(HOTPOTQA_DEV_URL, hp_path)
        manifest["hotpotqa_dev_distractor"] = {
            "url": HOTPOTQA_DEV_URL,
            "file_sha256": _sha256_file(hp_path),
            "bytes": hp_path.stat().st_size,
        }

    manifest_path = data_dir / "datasets_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved dataset manifest to {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BEIR SciFact and HotpotQA into data/.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--skip-beir", action="store_true")
    parser.add_argument("--skip-hotpot", action="store_true")
    args = parser.parse_args()
    prepare_datasets(
        args.data_dir,
        include_beir=not args.skip_beir,
        include_hotpot=not args.skip_hotpot,
    )


if __name__ == "__main__":
    main()
