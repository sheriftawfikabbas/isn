#!/usr/bin/env python3
"""
Download spacecraft/server telemetry anomaly datasets.

NASA SMAP/MSL is distributed via Kaggle in the Telemanom instructions. NAB is
available directly from GitHub and contains labeled server/cloud metric streams.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List
from urllib.request import Request, urlopen


SOURCES: Dict[str, str] = {
    "nab": "https://github.com/numenta/NAB/archive/refs/heads/master.zip",
}

KAGGLE_DATASETS: Dict[str, str] = {
    "nasa_smap_msl": "patrickfleith/nasa-anomaly-detection-dataset-smap-msl",
}


def _parse_csv_items(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _request(url: str):
    req = Request(url, headers={"User-Agent": "a2i2-isn-telemetry-downloader/1.0"})
    return urlopen(req, timeout=60)


def download_file(url: str, out_path: Path, force: bool = False) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        print(f"[skip] {out_path}")
        return
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    print(f"[download] {url} -> {out_path}")
    with _request(url) as resp, open(tmp_path, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 1024)
    tmp_path.replace(out_path)


def extract_zip(path: Path, out_dir: Path, force: bool = False) -> None:
    marker = out_dir / f".extracted_{path.stem}"
    if marker.exists() and not force:
        print(f"[skip extract] {path}")
        return
    print(f"[extract] {path} -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(out_dir)
    marker.write_text(str(path), encoding="utf-8")


def kaggle_download(dataset: str, out_dir: Path, unzip: bool) -> None:
    cmd = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-p",
        str(out_dir),
    ]
    if unzip:
        cmd.append("--unzip")
    print("[run] " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Download spacecraft/server telemetry datasets.")
    p.add_argument("--root_dir", default="../data/spacecraft_telemetry/raw")
    p.add_argument("--sources", default="nab", help=f"Comma-separated direct sources: {','.join(SOURCES)}")
    p.add_argument("--kaggle", default="nasa_smap_msl", help=f"Optional Kaggle dataset alias: {','.join(KAGGLE_DATASETS)}")
    p.add_argument("--extract", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    root_dir = Path(args.root_dir)
    if args.kaggle:
        if args.kaggle not in KAGGLE_DATASETS:
            raise ValueError(f"Unknown Kaggle alias {args.kaggle}; valid: {', '.join(KAGGLE_DATASETS)}")
        if args.dry_run:
            print(f"kaggle:{KAGGLE_DATASETS[args.kaggle]}")
        else:
            kaggle_download(KAGGLE_DATASETS[args.kaggle], root_dir / args.kaggle, unzip=bool(args.extract))

    for src in _parse_csv_items(args.sources):
        if src not in SOURCES:
            raise ValueError(f"Unknown source {src}; valid: {', '.join(SOURCES)}")
        url = SOURCES[src]
        out_path = root_dir / f"{src}.zip"
        if args.dry_run:
            print(f"{out_path}\t{url}")
            continue
        download_file(url, out_path, force=bool(args.force))
        if args.extract:
            extract_zip(out_path, root_dir / src, force=bool(args.force))

    print(f"[done] files stored under {root_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
