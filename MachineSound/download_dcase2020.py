#!/usr/bin/env python3
"""
Download DCASE 2020 Task 2 machine-sound anomaly datasets from Zenodo.

The default is intentionally the development set only. The full Task 2 release
is large, so use --sets development,additional,evaluation when needed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List
from urllib.request import Request, urlopen


ZENODO_RECORDS: Dict[str, str] = {
    "development": "3678171",
    "additional": "3727685",
    "evaluation": "3841772",
}


def _parse_csv_items(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _request(url: str):
    req = Request(url, headers={"User-Agent": "a2i2-isn-dcase-downloader/1.0"})
    return urlopen(req, timeout=60)


def fetch_record(record_id: str) -> dict:
    with _request(f"https://zenodo.org/api/records/{record_id}") as resp:
        return json.loads(resp.read().decode("utf-8"))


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


def selected_files(files: Iterable[dict], machines: List[str]) -> List[dict]:
    files = list(files)
    if not machines:
        return files
    wanted = {m.lower() for m in machines}
    return [f for f in files if any(m in f["key"].lower() for m in wanted)]


def main() -> int:
    p = argparse.ArgumentParser(description="Download DCASE 2020 Task 2 data from Zenodo.")
    p.add_argument("--root_dir", default="../data/machine_sound/raw")
    p.add_argument("--sets", default="development", help=f"Comma-separated: {','.join(ZENODO_RECORDS)}")
    p.add_argument("--machines", default="", help="Optional comma-separated filter, e.g. fan,pump,valve.")
    p.add_argument("--extract", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    root_dir = Path(args.root_dir)
    sets = _parse_csv_items(args.sets)
    machines = _parse_csv_items(args.machines)
    unknown = [s for s in sets if s not in ZENODO_RECORDS]
    if unknown:
        raise ValueError(f"Unknown sets {unknown}; valid: {', '.join(ZENODO_RECORDS)}")

    for set_name in sets:
        record = fetch_record(ZENODO_RECORDS[set_name])
        files = selected_files(record.get("files", []), machines)
        print(f"[info] {set_name}: {len(files)} files selected from Zenodo record {ZENODO_RECORDS[set_name]}")
        for item in files:
            key = item["key"]
            url = item["links"]["self"]
            out_path = root_dir / set_name / key
            if args.dry_run:
                print(f"{set_name}/{key}\t{url}")
                continue
            download_file(url, out_path, force=bool(args.force))
            if args.extract and out_path.suffix.lower() == ".zip":
                extract_zip(out_path, root_dir / set_name, force=bool(args.force))

    print(f"[done] files stored under {root_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
