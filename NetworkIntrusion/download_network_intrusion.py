#!/usr/bin/env python3
"""
Download network-intrusion datasets when a public direct endpoint is available.

CIC-IDS2017 and TON_IoT are often distributed behind form, SharePoint, Kaggle,
or Hugging Face frontends. This script supports the current public CIC direct
CSV URL and also accepts explicit URLs for mirrors or access-controlled links.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlparse
from urllib.error import HTTPError
from urllib.request import Request, urlopen


KNOWN_URLS: Dict[str, str] = {
    "cicids2017_ml_csv": "http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/CIC-IDS-2017/CSVs/MachineLearningCSV.zip",
    "cicids2017_labelled_flows": "http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/CIC-IDS-2017/CSVs/GeneratedLabelledFlows.zip",
}

KAGGLE_DATASETS: Dict[str, str] = {
    "cicids2017": "dhoogla/cicids2017",
    "ton_iot_network": "arnobbhowmik/ton-iot-network-dataset",
}


def _parse_csv_items(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _request(url: str):
    req = Request(url, headers={"User-Agent": "a2i2-isn-network-downloader/1.0"})
    return urlopen(req, timeout=60)


def _filename_from_url(url: str, fallback: str) -> str:
    name = Path(urlparse(url).path).name
    return name or fallback


def download_url(url: str, out_path: Path, force: bool = False) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        print(f"[skip] {out_path}")
        return
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    print(f"[download] {url} -> {out_path}")
    with _request(url) as resp, open(tmp_path, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 1024)
    tmp_path.replace(out_path)


def _looks_like_zip(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) in {b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"}
    except FileNotFoundError:
        return False


def _preview_bytes(path: Path, n: int = 240) -> str:
    try:
        raw = path.read_bytes()[:n]
    except FileNotFoundError:
        return "<missing file>"
    return raw.decode("utf-8", errors="replace").replace("\n", "\\n")


def extract_zip(path: Path, out_dir: Path, force: bool = False) -> None:
    marker = out_dir / f".extracted_{path.stem}"
    if marker.exists() and not force:
        print(f"[skip extract] {path}")
        return
    if not _looks_like_zip(path):
        preview = _preview_bytes(path)
        raise RuntimeError(
            f"{path} is not a ZIP archive. The server likely returned an HTML "
            f"page, block page, or expired redirect instead of data. First bytes: {preview!r}. "
            "Retry with --force if the source has recovered, pass a working direct URL "
            "with --url, or use --kaggle cicids2017."
        )
    print(f"[extract] {path} -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(path) as zf:
            zf.extractall(out_dir)
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"{path} failed ZIP validation during extraction.") from exc
    marker.write_text(str(path), encoding="utf-8")


def _load_kaggle_credentials() -> tuple[str, str] | None:
    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if username and key:
        return username, key

    cred_path = Path.home() / ".kaggle" / "kaggle.json"
    if cred_path.exists():
        try:
            data = json.loads(cred_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Could not parse {cred_path}: {exc}") from exc
        username = str(data.get("username", "")).strip()
        key = str(data.get("key", "")).strip()
        if username and key:
            return username, key
    return None


def kaggle_api_download(dataset: str, out_dir: Path, unzip: bool, force: bool = False) -> bool:
    creds = _load_kaggle_credentials()
    if creds is None:
        return False

    username, key = creds
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{dataset.split('/')[-1]}.zip"
    if zip_path.exists() and not force:
        print(f"[skip] {zip_path}")
    else:
        token = base64.b64encode(f"{username}:{key}".encode("utf-8")).decode("ascii")
        url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset}"
        req = Request(url, headers={
            "Authorization": f"Basic {token}",
            "User-Agent": "a2i2-isn-network-downloader/1.0",
        })
        tmp_path = zip_path.with_suffix(zip_path.suffix + ".part")
        print(f"[download] kaggle:{dataset} -> {zip_path}")
        try:
            with urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as f:
                shutil.copyfileobj(resp, f, length=1024 * 1024)
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(
                f"Kaggle API download failed for {dataset}: HTTP {exc.code}. "
                f"Response: {body!r}"
            ) from exc
        tmp_path.replace(zip_path)

    if unzip:
        extract_zip(zip_path, out_dir / zip_path.stem, force=force)
    return True


def kaggle_download(dataset: str, out_dir: Path, unzip: bool, force: bool = False) -> None:
    if kaggle_api_download(dataset, out_dir, unzip=unzip, force=force):
        return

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
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Kaggle download failed. Install the Kaggle package in this environment "
            "or configure Kaggle API credentials via KAGGLE_USERNAME/KAGGLE_KEY or "
            "~/.kaggle/kaggle.json so this script can use the direct Kaggle API."
        ) from exc


def main() -> int:
    p = argparse.ArgumentParser(description="Download network intrusion datasets.")
    p.add_argument("--root_dir", default="../data/network_intrusion/raw")
    p.add_argument("--sources", default="cicids2017_ml_csv", help=f"Comma-separated known sources: {','.join(KNOWN_URLS)}")
    p.add_argument("--url", action="append", default=[], help="Additional direct ZIP/CSV URL. Can be repeated.")
    p.add_argument("--kaggle", default="", help=f"Optional Kaggle dataset alias: {','.join(KAGGLE_DATASETS)}")
    p.add_argument("--extract", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    root_dir = Path(args.root_dir)
    urls: List[str] = []
    for src in _parse_csv_items(args.sources):
        if src not in KNOWN_URLS:
            raise ValueError(f"Unknown source {src}; valid: {', '.join(KNOWN_URLS)}")
        urls.append(KNOWN_URLS[src])
    urls.extend(args.url)

    if args.kaggle:
        if args.kaggle not in KAGGLE_DATASETS:
            raise ValueError(f"Unknown Kaggle alias {args.kaggle}; valid: {', '.join(KAGGLE_DATASETS)}")
        if args.dry_run:
            print(f"kaggle:{KAGGLE_DATASETS[args.kaggle]}")
        else:
            kaggle_download(
                KAGGLE_DATASETS[args.kaggle],
                root_dir / args.kaggle,
                unzip=bool(args.extract),
                force=bool(args.force),
            )

    for idx, url in enumerate(urls):
        filename = _filename_from_url(url, f"network_intrusion_{idx}.dat")
        out_path = root_dir / filename
        if args.dry_run:
            print(f"{out_path}\t{url}")
            continue
        download_url(url, out_path, force=bool(args.force))
        if args.extract and out_path.suffix.lower() == ".zip":
            extract_zip(out_path, root_dir / out_path.stem, force=bool(args.force))

    print(f"[done] files stored under {root_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
