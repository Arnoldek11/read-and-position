"""Data / cache / report locations.

`READPOS_DATA_DIR` points at the downloaded SkillCorner data (default `./data`). Keep it outside
cloud-synced folders: it is ~3.5 GB. Parsed tables are cached under `<data>/cache-readpos/`.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return Path(os.environ.get("READPOS_DATA_DIR", REPO_ROOT / "data")).expanduser()


def matches_dir() -> Path:
    return data_dir() / "opendata" / "data" / "matches"


def pose_zip_path(match_id: int) -> Path:
    return data_dir() / "pose" / f"{match_id}.jsonl.zip"


def cache_dir(match_id: int | None = None) -> Path:
    d = data_dir() / "cache-readpos"
    return d / str(match_id) if match_id is not None else d


def reports_dir() -> Path:
    return Path(os.environ.get("READPOS_REPORTS_DIR", REPO_ROOT / "reports")).expanduser()
