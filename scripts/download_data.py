"""Download the SkillCorner open data needed by Read & Position.

* SkillCorner/opendata (GitHub, git-lfs): match sheets, events, phases, and tracking for the
  selected matches only (LFS objects are pulled per match).
* SkillCorner/opendata-bodypose (Hugging Face): full body pose for 1925299 and 1996435,
  verified against SkillCorner's MANIFEST.json.

Target: $READPOS_DATA_DIR (default ./data). Keep it outside OneDrive/Dropbox (~3.5 GB).
Nothing downloaded here may ever be committed.

    python scripts/download_data.py                  # all 20 matches + pose
    python scripts/download_data.py --matches 1925299 --no-pose
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

OPENDATA = "https://github.com/SkillCorner/opendata.git"
HF_BASE = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/main"
POSE_MATCHES = (1925299, 1996435)


def data_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return Path(os.environ.get("READPOS_DATA_DIR", root / "data")).expanduser()


def run(*cmd: str, cwd: Path | None = None, env: dict | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True, env=env)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_opendata(dest: Path, matches: list[str] | None) -> None:
    if shutil.which("git-lfs") is None and shutil.which("git") is not None:
        out = subprocess.run(["git", "lfs", "version"], capture_output=True)
        if out.returncode != 0:
            sys.exit("git-lfs is required: https://git-lfs.com")
    repo = dest / "opendata"
    env = os.environ | {"GIT_LFS_SKIP_SMUDGE": "1"}  # clone pointers only, pull what we need
    if not (repo / ".git").exists():
        run("git", "clone", "--depth", "1", OPENDATA, str(repo), env=env)
    else:
        run("git", "pull", "--ff-only", cwd=repo, env=env)
    include = ",".join(f"data/matches/{m}/*" for m in matches) if matches else "data/matches/*"
    run("git", "lfs", "pull", "--include", include, cwd=repo)


def fetch_pose(dest: Path, match_ids: list[int]) -> None:
    manifest = json.loads((dest / "opendata/data/bodypose/MANIFEST.json").read_text())
    (dest / "pose").mkdir(parents=True, exist_ok=True)
    for mid in match_ids:
        out = dest / "pose" / f"{mid}.jsonl.zip"
        expected = manifest["files"][f"raw/{mid}.jsonl.zip"]["sha256"]
        if out.exists() and sha256(out) == expected:
            print(f"pose {mid}: present and verified")
            continue
        print(f"pose {mid}: downloading (~620 MB)")
        urllib.request.urlretrieve(f"{HF_BASE}/raw/{mid}.jsonl.zip", out)
        if sha256(out) != expected:
            sys.exit(f"pose {mid}: checksum mismatch")
        print(f"pose {mid}: verified")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matches", nargs="*", help="match ids (default: all)")
    ap.add_argument("--no-pose", action="store_true", help="skip body pose")
    a = ap.parse_args()
    dest = data_dir()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Data dir: {dest}")
    fetch_opendata(dest, a.matches)
    if not a.no_pose:
        wanted = [m for m in POSE_MATCHES if not a.matches or str(m) in a.matches]
        fetch_pose(dest, wanted)
    print("Done.")


if __name__ == "__main__":
    main()
