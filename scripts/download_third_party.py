#!/usr/bin/env python3
"""Download public third-party assets required for full regeneration.

Preferred model sources (M4E-12b): the original public Hugging Face checkpoints.

  BD: himel7/bias-detector          (Apache-2.0; Ghosh et al., 2025)
  DR: mediabiasgroup/DA-RoBERTa-BABE-FT  (CC-BY-NC-4.0; Krieger et al., 2022)

An optional offline copy of BD may already exist under models/bias-detector/
from M4E-12 validation; it is not required when Hub access is available.

Also fetches BABE parquet splits and optionally clones BASIL @ 4fdbc4f.

DeBERTa BABE fine-tune weights are NOT available and are not downloaded.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Public Hub IDs used by the study (not anonymous mirrors).
BD_REPO = "himel7/bias-detector"
# Weight+tokenizer upload era validated against caches in M4E-12 (not proven
# historical experiment pin — Hub revision was never frozen in run logs).
BD_REVISION_VALIDATED = "ff09404d60f2f6f23fbc09a0c489e64062deb18c"
DR_REPO = "mediabiasgroup/DA-RoBERTa-BABE-FT"
DR_REVISION_VALIDATED = "a1e1b9e2ac97f87387fb0b78e5a1914b5e25532f"


def _snapshot(repo_id: str, local_dir: Path, revision: str | None) -> Path:
    from huggingface_hub import snapshot_download

    kwargs = dict(repo_id=repo_id, local_dir=str(local_dir))
    if revision:
        kwargs["revision"] = revision
    path = snapshot_download(**kwargs)
    print(f"{repo_id} -> {path}" + (f" (revision={revision})" if revision else ""))
    return Path(path)


def download_bd(revision: str | None) -> Path:
    out = ROOT / "models" / "bias-detector"
    path = _snapshot(BD_REPO, out, revision)
    print("License: Apache-2.0. See THIRD_PARTY_LICENSES.md.")
    return path


def download_dr(revision: str | None) -> Path:
    out = ROOT / "models" / "da-roberta-babe-ft"
    path = _snapshot(DR_REPO, out, revision)
    print("License: CC-BY-NC-4.0 (non-commercial). See THIRD_PARTY_LICENSES.md.")
    return path


def download_babe() -> Path:
    from huggingface_hub import hf_hub_download

    out = ROOT / "data" / "babe"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        p = hf_hub_download(
            repo_id="mediabiasgroup/BABE",
            filename=f"data/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=str(out),
        )
        print(f"BABE {split} -> {p}")
    return out


def clone_basil(commit: str = "4fdbc4f") -> Path:
    dest = ROOT / "data" / "BASIL"
    if not (dest / ".git").exists():
        subprocess.check_call(
            ["git", "clone", "--filter=blob:none", "https://github.com/launchnlp/BASIL.git", str(dest)]
        )
    subprocess.check_call(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", commit])
    subprocess.check_call(["git", "-C", str(dest), "checkout", commit])
    head = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    print(f"BASIL HEAD {head}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bd", action="store_true", help=f"Download {BD_REPO}")
    ap.add_argument("--bd-revision", default=BD_REVISION_VALIDATED)
    ap.add_argument("--dr", action="store_true", help=f"Download {DR_REPO}")
    ap.add_argument("--dr-revision", default=DR_REVISION_VALIDATED)
    ap.add_argument("--babe", action="store_true", help="Download BABE parquet splits")
    ap.add_argument("--basil", action="store_true", help="Clone BASIL @ manuscript pin")
    ap.add_argument("--basil-commit", default="4fdbc4f")
    ap.add_argument("--all", action="store_true", help="BD + DR + BABE + BASIL")
    args = ap.parse_args()
    if args.all:
        args.bd = args.dr = args.babe = args.basil = True
    if not (args.bd or args.dr or args.babe or args.basil):
        ap.error("Specify --all or one of --bd/--dr/--babe/--basil")
    if args.bd:
        download_bd(args.bd_revision)
    if args.dr:
        download_dr(args.dr_revision)
    if args.babe:
        download_babe()
    if args.basil:
        clone_basil(args.basil_commit)


if __name__ == "__main__":
    main()
