"""Plug-in adapter for running the EuroNCAP VRU Scenic suite inside real NVIDIA NuRec scenes.

Does NOT redistribute any NVIDIA `.usdz` dataset artifacts or container binaries.
Once a user has accepted the license for an NVIDIA NuRec dataset (or reconstructed an
open-license 3DGUT scene via https://github.com/NVIDIA/NuRec), this wrapper invokes
CARLA 1.0's official `hybrid_run.py --scenic` pipeline with our VRU Scenic scenarios
and exports synchronized RGB, depth and ground-truth track metadata.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_SCENIC = Path(__file__).resolve().parent.parent / "scenarios" / "nurec_hybrid_vru_dartout.scenic"


def run_nurec_hybrid_vru(
    carla_root: Path,
    scene_uuid: str,
    out_dir: Path,
    scenic_file: Path = DEFAULT_SCENIC,
    nurec_samples: Path | None = None,
    harmonizer: str = "single",
    vru_blueprint: str = "walker.pedestrian.0049",
    ego_speed_kmh: float = 28.0,
    seed: int = 0,
    dry_run: bool = False,
) -> list[str]:
    hybrid_run = carla_root / "PythonAPI" / "examples" / "nvidia" / "nurec" / "hybrid" / "hybrid_run.py"
    if not hybrid_run.exists() and not dry_run:
        raise FileNotFoundError(f"CARLA 1.0 hybrid_run.py not found at {hybrid_run}")

    cmd = [
        sys.executable,
        "-O",
        str(hybrid_run),
        "--scene", scene_uuid,
        "--out", str(out_dir),
        "--scenic", str(scenic_file),
        "--harmonizer", harmonizer,
        "--seed", str(seed),
        "--scenic-param", f"vru_blueprint={vru_blueprint}",
        "--scenic-param", f"ego_speed_kmh={ego_speed_kmh}",
    ]
    env = dict(os.environ)
    if nurec_samples is not None:
        env["NUREC_SAMPLES"] = str(nurec_samples)

    if dry_run:
        print("DRY RUN:", " ".join(cmd))
        return cmd

    subprocess.run(cmd, env=env, check=True)
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Run VRU Scenic scenarios inside CARLA 1.0 real NuRec Hybrid Rendering.")
    ap.add_argument("--carla-root", type=Path, default=Path(os.environ.get("CARLA_ROOT", ".")))
    ap.add_argument("--scene", required=True, help="NuRec .usdz scene UUID (e.g. 7c2cf6cd or open 3DGUT scene)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenic", type=Path, default=DEFAULT_SCENIC)
    ap.add_argument("--nurec-samples", type=Path, default=None)
    ap.add_argument("--harmonizer", choices=["single", "temporal", "both", "none"], default="single")
    ap.add_argument("--vru-blueprint", default="walker.pedestrian.0049")
    ap.add_argument("--ego-speed-kmh", type=float, default=28.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run_nurec_hybrid_vru(
        carla_root=args.carla_root,
        scene_uuid=args.scene,
        out_dir=args.out,
        scenic_file=args.scenic,
        nurec_samples=args.nurec_samples,
        harmonizer=args.harmonizer,
        vru_blueprint=args.vru_blueprint,
        ego_speed_kmh=args.ego_speed_kmh,
        seed=args.seed,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
