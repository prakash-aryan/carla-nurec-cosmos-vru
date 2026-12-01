"""Offline unit tests for the CARLA 1.0 NuRec Hybrid and Cosmos 3 VRU toolkit."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from vru_benchmark.capture import SCENARIOS, composite_hybrid_frame
from vru_benchmark.cosmos_transfer import DOMAIN_PROMPTS


def test_scenarios_registry_has_four_vru_cases():
    assert set(SCENARIOS.keys()) == {
        "cpnc_occluded_child",
        "cpna_distracted_hesitation",
        "vru_slow_occluded_pair",
        "cbna_cyclist_cutin",
    }
    for spec in SCENARIOS.values():
        assert spec.ego_speed_mps > 0.0
        assert spec.vru_cross_speed_mps > 0.0


def test_composite_hybrid_frame_depth_occlusion():
    h, w = 32, 32
    bg = np.full((h, w, 3), 80, dtype=np.uint8)
    dist_bg = np.full((h, w), 20.0, dtype=np.float32)

    fg = np.full((h, w, 3), 200, dtype=np.uint8)
    dist_fg = np.full((h, w), 50.0, dtype=np.float32)
    inst_fg = np.zeros((h, w, 4), dtype=np.uint8)

    # Mark a pedestrian patch closer than background (should overwrite background)
    inst_fg[8:24, 8:24, 2] = 12
    dist_fg[8:24, 8:24] = 10.0
    out = composite_hybrid_frame(bg, dist_bg, fg, dist_fg, inst_fg)
    assert out.shape == (h, w, 3)
    assert out[16, 16, 0] > 150
    assert out[2, 2, 0] == 80


def test_cosmos_domain_prompts_defined():
    for key in ("cosmos_night_rain", "cosmos_sun_glare", "cosmos_dense_fog"):
        assert key in DOMAIN_PROMPTS
        assert len(DOMAIN_PROMPTS[key]) > 20


def test_nurec_hybrid_plugin_dry_run(tmp_path: Path):
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vru_benchmark.nurec_hybrid_plugin",
            "--scene",
            "7c2cf6cd",
            "--out",
            str(tmp_path / "nurec_out"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY RUN:" in proc.stdout
    assert "hybrid_run.py" in proc.stdout
    assert "--scene 7c2cf6cd" in proc.stdout
    assert "--harmonizer single" in proc.stdout


def test_scenic_files_present():
    scen_dir = Path(__file__).resolve().parents[1] / "scenarios"
    scenic_files = sorted(p.name for p in scen_dir.glob("*.scenic"))
    assert len(scenic_files) == 5
