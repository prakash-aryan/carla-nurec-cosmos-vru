#!/usr/bin/env python3
"""Submit CARLA 1.0 ClipGT VRU clips to a running Cosmos3-Nano vLLM-Omni server.

Matches CARLA 1.0's official multi-hint `cosmos3` worker recipe:
  controls = depth + seg + edge(derive)
  guidance_scale = 2.0, control_guidance = 2.0, flow_shift = 10.0, resolution = 480

Can run either directly against a local vLLM-Omni URL or inside the remote host where
the clip control videos reside on the container's mounted filesystem.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


DOMAIN_PROMPTS: dict[str, str] = {
    "cosmos_night_rain": (
        "Heavy rain at night on a wet urban city street, bright vehicle headlights and streetlamps "
        "reflecting on wet dark asphalt, light rain streaks, photorealistic automotive dashcam video"
    ),
    "cosmos_sun_glare": (
        "Low-angle golden-hour sunset glare shining directly toward the camera on an urban avenue, "
        "warm backlighting, lens haze and long dark shadows on the asphalt, photorealistic automotive dashcam video"
    ),
    "cosmos_dense_fog": (
        "Dense overcast morning fog on a European city street, low contrast misty atmosphere with "
        "muted colors and reduced visibility in the distance, photorealistic automotive dashcam video"
    ),
}

NEGATIVE_PROMPT = (
    "cartoon, anime, 3d render, blurry, distorted anatomy, vanishing pedestrians, watermark, text overlay"
)


def encode_multipart(
    fields: dict[str, str],
    files: list[tuple[str, Path, str]],
) -> tuple[bytes, str]:
    boundary = f"----CosmosBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for key, val in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        chunks.append(f"{val}\r\n".encode())
    for field_name, fpath, ctype in files:
        data = fpath.read_bytes()
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{fpath.name}"\r\n'.encode()
        )
        chunks.append(f"Content-Type: {ctype}\r\n\r\n".encode())
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def http_json(method: str, url: str, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server_ready(base_url: str, timeout_s: float = 900.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3.0)
    raise TimeoutError(f"vLLM-Omni server at {base_url} not ready within {timeout_s}s")


def submit_cosmos3_transfer(
    base_url: str,
    model_name: str,
    rgb_local_path: Path,
    depth_container_path: str,
    seg_container_path: str,
    prompt: str,
    out_mp4: Path,
    num_frames: int = 45,
    fps: int = 15,
    seed: int = 11,
    num_steps: int = 35,
    resolution: str = "480",
    guidance_scale: float = 2.0,
    control_guidance: float = 2.0,
    flow_shift: float = 10.0,
) -> dict[str, Any]:
    """Submit one multi-hint (depth + seg + edge) transfer job to vLLM-Omni and download result."""
    extra = {
        "depth": {"control_path": depth_container_path, "control_weight": 1.0},
        "seg": {"control_path": seg_container_path, "control_weight": 0.9},
        "edge": {"control_weight": 0.6},
        "resolution": str(resolution),
        "max_frames": int(num_frames),
        "control_guidance": float(control_guidance),
        "flow_shift": float(flow_shift),
        "guardrails": False,
    }
    fields = {
        "model": model_name,
        "prompt": prompt,
        "negative_prompt": NEGATIVE_PROMPT,
        "seed": str(int(seed)),
        "num_frames": str(int(num_frames)),
        "fps": str(int(fps)),
        "num_inference_steps": str(int(num_steps)),
        "guidance_scale": str(float(guidance_scale)),
        "extra_params": json.dumps(extra),
    }
    ctype = mimetypes.guess_type(rgb_local_path.name)[0] or "video/mp4"
    body, content_type = encode_multipart(fields, [("input_reference", rgb_local_path, ctype)])

    t0 = time.monotonic()
    req = urllib.request.Request(
        f"{base_url}/v1/videos",
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST /v1/videos HTTP {exc.code}: {err_body}") from exc

    vid = info["id"]
    while True:
        st_info = http_json("GET", f"{base_url}/v1/videos/{vid}", timeout=30.0)
        status = st_info.get("status")
        if status == "completed":
            break
        if status == "failed":
            raise RuntimeError(f"vLLM-Omni job {vid} failed: {st_info.get('error')}")
        time.sleep(3.0)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{base_url}/v1/videos/{vid}/content", timeout=600.0) as r:
        out_mp4.write_bytes(r.read())

    try:
        urllib.request.urlopen(urllib.request.Request(f"{base_url}/v1/videos/{vid}", method="DELETE"), timeout=20.0)
    except Exception:
        pass

    wall_s = round(time.monotonic() - t0, 2)
    return {
        "video_id": vid,
        "out_file": out_mp4.name,
        "seed": seed,
        "num_frames": num_frames,
        "fps": fps,
        "num_steps": num_steps,
        "resolution": resolution,
        "wall_s": wall_s,
        "inference_time_s": st_info.get("inference_time_s"),
        "peak_memory_mb": st_info.get("peak_memory_mb"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Cosmos3-Nano multi-hint VRU domain-shift transfers.")
    ap.add_argument("--url", default="http://127.0.0.1:18011")
    ap.add_argument("--model", default="cosmos3-nano")
    ap.add_argument("--clips-dir", type=Path, required=True)
    ap.add_argument("--container-clips-dir", default="/work/clips")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--domains", nargs="+", default=list(DOMAIN_PROMPTS.keys()))
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22])
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--resolution", default="480")
    args = ap.parse_args()

    wait_server_ready(args.url, timeout_s=900.0)
    print(f"Connected to vLLM-Omni at {args.url}")

    manifest: list[dict[str, Any]] = []
    for scen_dir in sorted(args.clips_dir.iterdir()):
        if not scen_dir.is_dir():
            continue
        rgb_path = scen_dir / "ue5_rt_lens_s0.mp4"
        depth_path = scen_dir / "control_depth.mp4"
        seg_path = scen_dir / "control_seg.mp4"
        if not (rgb_path.exists() and depth_path.exists() and seg_path.exists()):
            continue

        c_depth = f"{args.container_clips_dir}/{scen_dir.name}/control_depth.mp4"
        c_seg = f"{args.container_clips_dir}/{scen_dir.name}/control_seg.mp4"
        out_scen = args.out_dir / scen_dir.name
        out_scen.mkdir(parents=True, exist_ok=True)

        for dom in args.domains:
            prompt = DOMAIN_PROMPTS[dom]
            for seed in args.seeds:
                out_mp4 = out_scen / f"{dom}_s{seed}.mp4"
                if out_mp4.exists() and out_mp4.stat().st_size > 10_000:
                    print(f"  [skip existing] {scen_dir.name}/{out_mp4.name}")
                    continue
                print(f"  [gen] {scen_dir.name} | {dom} | seed={seed} ...", flush=True)
                rec = submit_cosmos3_transfer(
                    base_url=args.url,
                    model_name=args.model,
                    rgb_local_path=rgb_path,
                    depth_container_path=c_depth,
                    seg_container_path=c_seg,
                    prompt=prompt,
                    out_mp4=out_mp4,
                    seed=seed,
                    num_steps=args.steps,
                    resolution=args.resolution,
                )
                rec["scenario"] = scen_dir.name
                rec["domain"] = dom
                manifest.append(rec)
                print(f"    -> done in {rec['wall_s']}s (peak_mem={rec.get('peak_memory_mb')} MB)", flush=True)

    (args.out_dir / "cosmos_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(manifest)} transfer records to {args.out_dir / 'cosmos_manifest.json'}")


if __name__ == "__main__":
    main()
