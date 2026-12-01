# CARLA 1.0 + NuRec Hybrid + Cosmos 3 VRU Scenario Toolkit

Setup guide, Scenic 3.1.1 Vulnerable Road User (VRU) scenarios, Two-Pass NuRec Hybrid compositor, NRE plug-in wrapper and Cosmos 3 Nano multi-hint transfer client for **CARLA 1.0 (Unreal Engine 5.8)**.

---

## Scenario Previews

Each 2x2 preview shows the same physical ego and VRU trajectory (`832x480`, `15 fps`, `45 frames`) rendered across four visual domains: UE 5.8 path-traced `rt_lens`, Two-Pass NuRec Hybrid, Cosmos 3 Nano Night Rain and Cosmos 3 Nano Sunset Glare.

| Cyclist Cut-In Past Parked SUV (`cbna_cyclist_cutin`) | Distracted Jaywalking With Hesitation (`cpna_distracted_hesitation`) |
|---|---|
| ![CBNA Cyclist Cut-In](assets/gifs/01_cbna_cyclist_cutin.gif) | ![CPNA-25 Distracted Hesitation](assets/gifs/02_cpna_distracted_hesitation.gif) |

| Occluded Child Behind Parked Van (`cpnc_occluded_child`) | Slow Assisted Pair Behind Parked SUV (`vru_slow_occluded_pair`) |
|---|---|
| ![CPNC-50 Occluded Child](assets/gifs/03_cpnc_occluded_child.gif) | ![CPNA-Slow Assisted Pair](assets/gifs/04_vru_slow_occluded_pair.gif) |

---

## Repository Structure

```text
carla-nurec-cosmos-vru/
├── LICENSE
├── README.md
├── pyproject.toml
├── assets/
│   └── gifs/                                # 4-domain scenario preview animations
├── scenarios/
│   ├── vru_cpnc_occluded_child.scenic       # Occluded child dart-out behind parked van
│   ├── vru_cpna_distracted_jaywalk.scenic   # Distracted pedestrian with mid-lane pause
│   ├── vru_wheelchair_crosswalk.scenic      # Slow crossing behind curbside occluder
│   ├── vru_cbna_cyclist_cutin.scenic        # Cyclist emerging past parked SUV
│   └── nurec_hybrid_vru_dartout.scenic      # VRU dart-out template for CARLA hybrid_run.py
├── vru_benchmark/
│   ├── __init__.py
│   ├── capture.py                           # UE 5.8 rt_lens, ClipGT controls and Two-Pass compositor
│   ├── cosmos_transfer.py                   # Multi-hint (depth + seg + edge) Cosmos 3 Nano client
│   └── nurec_hybrid_plugin.py               # Wrapper for CARLA 1.0 hybrid_run.py with local NRE scenes
└── tests/
    └── test_benchmark.py                    # Offline unit tests
```

---

## Prerequisites

- Ubuntu 22.04 or 24.04 with an NVIDIA RTX GPU (`16 GB` VRAM or more for CARLA 1.0 path-traced `rt_lens`; `46 GB` VRAM GPU such as L40S for `nvidia/Cosmos3-Nano`)
- CARLA 1.0 Linux package (`CARLA_1.0` with `Town10HD_Opt`)
- Python 3.12 (`uv` or standard `venv`), `ffmpeg` and Docker with NVIDIA Container Toolkit (for optional Cosmos 3 Nano and NRE containers)

---

## 1. Clone and Install

```bash
git clone https://github.com/prakash-aryan/carla-nurec-cosmos-vru.git
cd carla-nurec-cosmos-vru

export CARLA_ROOT=/path/to/CARLA_1.0

uv venv --python 3.12 .venv
source .venv/bin/activate

uv pip install "$CARLA_ROOT"/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl
uv pip install -e "$CARLA_ROOT/PythonAPI/examples/nvidia/cosmos/client[capture]"
uv pip install -e . "scenic>=3.1.1" pytest
```

Verify the installation with the offline test suite:

```bash
pytest -v tests/
```

---

## 2. Start and Stop the CARLA 1.0 Server

Launch CARLA 1.0 directly from the package directory (headless off-screen mode):

```bash
"$CARLA_ROOT/CarlaUnreal.sh" Town10HD_Opt \
  -carla-rpc-port=2000 \
  -carla-streaming-port=2001 \
  -RenderOffScreen
```

To inspect the scene interactively in a desktop window instead, omit `-RenderOffScreen`:

```bash
"$CARLA_ROOT/CarlaUnreal.sh" Town10HD_Opt \
  -carla-rpc-port=2000 \
  -carla-streaming-port=2001 \
  -windowed -ResX=1280 -ResY=720
```

When finished, stop the server to release GPU memory:

```bash
pkill -f CarlaUnreal
```

---

## 3. Run Scenic 3.1.1 VRU Scenarios

The four `Town10HD_Opt` Scenic programs expect a local OpenDRIVE road file (`scenarios/Town10HD_Opt.xodr`), which is intentionally not committed to this repository. Export it directly from your running CARLA 1.0 server:

```bash
python -c "import carla; from pathlib import Path; c = carla.Client('127.0.0.1', 2000); c.set_timeout(30.0); Path('scenarios/Town10HD_Opt.xodr').write_text(c.get_world().get_map().to_opendrive())"
```

Run any VRU scenario directly with Scenic against CARLA 1.0:

```bash
scenic scenarios/vru_cpnc_occluded_child.scenic --simulate --model scenic.simulators.carla.model
```

Other included scenarios:

- `scenarios/vru_cpna_distracted_jaywalk.scenic`
- `scenarios/vru_wheelchair_crosswalk.scenic`
- `scenarios/vru_cbna_cyclist_cutin.scenic`

---

## 4. Capture Synchronized UE 5.8 and Two-Pass NuRec Hybrid Clips

With CARLA 1.0 listening on port `2000`, capture all four VRU scenarios (or a subset via `--scenarios`):

```bash
python -m vru_benchmark.capture \
  --host 127.0.0.1 \
  --port 2000 \
  --out runs/clips \
  --scenarios cpnc_occluded_child cpna_distracted_hesitation vru_slow_occluded_pair cbna_cyclist_cutin \
  --seeds 0 1 2 \
  --spp 12
```

For each scenario directory under `runs/clips/<scenario>/`, this writes:

- `ue5_rt_lens_s<seed>.mp4`: path-traced `sensor.camera.rt_lens` RGB video
- `nurec_hybrid_s<seed>.mp4`: depth-occluded Two-Pass NuRec Hybrid composite video
- `control_depth.mp4` and `control_seg.mp4`: pixel-aligned inverse-depth and CityScapes semantic control videos for Cosmos 3
- `gt_tracks.json`: synchronized per-frame 2D bounding boxes, distance and timing metadata

---

## 5. Run Multi-Hint Cosmos 3 Nano Transfers

Start a local `vllm/vllm-omni:cosmos3` container pointing to your downloaded `nvidia/Cosmos3-Nano` weights (`openmdw1.1-license`) and your captured clips directory:

```bash
docker run -d --name cosmos3_vru_server \
  --gpus '"device=0"' --network host --ipc host \
  -v /path/to/cosmos3_model:/work/model:ro \
  -v "$(pwd)/runs/clips":/work/clips:ro \
  -e HF_HUB_OFFLINE=1 \
  vllm/vllm-omni:cosmos3 \
  vllm serve /work/model --omni --no-guardrails \
    --host 127.0.0.1 --port 18011 \
    --served-model-name cosmos3-nano \
    --model-class-name Cosmos3OmniDiffusersPipeline \
    --allowed-local-media-path /work
```

Submit the captured RGB, depth and segmentation controls to generate weather and lighting transfers (`cosmos_night_rain`, `cosmos_sun_glare` or `cosmos_dense_fog`):

```bash
python -m vru_benchmark.cosmos_transfer \
  --url http://127.0.0.1:18011 \
  --model cosmos3-nano \
  --clips-dir runs/clips \
  --container-clips-dir /work/clips \
  --out-dir runs/cosmos_out \
  --domains cosmos_night_rain cosmos_sun_glare cosmos_dense_fog \
  --seeds 11 22 \
  --steps 35 \
  --resolution 480
```

Stop and remove the container when finished:

```bash
docker rm -f cosmos3_vru_server
```

---

## 6. Run Inside a Local NVIDIA NuRec (`.usdz`) Scene

This repository does not redistribute any NVIDIA `.usdz` scene files or container binaries. Once you have reconstructed an open-license 3DGUT scene via [NVIDIA/NuRec](https://github.com/NVIDIA/NuRec) or configured a locally licensed NuRec scene with CARLA 1.0 NRE, you can invoke `hybrid_run.py` with the included VRU dart-out Scenic template.

Preview the exact command without launching CARLA:

```bash
python -m vru_benchmark.nurec_hybrid_plugin \
  --carla-root "$CARLA_ROOT" \
  --scene <your_scene_uuid> \
  --out runs/nurec_vru_dartout \
  --scenic scenarios/nurec_hybrid_vru_dartout.scenic \
  --harmonizer single \
  --dry-run
```

Remove `--dry-run` (and optionally set `--nurec-samples /path/to/nurec_samples`) to execute the live hybrid run.

---

## License

- Code and Scenic scenarios: **MIT License** ([LICENSE](LICENSE)).
- Preview transfers were generated with `nvidia/Cosmos3-Nano` (`openmdw1.1-license`) on CARLA 1.0 `Town10HD_Opt` scenes.
