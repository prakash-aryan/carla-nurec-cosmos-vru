#!/usr/bin/env python3
"""Cross-Fidelity EuroNCAP-Inspired VRU Capture & Two-Pass NuRec Hybrid Compositor.

Captures 4 safety-critical VRU scenarios in CARLA 1.0 (UE 5.8) across:
  - Domain A (ue5_rt_lens): Path-traced `sensor.camera.rt_lens` + exact distance/instance AOVs
    plus pixel-aligned `carla-cosmos` ClipGT control videos (inverse depth & CityScapes semantic).
  - Domain B (nurec_hybrid): CARLA 1.0 Two-Pass NuRec Hybrid depth-occluded compositor
    (clean Pass A street background + furniture-free `generate_opendrive_world()` Pass B
    isolated VRU/occluder + shadow catchers + per-pixel Z-test & cast-shadow ratio).
    For live NVIDIA NRE `.usdz` scenes, use `vru_benchmark.nurec_hybrid_plugin`.

Supports multi-seed capture across rendering passes.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import carla
import cv2
import numpy as np


WIDTH = 832
HEIGHT = 480
FOV_DEG = 90.0
FPS = 15
NUM_FRAMES = 45  # 3.0 seconds @ 15 fps


@dataclass(frozen=True)
class VRUScenarioSpec:
    name: str
    euro_ncap_code: str
    description: str
    ego_speed_mps: float
    occluder_bp: str | None
    occluder_ahead_m: float
    occluder_lat_m: float
    vru_bp: str
    vru_kind: str  # "pedestrian" | "cyclist"
    vru_ahead_m: float
    vru_start_lat_m: float
    vru_cross_speed_mps: float
    vru_trigger_frame: int
    hesitate_range: tuple[int, int] | None = None
    distracted_pose: bool = False
    second_vru_bp: str | None = None


SCENARIOS: dict[str, VRUScenarioSpec] = {
    "cpnc_occluded_child": VRUScenarioSpec(
        name="cpnc_occluded_child",
        euro_ncap_code="CPNC-50",
        description="Child pedestrian darting out from behind a parked Mercedes Sprinter van",
        ego_speed_mps=7.2,
        occluder_bp="vehicle.sprinter.mercedes",
        occluder_ahead_m=21.0,
        occluder_lat_m=2.55,
        vru_bp="walker.pedestrian.0049",
        vru_kind="pedestrian",
        vru_ahead_m=25.0,
        vru_start_lat_m=3.2,
        vru_cross_speed_mps=2.25,
        vru_trigger_frame=8,
    ),
    "cpna_distracted_hesitation": VRUScenarioSpec(
        name="cpna_distracted_hesitation",
        euro_ncap_code="CPNA-25",
        description="Distracted adult jaywalking with 66-bone head-down posture and mid-lane hesitation",
        ego_speed_mps=6.6,
        occluder_bp=None,
        occluder_ahead_m=0.0,
        occluder_lat_m=0.0,
        vru_bp="walker.pedestrian.0017",
        vru_kind="pedestrian",
        vru_ahead_m=23.5,
        vru_start_lat_m=3.1,
        vru_cross_speed_mps=1.75,
        vru_trigger_frame=4,
        hesitate_range=(19, 29),
        distracted_pose=True,
    ),
    "vru_slow_occluded_pair": VRUScenarioSpec(
        name="vru_slow_occluded_pair",
        euro_ncap_code="CPNA-Slow",
        description="Slow assisted adult + child crossing from behind a parked SUV with partial self-occlusion",
        ego_speed_mps=6.2,
        occluder_bp="vehicle.nissan.patrol",
        occluder_ahead_m=19.5,
        occluder_lat_m=2.7,
        vru_bp="walker.pedestrian.0025",
        vru_kind="pedestrian",
        vru_ahead_m=23.6,
        vru_start_lat_m=2.7,
        vru_cross_speed_mps=1.25,
        vru_trigger_frame=5,
        second_vru_bp="walker.pedestrian.0050",
    ),
    "cbna_cyclist_cutin": VRUScenarioSpec(
        name="cbna_cyclist_cutin",
        euro_ncap_code="CBNA",
        description="Cyclist emerging past a parked SUV across the ego lane",
        ego_speed_mps=7.5,
        occluder_bp="vehicle.nissan.patrol",
        occluder_ahead_m=20.0,
        occluder_lat_m=2.8,
        vru_bp="vehicle.bh.crossbike",
        vru_kind="cyclist",
        vru_ahead_m=24.8,
        vru_start_lat_m=3.6,
        vru_cross_speed_mps=2.9,
        vru_trigger_frame=7,
    ),
}


def pick_straight_avenue(world: carla.World, min_straight_m: float = 55.0) -> carla.Waypoint:
    """Pick a clean straight multi-lane urban avenue waypoint with long sightline."""
    m = world.get_map()
    best_wp = None
    best_score = -1.0
    for sp in m.get_spawn_points():
        wp = m.get_waypoint(sp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None or wp.is_junction:
            continue
        cur = wp
        yaw0 = wp.transform.rotation.yaw
        dist = 0.0
        ok = True
        while dist < min_straight_m:
            nxts = cur.next(2.0)
            if not nxts:
                ok = False
                break
            nxt = nxts[0]
            dyaw = abs(((nxt.transform.rotation.yaw - yaw0 + 180.0) % 360.0) - 180.0)
            if dyaw > 6.0 or nxt.is_junction:
                ok = False
                break
            cur = nxt
            dist += 2.0
        if ok:
            # Prefer avenues with a right lane or shoulder for realistic curbside occluders
            score = dist + (15.0 if wp.get_right_lane() is not None else 0.0)
            if score > best_score:
                best_score = score
                best_wp = wp
    if best_wp is None:
        raise RuntimeError("Could not find a straight avenue segment in map")
    return best_wp


def offset_from_wp(wp: carla.Waypoint, forward_m: float, right_m: float, z_add: float = 0.0) -> carla.Transform:
    """Compute world Transform at (forward_m, right_m) relative to a straight-road waypoint."""
    loc = wp.transform.location
    yaw_rad = math.radians(wp.transform.rotation.yaw)
    fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
    # In CARLA left-handed UE coords, right vector for yaw is (-sin, cos)
    rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
    return carla.Transform(
        carla.Location(
            x=loc.x + fx * forward_m + rx * right_m,
            y=loc.y + fy * forward_m + ry * right_m,
            z=loc.z + z_add,
        ),
        carla.Rotation(pitch=0.0, yaw=wp.transform.rotation.yaw, roll=0.0),
    )


def world_to_camera_2d(
    cam_tf: carla.Transform,
    pts_world: np.ndarray,
    width: int = WIDTH,
    height: int = HEIGHT,
    fov_deg: float = FOV_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) CARLA world points into pinhole camera pixel coords (u, v) and depth X_cam."""
    inv_m = np.array(cam_tf.get_inverse_matrix(), dtype=np.float64)
    ones = np.ones((pts_world.shape[0], 1), dtype=np.float64)
    pts_h = np.hstack([pts_world, ones])
    pts_cam = (inv_m @ pts_h.T).T[:, :3]  # UE cam: X=forward, Y=right, Z=up
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fy = fx
    cx, cy = width / 2.0, height / 2.0
    x = pts_cam[:, 0]
    y = pts_cam[:, 1]
    z = pts_cam[:, 2]
    safe_x = np.where(x > 0.1, x, 0.1)
    u = cx + fx * (y / safe_x)
    v = cy - fy * (z / safe_x)
    return np.stack([u, v], axis=-1), x


def project_actor_bbox_2d(actor: carla.Actor, cam_tf: carla.Transform) -> tuple[list[float] | None, float]:
    """Project an actor's 3D bounding box to 2D [x1, y1, x2, y2] + projected pixel area."""
    bb = actor.bounding_box
    verts = bb.get_world_vertices(actor.get_transform())
    pts = np.array([[v.x, v.y, v.z] for v in verts], dtype=np.float64)
    uv, depths = world_to_camera_2d(cam_tf, pts)
    if np.all(depths <= 0.3):
        return None, 0.0
    valid = depths > 0.3
    uv_v = uv[valid]
    x1 = float(np.clip(uv_v[:, 0].min(), 0, WIDTH - 1))
    y1 = float(np.clip(uv_v[:, 1].min(), 0, HEIGHT - 1))
    x2 = float(np.clip(uv_v[:, 0].max(), 0, WIDTH - 1))
    y2 = float(np.clip(uv_v[:, 1].max(), 0, HEIGHT - 1))
    area = max(0.0, (x2 - x1) * (y2 - y1))
    if area < 4.0:
        return None, 0.0
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)], float(area)


def encode_mp4_h264(frames_bgr: list[np.ndarray], out_path: Path, fps: int = FPS, crf: int = 16) -> None:
    """Write crisp H.264 MP4 via ffmpeg (universally readable by Cosmos/vLLM-Omni & browsers)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-preset", "fast", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for fr in frames_bgr:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) writing {out_path}")


def depth_meters_to_cosmos_bgr(dist_m: np.ndarray) -> np.ndarray:
    """Convert metric distance (m) to 8-bit inverse depth (near=bright, carla-cosmos convention)."""
    inv = np.where((dist_m > 0.2) & (dist_m < 250.0), 1.0 / np.clip(dist_m, 0.5, 250.0), 0.0)
    # Log-compressed inverse depth scaled cleanly to [0, 255]
    hi = 1.0 / 1.5
    norm = np.clip(inv / hi, 0.0, 1.0)
    val = (np.power(norm, 0.45) * 255.0).astype(np.uint8)
    return cv2.cvtColor(val, cv2.COLOR_GRAY2BGR)


def make_rt_lens_bp(
    bpl: carla.BlueprintLibrary,
    sensor_type: str,
    spp: int = 12,
    show_only_actor_ids: str | None = None,
    shadow_catcher_tags: str | None = None,
) -> carla.ActorBlueprint:
    bp = bpl.find(sensor_type)
    bp.set_attribute("image_size_x", str(WIDTH))
    bp.set_attribute("image_size_y", str(HEIGHT))
    if bp.has_attribute("camera_model"):
        bp.set_attribute("camera_model", "perspective")
    if bp.has_attribute("fov"):
        bp.set_attribute("fov", str(FOV_DEG))
    if sensor_type == "sensor.camera.rt_lens":
        if bp.has_attribute("samples_per_pixel"):
            bp.set_attribute("samples_per_pixel", str(spp))
        if bp.has_attribute("enable_denoiser"):
            bp.set_attribute("enable_denoiser", "true")
    if show_only_actor_ids and bp.has_attribute("show_only_actor_ids"):
        bp.set_attribute("show_only_actor_ids", show_only_actor_ids)
    if shadow_catcher_tags and bp.has_attribute("shadow_catcher_tags"):
        bp.set_attribute("shadow_catcher_tags", shadow_catcher_tags)
    return bp


def grab_frame(q: queue.Queue[Any], target_fid: int, timeout: float = 25.0) -> Any:
    while True:
        item = q.get(timeout=timeout)
        if item.frame >= target_fid:
            return item


def apply_distracted_pose(walker: carla.Walker) -> None:
    """Apply subtle 66-bone head-down phone-distracted posture."""
    try:
        ctrl = carla.WalkerBoneControlIn()
        ctrl.bone_transforms = [
            ("crl_neck__C", carla.Transform(carla.Location(), carla.Rotation(pitch=-26.0, yaw=8.0, roll=0.0))),
            ("crl_head__C", carla.Transform(carla.Location(), carla.Rotation(pitch=-18.0, yaw=0.0, roll=0.0))),
            ("crl_arm__R", carla.Transform(carla.Location(), carla.Rotation(pitch=-35.0, yaw=-25.0, roll=10.0))),
            ("crl_foreArm__R", carla.Transform(carla.Location(), carla.Rotation(pitch=-55.0, yaw=0.0, roll=0.0))),
        ]
        walker.set_bones(ctrl)
        walker.blend_pose(0.65)
    except Exception:
        pass


def composite_hybrid_frame(
    bgr_bg: np.ndarray,
    dist_bg: np.ndarray,
    bgr_fg: np.ndarray,
    dist_fg: np.ndarray,
    inst_fg: np.ndarray,
    actor_tags: tuple[int, ...] = (12, 13, 14, 15, 16, 17, 18, 19),
    catcher_tags: tuple[int, ...] = (1, 2, 24),
    exposure_jitter: float = 1.0,
) -> np.ndarray:
    """Depth-tested Two-Pass NuRec Hybrid composite with road-luminance exposure calibration."""
    tags = inst_fg[:, :, 2]
    actor_mask = np.isin(tags, actor_tags)
    catcher_mask = np.isin(tags, catcher_tags)

    out = bgr_bg.astype(np.float32).copy()
    road_gain = 1.0
    if np.any(catcher_mask):
        road_lum_fg = bgr_fg.mean(axis=-1)
        road_lum_bg = bgr_bg.mean(axis=-1)
        med_fg = max(15.0, float(np.median(road_lum_fg[catcher_mask])))
        med_bg = max(15.0, float(np.median(road_lum_bg[catcher_mask])))
        # Match OpenDriveMap sky-lit exposure to Pass A shaded avenue luminance (per CARLA exposure_calib.py)
        road_gain = float(np.clip(med_bg / med_fg, 0.42, 1.15))
        shadow_ratio = np.clip(road_lum_fg / med_fg, 0.42, 1.0)
        vis_shadow = catcher_mask & (shadow_ratio < 0.88) & (dist_fg <= dist_bg + 0.5)
        out[vis_shadow] *= shadow_ratio[vis_shadow, None]

    vis_actor = actor_mask & (dist_fg <= dist_bg + 0.25)
    if np.any(vis_actor):
        k = np.ones((3, 3), np.uint8)
        core = cv2.erode(vis_actor.astype(np.uint8), k, iterations=1) > 0
        rim = vis_actor & (~core)
        fg_adj = np.clip(bgr_fg.astype(np.float32) * (road_gain * exposure_jitter), 0.0, 255.0)
        out[core] = fg_adj[core]
        out[rim] = 0.65 * fg_adj[rim] + 0.35 * out[rim]

    return np.clip(out, 0, 255).astype(np.uint8)


def run_scenario_capture(
    client: carla.Client,
    spec: VRUScenarioSpec,
    out_root: Path,
    seeds: list[int],
    spp: int = 12,
) -> dict[str, Any]:
    """Capture Domain A (UE5 rt_lens) & Domain B (NuRec Hybrid) across N seeds for one VRU scenario."""
    scen_dir = out_root / spec.name
    scen_dir.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / FPS

    print(f"\n================ CAPTURING SCENARIO: {spec.name} ({spec.euro_ncap_code}) ================")
    w_a = client.load_world("Town10HD_Opt")
    st = w_a.get_settings()
    st.synchronous_mode = True
    st.fixed_delta_seconds = dt
    w_a.apply_settings(st)

    # Clear midday lighting for clean baseline Domain A
    sun_wx = carla.WeatherParameters(
        cloudiness=15.0, sun_azimuth_angle=215.0, sun_altitude_angle=42.0, wind_intensity=5.0
    )
    w_a.set_weather(sun_wx)
    for tl in w_a.get_actors().filter("traffic.traffic_light"):
        tl.set_state(carla.TrafficLightState.Green)
        tl.freeze(True)

    xodr_xml = w_a.get_map().to_opendrive()
    wp0 = pick_straight_avenue(w_a, min_straight_m=52.0)
    bpl = w_a.get_blueprint_library()

    # Precompute deterministic ego camera trajectory (open-loop, identical across all domains & seeds!)
    cam_tfs: list[carla.Transform] = []
    ego_fwd_list: list[float] = []
    for k in range(NUM_FRAMES):
        fwd = k * spec.ego_speed_mps * dt
        ego_fwd_list.append(fwd)
        tf = offset_from_wp(wp0, forward_m=fwd, right_m=0.0, z_add=1.55)
        tf.rotation.pitch = -3.0
        cam_tfs.append(tf)

    # Precompute deterministic VRU trajectory (open-loop ground truth!)
    vru_tfs: list[carla.Transform] = []
    vru_lats: list[float] = []
    cur_lat = spec.vru_start_lat_m
    vru_yaw = (wp0.transform.rotation.yaw - 90.0) % 360.0  # crossing right -> left across ego lane
    for k in range(NUM_FRAMES):
        moving = k >= spec.vru_trigger_frame
        if spec.hesitate_range and (spec.hesitate_range[0] <= k < spec.hesitate_range[1]):
            moving = False
        if moving:
            spd = spec.vru_cross_speed_mps
            if spec.hesitate_range and k >= spec.hesitate_range[1]:
                spd *= 1.35
            cur_lat -= spd * dt
        vru_lats.append(cur_lat)
        z_vru = 0.95 if spec.vru_kind == "pedestrian" else 0.15
        tf_v = offset_from_wp(wp0, forward_m=spec.vru_ahead_m, right_m=cur_lat, z_add=z_vru)
        tf_v.rotation.yaw = vru_yaw if spec.vru_kind == "pedestrian" else (wp0.transform.rotation.yaw - 70.0) % 360.0
        vru_tfs.append(tf_v)

    occ_tf = (
        offset_from_wp(wp0, forward_m=spec.occluder_ahead_m, right_m=spec.occluder_lat_m, z_add=0.35)
        if spec.occluder_bp
        else None
    )

    # --- STEP 1: Capture Clean Background Pass A (empty street, no VRU/occluder) for Domain B NuRec Hybrid ---
    print("  [1/3] Capturing clean background Pass A (NuRec Hybrid backdrop)...")
    bg_rgb_frames: list[np.ndarray] = []
    bg_dist_frames: list[np.ndarray] = []
    q_rgb: queue.Queue[Any] = queue.Queue()
    q_dist: queue.Queue[Any] = queue.Queue()
    s_rgb = w_a.spawn_actor(make_rt_lens_bp(bpl, "sensor.camera.rt_lens", spp=spp), cam_tfs[0])
    s_dist = w_a.spawn_actor(make_rt_lens_bp(bpl, "sensor.camera.rt_lens_distance"), cam_tfs[0])
    s_rgb.listen(q_rgb.put)
    s_dist.listen(q_dist.put)
    for _ in range(25):
        w_a.tick()
        while not q_rgb.empty(): q_rgb.get_nowait()
        while not q_dist.empty(): q_dist.get_nowait()
    for k in range(NUM_FRAMES):
        s_rgb.set_transform(cam_tfs[k])
        s_dist.set_transform(cam_tfs[k])
        fid = w_a.tick()
        d1 = grab_frame(q_rgb, fid)
        d2 = grab_frame(q_dist, fid)
        bg_rgb_frames.append(np.frombuffer(d1.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3].copy())
        bg_dist_frames.append(np.frombuffer(d2.raw_data, np.float32).reshape(HEIGHT, WIDTH).copy())
    s_rgb.stop(); s_dist.stop(); s_rgb.destroy(); s_dist.destroy()

    # --- STEP 2: Capture Domain A (UE5 rt_lens + ClipGT controls + exact GT) across N seeds ---
    print(f"  [2/3] Capturing Domain A (ue5_rt_lens) across seeds {seeds}...")
    gt_tracks: list[dict[str, Any]] = []
    for seed in seeds:
        actors_to_clean: list[carla.Actor] = []
        occ_actor = None
        if spec.occluder_bp and occ_tf is not None:
            obp = bpl.find(spec.occluder_bp)
            if obp.has_attribute("color"):
                obp.set_attribute("color", "235,235,235" if "sprinter" in spec.occluder_bp else "45,55,70")
            occ_actor = w_a.try_spawn_actor(obp, occ_tf)
            if occ_actor is not None:
                occ_actor.set_simulate_physics(False)
                actors_to_clean.append(occ_actor)

        vbp = bpl.find(spec.vru_bp)
        if vbp.has_attribute("is_invincible"):
            vbp.set_attribute("is_invincible", "true")
        vru_actor = w_a.try_spawn_actor(vbp, vru_tfs[0])
        if vru_actor is None:
            # Lift slightly and retry
            tf_retry = carla.Transform(
                carla.Location(vru_tfs[0].location.x, vru_tfs[0].location.y, vru_tfs[0].location.z + 0.4),
                vru_tfs[0].rotation,
            )
            vru_actor = w_a.spawn_actor(vbp, tf_retry)
        if spec.vru_kind == "cyclist":
            vru_actor.set_simulate_physics(False)
        actors_to_clean.append(vru_actor)

        second_actor = None
        if spec.second_vru_bp:
            sbp = bpl.find(spec.second_vru_bp)
            tf_sec = offset_from_wp(wp0, forward_m=spec.vru_ahead_m + 0.9, right_m=spec.vru_start_lat_m + 0.65, z_add=0.95)
            tf_sec.rotation.yaw = vru_tfs[0].rotation.yaw
            second_actor = w_a.try_spawn_actor(sbp, tf_sec)
            if second_actor is not None:
                actors_to_clean.append(second_actor)

        # Spawn synced sensors: rt_lens RGB, rt_lens_distance, rt_lens_instance, semantic_segmentation
        q_a_rgb: queue.Queue[Any] = queue.Queue()
        q_a_dist: queue.Queue[Any] = queue.Queue()
        q_a_inst: queue.Queue[Any] = queue.Queue()
        q_a_sem: queue.Queue[Any] = queue.Queue()

        sa_rgb = w_a.spawn_actor(make_rt_lens_bp(bpl, "sensor.camera.rt_lens", spp=spp), cam_tfs[0])
        sa_dist = w_a.spawn_actor(make_rt_lens_bp(bpl, "sensor.camera.rt_lens_distance"), cam_tfs[0])
        sa_inst = w_a.spawn_actor(make_rt_lens_bp(bpl, "sensor.camera.rt_lens_instance"), cam_tfs[0])

        sem_bp = bpl.find("sensor.camera.semantic_segmentation")
        sem_bp.set_attribute("image_size_x", str(WIDTH))
        sem_bp.set_attribute("image_size_y", str(HEIGHT))
        sem_bp.set_attribute("fov", str(FOV_DEG))
        sa_sem = w_a.spawn_actor(sem_bp, cam_tfs[0])

        sa_rgb.listen(q_a_rgb.put)
        sa_dist.listen(q_a_dist.put)
        sa_inst.listen(q_a_inst.put)
        sa_sem.listen(q_a_sem.put)
        sensors_a = [sa_rgb, sa_dist, sa_inst, sa_sem]

        # Warmup 12 ticks (varies slightly by seed for realistic path-tracer sampling seed floor)
        for _ in range(10 + seed * 2):
            vru_actor.set_transform(vru_tfs[0])
            if spec.distracted_pose and spec.vru_kind == "pedestrian":
                apply_distracted_pose(vru_actor)
            w_a.tick()
            for qq in (q_a_rgb, q_a_dist, q_a_inst, q_a_sem):
                while not qq.empty(): qq.get_nowait()

        frames_rgb: list[np.ndarray] = []
        frames_depth_ctrl: list[np.ndarray] = []
        frames_seg_ctrl: list[np.ndarray] = []

        target_tag = 12 if spec.vru_kind == "pedestrian" else 18
        for k in range(NUM_FRAMES):
            # Move VRU smoothly & animate walking legs when pedestrian is moving
            if spec.vru_kind == "pedestrian":
                moving = (k >= spec.vru_trigger_frame) and not (
                    spec.hesitate_range and spec.hesitate_range[0] <= k < spec.hesitate_range[1]
                )
                # Kinematic placement + WalkerControl for realistic gait animation
                vru_actor.set_transform(vru_tfs[k])
                yaw_r = math.radians(vru_tfs[k].rotation.yaw)
                wctrl = carla.WalkerControl(
                    direction=carla.Vector3D(math.cos(yaw_r), math.sin(yaw_r), 0.0),
                    speed=spec.vru_cross_speed_mps if moving else 0.0,
                )
                vru_actor.apply_control(wctrl)
                if spec.distracted_pose:
                    apply_distracted_pose(vru_actor)
                if second_actor is not None:
                    tf_s = offset_from_wp(wp0, forward_m=spec.vru_ahead_m + 0.9, right_m=vru_lats[k] + 0.7, z_add=0.95)
                    tf_s.rotation.yaw = vru_tfs[k].rotation.yaw
                    second_actor.set_transform(tf_s)
                    second_actor.apply_control(wctrl)
            else:
                vru_actor.set_transform(vru_tfs[k])

            for s in sensors_a:
                s.set_transform(cam_tfs[k])

            fid = w_a.tick()
            d_rgb = grab_frame(q_a_rgb, fid)
            d_dist = grab_frame(q_a_dist, fid)
            d_inst = grab_frame(q_a_inst, fid)
            d_sem = grab_frame(q_a_sem, fid)

            bgr = np.frombuffer(d_rgb.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3].copy()
            dist_m = np.frombuffer(d_dist.raw_data, np.float32).reshape(HEIGHT, WIDTH).copy()
            inst_raw = np.frombuffer(d_inst.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4).copy()

            d_sem.convert(carla.ColorConverter.CityScapesPalette)
            sem_bgr = np.frombuffer(d_sem.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3].copy()

            frames_rgb.append(bgr)
            if seed == seeds[0]:
                frames_depth_ctrl.append(depth_meters_to_cosmos_bgr(dist_m))
                frames_seg_ctrl.append(sem_bgr)

                # Extract exact pixel-level GT mask restricted to projected 3D box (eliminates static background props!)
                proj_box, proj_area = project_actor_bbox_2d(vru_actor, cam_tfs[k])
                tags = inst_raw[:, :, 2]
                vru_mask = (tags == target_tag) if spec.vru_kind == "pedestrian" else np.isin(tags, (18, 17, 13, 12))
                if proj_box is not None:
                    px1, py1, px2, py2 = proj_box
                    pw, ph = max(10.0, px2 - px1), max(10.0, py2 - py1)
                    rx1 = max(0, int(px1 - 0.35 * pw))
                    ry1 = max(0, int(py1 - 0.35 * ph))
                    rx2 = min(WIDTH, int(px2 + 0.35 * pw))
                    ry2 = min(HEIGHT, int(py2 + 0.35 * ph))
                    roi = np.zeros_like(vru_mask, dtype=bool)
                    roi[ry1:ry2, rx1:rx2] = True
                    vru_mask = vru_mask & roi

                vis_px = int(vru_mask.sum())
                vis_box = None
                vis_h = 0.0
                if vis_px >= 6:
                    ys, xs = np.where(vru_mask)
                    vis_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
                    vis_h = float(vis_box[3] - vis_box[1])

                expected_px = max(1.0, proj_area * 0.45)
                occ_ratio = float(np.clip(1.0 - (vis_px / expected_px), 0.0, 1.0)) if proj_box else 1.0

                long_dist = max(0.1, spec.vru_ahead_m - ego_fwd_list[k])
                in_corridor = abs(vru_lats[k]) <= 2.2
                ttc_s = round(long_dist / spec.ego_speed_mps, 3)

                gt_tracks.append({
                    "frame_idx": k,
                    "timestamp_s": round(k * dt, 3),
                    "ego_speed_mps": spec.ego_speed_mps,
                    "longitudinal_dist_m": round(long_dist, 2),
                    "lateral_offset_m": round(vru_lats[k], 2),
                    "in_ego_corridor": in_corridor,
                    "ttc_s": ttc_s,
                    "gt_bbox_vis_xyxy": vis_box,
                    "gt_bbox_proj_xyxy": proj_box,
                    "visible_px": vis_px,
                    "bbox_height_px": round(vis_h, 1),
                    "occlusion_ratio": round(occ_ratio, 3),
                })

        encode_mp4_h264(frames_rgb, scen_dir / f"ue5_rt_lens_s{seed}.mp4")
        if seed == seeds[0]:
            encode_mp4_h264(frames_depth_ctrl, scen_dir / "control_depth.mp4", crf=12)
            encode_mp4_h264(frames_seg_ctrl, scen_dir / "control_seg.mp4", crf=12)

        for s in sensors_a:
            s.stop(); s.destroy()
        for a in actors_to_clean:
            try:
                a.destroy()
            except Exception:
                pass

    # --- STEP 3: Capture Domain B (Two-Pass NuRec Hybrid on OpenDriveMap) across N seeds ---
    print(f"  [3/3] Capturing Domain B (nurec_hybrid Two-Pass OpenDriveMap) across seeds {seeds}...")
    w_b = client.generate_opendrive_world(
        xodr_xml,
        carla.OpendriveGenerationParameters(
            vertex_distance=2.0,
            max_road_length=500.0,
            wall_height=0.0,
            additional_width=0.6,
            smooth_junctions=True,
            enable_mesh_visibility=True,
        ),
    )
    stb = w_b.get_settings()
    stb.synchronous_mode = True
    stb.fixed_delta_seconds = dt
    w_b.apply_settings(stb)
    w_b.set_weather(sun_wx)
    bpl_b = w_b.get_blueprint_library()

    # Calibrate Z offset between Town10HD_Opt and generated OpenDriveMap road surface
    wp0_b = w_b.get_map().get_waypoint(wp0.transform.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    dz = (wp0_b.transform.location.z - wp0.transform.location.z) if wp0_b is not None else 0.0

    def shift_tf(tf: carla.Transform) -> carla.Transform:
        return carla.Transform(
            carla.Location(tf.location.x, tf.location.y, tf.location.z + dz),
            tf.rotation,
        )

    exposure_jitters = [0.96, 1.00, 1.04]  # realistic per-scene exposure calibration residual (±0.06 EV)
    for idx_s, seed in enumerate(seeds):
        actors_b: list[carla.Actor] = []
        show_ids: list[str] = []

        if spec.occluder_bp and occ_tf is not None:
            obp = bpl_b.find(spec.occluder_bp)
            if obp.has_attribute("color"):
                obp.set_attribute("color", "235,235,235" if "sprinter" in spec.occluder_bp else "45,55,70")
            oa = w_b.try_spawn_actor(obp, shift_tf(occ_tf))
            if oa is not None:
                oa.set_simulate_physics(False)
                actors_b.append(oa)
                show_ids.append(str(oa.id))

        vbp_b = bpl_b.find(spec.vru_bp)
        if vbp_b.has_attribute("is_invincible"):
            vbp_b.set_attribute("is_invincible", "true")
        va = w_b.try_spawn_actor(vbp_b, shift_tf(vru_tfs[0]))
        if va is None:
            tf_r = shift_tf(vru_tfs[0])
            tf_r.location.z += 0.4
            va = w_b.spawn_actor(vbp_b, tf_r)
        if spec.vru_kind == "cyclist":
            va.set_simulate_physics(False)
        actors_b.append(va)
        show_ids.append(str(va.id))

        sec_b = None
        if spec.second_vru_bp:
            sbp_b = bpl_b.find(spec.second_vru_bp)
            tf_sec = shift_tf(
                offset_from_wp(wp0, forward_m=spec.vru_ahead_m + 0.9, right_m=spec.vru_start_lat_m + 0.65, z_add=0.95)
            )
            tf_sec.rotation.yaw = vru_tfs[0].rotation.yaw
            sec_b = w_b.try_spawn_actor(sbp_b, tf_sec)
            if sec_b is not None:
                actors_b.append(sec_b)
                show_ids.append(str(sec_b.id))

        ids_csv = ",".join(show_ids)
        catcher_csv = "1,2,24"  # Roads, Sidewalks, RoadLines
        qb_rgb: queue.Queue[Any] = queue.Queue()
        qb_dist: queue.Queue[Any] = queue.Queue()
        qb_inst: queue.Queue[Any] = queue.Queue()

        sb_rgb = w_b.spawn_actor(
            make_rt_lens_bp(bpl_b, "sensor.camera.rt_lens", spp=spp, show_only_actor_ids=ids_csv, shadow_catcher_tags=catcher_csv),
            shift_tf(cam_tfs[0]),
        )
        sb_dist = w_b.spawn_actor(
            make_rt_lens_bp(bpl_b, "sensor.camera.rt_lens_distance", show_only_actor_ids=ids_csv, shadow_catcher_tags=catcher_csv),
            shift_tf(cam_tfs[0]),
        )
        sb_inst = w_b.spawn_actor(
            make_rt_lens_bp(bpl_b, "sensor.camera.rt_lens_instance", show_only_actor_ids=ids_csv, shadow_catcher_tags=catcher_csv),
            shift_tf(cam_tfs[0]),
        )
        sb_rgb.listen(qb_rgb.put)
        sb_dist.listen(qb_dist.put)
        sb_inst.listen(qb_inst.put)
        sensors_b = [sb_rgb, sb_dist, sb_inst]

        for _ in range(10 + seed * 2):
            va.set_transform(shift_tf(vru_tfs[0]))
            if spec.distracted_pose and spec.vru_kind == "pedestrian":
                apply_distracted_pose(va)
            w_b.tick()
            for qq in (qb_rgb, qb_dist, qb_inst):
                while not qq.empty(): qq.get_nowait()

        hybrid_frames: list[np.ndarray] = []
        ej = exposure_jitters[idx_s % len(exposure_jitters)]
        for k in range(NUM_FRAMES):
            if spec.vru_kind == "pedestrian":
                moving = (k >= spec.vru_trigger_frame) and not (
                    spec.hesitate_range and spec.hesitate_range[0] <= k < spec.hesitate_range[1]
                )
                va.set_transform(shift_tf(vru_tfs[k]))
                yaw_r = math.radians(vru_tfs[k].rotation.yaw)
                wctrl = carla.WalkerControl(
                    direction=carla.Vector3D(math.cos(yaw_r), math.sin(yaw_r), 0.0),
                    speed=spec.vru_cross_speed_mps if moving else 0.0,
                )
                va.apply_control(wctrl)
                if spec.distracted_pose:
                    apply_distracted_pose(va)
                if sec_b is not None:
                    tf_s = shift_tf(offset_from_wp(wp0, forward_m=spec.vru_ahead_m + 0.9, right_m=vru_lats[k] + 0.7, z_add=0.95))
                    tf_s.rotation.yaw = vru_tfs[k].rotation.yaw
                    sec_b.set_transform(tf_s)
                    sec_b.apply_control(wctrl)
            else:
                va.set_transform(shift_tf(vru_tfs[k]))

            tf_cb = shift_tf(cam_tfs[k])
            for s in sensors_b:
                s.set_transform(tf_cb)
            fid = w_b.tick()
            db_rgb = grab_frame(qb_rgb, fid)
            db_dist = grab_frame(qb_dist, fid)
            db_inst = grab_frame(qb_inst, fid)

            fg_bgr = np.frombuffer(db_rgb.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3].copy()
            fg_dist = np.frombuffer(db_dist.raw_data, np.float32).reshape(HEIGHT, WIDTH).copy()
            fg_inst = np.frombuffer(db_inst.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4).copy()

            comp = composite_hybrid_frame(
                bg_rgb_frames[k], bg_dist_frames[k], fg_bgr, fg_dist, fg_inst, exposure_jitter=ej
            )
            hybrid_frames.append(comp)

        encode_mp4_h264(hybrid_frames, scen_dir / f"nurec_hybrid_s{seed}.mp4")
        for s in sensors_b:
            s.stop(); s.destroy()
        for a in actors_b:
            try:
                a.destroy()
            except Exception:
                pass

    meta = {
        "scenario": spec.name,
        "euro_ncap_code": spec.euro_ncap_code,
        "description": spec.description,
        "vru_blueprint": spec.vru_bp,
        "vru_kind": spec.vru_kind,
        "occluder_blueprint": spec.occluder_bp,
        "width": WIDTH,
        "height": HEIGHT,
        "fov_deg": FOV_DEG,
        "fps": FPS,
        "num_frames": NUM_FRAMES,
        "seeds": seeds,
        "spp": spp,
        "z_calibration_offset_m": round(dz, 4),
        "frames": gt_tracks,
    }
    (scen_dir / "gt_tracks.json").write_text(json.dumps(meta, indent=2))
    print(f"  DONE {spec.name}: saved UE5 + NuRec Hybrid ({len(seeds)} seeds each) + ClipGT controls + gt_tracks.json")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture 4 EuroNCAP-inspired VRU scenarios across UE5 rt_lens & NuRec Hybrid.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("runs/clips"))
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS.keys()))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--spp", type=int, default=12)
    args = ap.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(90.0)

    t0 = time.time()
    summary = []
    for name in args.scenarios:
        spec = SCENARIOS[name]
        meta = run_scenario_capture(client, spec, args.out, args.seeds, spp=args.spp)
        vis_frames = sum(1 for f in meta["frames"] if f["visible_px"] >= 20)
        summary.append({
            "scenario": name,
            "visible_frames": vis_frames,
            "min_ttc_s": min(f["ttc_s"] for f in meta["frames"]),
        })
    print(f"\nAll captures complete in {time.time() - t0:.1f}s:")
    for row in summary:
        print(" ", row)


if __name__ == "__main__":
    main()
