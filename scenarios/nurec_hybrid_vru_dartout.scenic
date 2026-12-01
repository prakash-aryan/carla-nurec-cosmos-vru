"""Drop-in NuRec Hybrid Scenic scenario for CARLA 1.0 hybrid_run.py --scenic.

Usage (requires an accepted NVIDIA NuRec .usdz scene or open-license 3DGUT .usdz):
    python $CARLA_ROOT/PythonAPI/examples/nvidia/nurec/hybrid/hybrid_run.py \
        --scene <scene_uuid> --out /runs/vru_dartout \
        --scenic /path/to/scenarios/nurec_hybrid_vru_dartout.scenic

Vulnerable road user dart-out scenario for CARLA 1.0 hybrid_run.py --scenic.
"""
model scenic.simulators.carla.model
from nurec_lib import *

param ego_x = 0.0
param ego_y = 0.0
param ego_heading = 0.0
param clip_end_x = 0.0
param clip_end_y = 0.0
param ego_speed_kmh = 28.0
param vru_blueprint = 'walker.pedestrian.0049'
param occluder_ahead_m = 24.0
param trigger_dist_m = 16.0
param vru_speed_mps = 2.4

behavior VruDartOut(ego_ref, walk_speed, trigger_dist):
    while (distance from self to ego_ref) > trigger_dist:
        take SetWalkingSpeedAction(0.0)
        wait
    while True:
        take SetWalkingSpeedAction(walk_speed)
        wait

EGO_START = new OrientedPoint at (globalParameters.ego_x @ globalParameters.ego_y),
    facing globalParameters.ego_heading

ego = new Car at EGO_START,
    facing EGO_START.heading,
    with blueprint 'vehicle.lincoln.mkz',
    with color '220,225,230',
    with speed (globalParameters.ego_speed_kmh / 3.6),
    with behavior LaneKeep(globalParameters.ego_speed_kmh / 3.6)

OCC_PT = new OrientedPoint following roadDirection from EGO_START for globalParameters.occluder_ahead_m
occluder = new Car at OCC_PT offset by (2.4 @ 0),
    facing OCC_PT.heading,
    with blueprint 'vehicle.sprinter.mercedes',
    with color '235,235,235',
    with regionContainedIn None,
    with behavior Stop()

VRU_PT = new OrientedPoint following roadDirection from OCC_PT for 3.5
child = new Pedestrian at VRU_PT offset by (2.6 @ 0),
    facing (VRU_PT.heading + 90 deg),
    with blueprint globalParameters.vru_blueprint,
    with regionContainedIn None,
    with behavior VruDartOut(ego, globalParameters.vru_speed_mps, globalParameters.trigger_dist_m)

terminate when reached_point(ego, globalParameters.clip_end_x, globalParameters.clip_end_y, margin=6.0)
terminate after 15 seconds
