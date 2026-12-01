"""Slow-moving VRU (wheelchair-eligible / assisted adult) crossing near curbside occluder."""
param map = localPath('Town10HD_Opt.xodr')
param carla_map = 'Town10HD_Opt'
param weather = 'ClearNoon'
param time_step = 1.0 / 15.0

model scenic.simulators.carla.model

EGO_SPEED = Range(6.0, 7.5)
VRU_SPEED = Range(0.85, 1.25)
TRIGGER_DIST = Range(18.0, 23.0)

behavior EgoCruise(target_speed):
    do FollowLaneBehavior(target_speed=target_speed)

behavior SlowVRUCrossing(ego_ref, walk_speed, trigger_dist):
    while (distance from self to ego_ref) > trigger_dist:
        take SetWalkingSpeedAction(0.0)
        wait
    while True:
        take SetWalkingSpeedAction(walk_speed)
        wait

lane = Uniform(*network.lanes)
ego_spot = new OrientedPoint on lane.centerline
ego = new Car at ego_spot,
    with blueprint 'vehicle.lincoln.mkz',
    with behavior EgoCruise(EGO_SPEED)

occluder_spot = new OrientedPoint following roadDirection from ego_spot for Range(20.0, 24.0)
occluder = new Car at occluder_spot offset by (2.6 @ 0),
    facing occluder_spot.heading,
    with blueprint 'vehicle.nissan.patrol',
    with regionContainedIn None

vru_spot = new OrientedPoint following roadDirection from occluder_spot for 4.2
vru = new Pedestrian at vru_spot offset by (2.4 @ 0),
    facing (vru_spot.heading + 90 deg),
    with blueprint 'walker.pedestrian.0025',
    with regionContainedIn None,
    with behavior SlowVRUCrossing(ego, VRU_SPEED, TRIGGER_DIST)

terminate when (distance from ego to ego_spot) > 35.0
