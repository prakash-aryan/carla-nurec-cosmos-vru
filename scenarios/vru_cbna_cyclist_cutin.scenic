"""EuroNCAP CBNA inspired scenario: cyclist emerging past parked SUV into ego lane."""
param map = localPath('Town10HD_Opt.xodr')
param carla_map = 'Town10HD_Opt'
param weather = 'ClearNoon'
param time_step = 1.0 / 15.0

model scenic.simulators.carla.model

EGO_SPEED = Range(7.5, 9.5)
BIKE_SPEED = Range(3.5, 4.8)
TRIGGER_DIST = Range(16.0, 22.0)

behavior EgoCruise(target_speed):
    do FollowLaneBehavior(target_speed=target_speed)

behavior CyclistEmerge(ego_ref, bike_speed, trigger_dist):
    while (distance from self to ego_ref) > trigger_dist:
        take SetThrottleAction(0.0), SetBrakeAction(1.0)
        wait
    do FollowLaneBehavior(target_speed=bike_speed)

lane = Uniform(*network.lanes)
ego_spot = new OrientedPoint on lane.centerline
ego = new Car at ego_spot,
    with blueprint 'vehicle.dodge.charger',
    with behavior EgoCruise(EGO_SPEED)

occluder_spot = new OrientedPoint following roadDirection from ego_spot for Range(21.0, 25.0)
occluder = new Car at occluder_spot offset by (2.5 @ 0),
    facing occluder_spot.heading,
    with blueprint 'vehicle.nissan.patrol',
    with regionContainedIn None

bike_spot = new OrientedPoint following roadDirection from occluder_spot for 4.5
cyclist = new Car at bike_spot offset by (2.0 @ 0),
    facing (bike_spot.heading + 65 deg),
    with blueprint 'vehicle.bh.crossbike',
    with regionContainedIn None,
    with behavior CyclistEmerge(ego, BIKE_SPEED, TRIGGER_DIST)

terminate when (distance from ego to ego_spot) > 36.0
