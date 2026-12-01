"""EuroNCAP CPNC-50 inspired scenario: occluded child pedestrian darting out from behind a parked van."""
param map = localPath('Town10HD_Opt.xodr')
param carla_map = 'Town10HD_Opt'
param weather = 'ClearNoon'
param time_step = 1.0 / 15.0

model scenic.simulators.carla.model

EGO_SPEED = Range(7.0, 9.0)
CHILD_SPEED = Range(2.2, 3.0)
TRIGGER_DIST = Range(13.0, 18.0)

behavior EgoCruise(target_speed):
    do FollowLaneBehavior(target_speed=target_speed)

behavior OccludedDartOut(ego_ref, walk_speed, trigger_dist):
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

occluder_spot = new OrientedPoint following roadDirection from ego_spot for Range(22.0, 26.0)
occluder = new Car at occluder_spot offset by (2.4 @ 0),
    facing occluder_spot.heading,
    with blueprint 'vehicle.sprinter.mercedes',
    with regionContainedIn None

child_spot = new OrientedPoint following roadDirection from occluder_spot for 3.6
child = new Pedestrian at child_spot offset by (2.7 @ 0),
    facing (child_spot.heading + 90 deg),
    with blueprint 'walker.pedestrian.0049',
    with regionContainedIn None,
    with behavior OccludedDartOut(ego, CHILD_SPEED, TRIGGER_DIST)

require (distance from ego to occluder) > 18.0
terminate when (distance from ego to ego_spot) > 35.0
