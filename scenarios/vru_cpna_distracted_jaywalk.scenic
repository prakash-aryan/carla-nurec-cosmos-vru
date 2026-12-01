"""EuroNCAP CPNA-25 inspired scenario: distracted adult jaywalking with mid-lane hesitation."""
param map = localPath('Town10HD_Opt.xodr')
param carla_map = 'Town10HD_Opt'
param weather = 'ClearNoon'
param time_step = 1.0 / 15.0

model scenic.simulators.carla.model

EGO_SPEED = Range(6.5, 8.0)
WALK_SPEED = Range(1.3, 1.8)
TRIGGER_DIST = Range(16.0, 21.0)
HESITATE_STEPS = DiscreteRange(8, 16)

behavior EgoCruise(target_speed):
    do FollowLaneBehavior(target_speed=target_speed)

behavior HesitatingJaywalk(ego_ref, walk_speed, trigger_dist, pause_steps):
    while (distance from self to ego_ref) > trigger_dist:
        take SetWalkingSpeedAction(0.0)
        wait
    for _ in range(14):
        take SetWalkingSpeedAction(walk_speed)
        wait
    for _ in range(pause_steps):
        take SetWalkingSpeedAction(0.0)
        wait
    while True:
        take SetWalkingSpeedAction(walk_speed * 1.35)
        wait

lane = Uniform(*network.lanes)
ego_spot = new OrientedPoint on lane.centerline
ego = new Car at ego_spot,
    with blueprint 'vehicle.kia.niro',
    with behavior EgoCruise(EGO_SPEED)

ped_spot = new OrientedPoint following roadDirection from ego_spot for Range(23.0, 28.0)
ped = new Pedestrian at ped_spot offset by (2.8 @ 0),
    facing (ped_spot.heading + 90 deg),
    with blueprint 'walker.pedestrian.0017',
    with regionContainedIn None,
    with behavior HesitatingJaywalk(ego, WALK_SPEED, TRIGGER_DIST, HESITATE_STEPS)

terminate when (distance from ego to ego_spot) > 35.0
