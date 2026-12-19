"""The skills for pouring onto the balance, one environment per skill.

  place     put the empty beaker on the balance
  look      move the wrist camera to the display
  ready     move the arm to the start pose of the pouring
  pour      grasp the beaker with the beads, pour 100 ml into the one on the balance, turn it upright again
  return    put it back on the table
Each skill starts where the one before ended (reset_from_states).
"""
import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from . import balance, mdp, pour_mdp, weigh_mdp
from .cart_scene import BEAKER_500_CFG, BEAKER_500_HEIGHT, CartSceneCfg
from .lift_env_cfg import ARM, TerminationsCfg, UR7eBeakerLiftEnvCfg
from .pick_place_env_cfg import SPOT
from .pour_env_cfg import PourActionsCfg, PourObservationsCfg, PourRewardsCfg
from .robot import FLANGE_BODY
from .side_grasp_env_cfg import START_POSE, SideRewardsCfg
from .pour_scene import BEADS, BEAD_MASS, hollow_beaker
from .weigh_scene import EMPTY, FULL, WeighCameraSceneCfg, WeighSceneCfg

# random start places: x range, y range (m, from the robot base)
PLACES = {"empty": ((0.50, 0.62), (0.00, 0.06)), "full": ((0.50, 0.62), (0.22, 0.28)), "balance": ((0.57, 0.61), (-0.23, -0.19))}
# start pose: horizontal gripper above the balance. It is the start pose of the side grasp project with the first joint turned by 22 deg.
# Without the turn the gripper starts right above the empty beaker and comes down onto its rim.
HOME = (START_POSE["shoulder_pan_joint"] - math.radians(22), *list(START_POSE.values())[1:])
CARRY_HEIGHT = 0.12  # m, beaker bottom above the table, 8 cm above the plate


def cylinder(name, pos, mass):
    """Closed cylinder instead of the hollow beaker, simulates faster."""
    cfg = BEAKER_500_CFG.replace(prim_path="{ENV_REGEX_NS}/" + name)
    cfg.init_state.pos = pos
    cfg.spawn.mass_props.mass = mass
    return cfg


def speed_up(cfg):
    """Settings that all skills share."""
    cfg.decimation = 4  # 25 actions per second
    cfg.sim.render_interval = cfg.decimation
    cfg.sim.physx.gpu_total_aggregate_pairs_capacity = 128 * 1024
    cfg.sim.physx.gpu_max_rigid_contact_count = 2**22
    cfg.sim.physx.gpu_max_rigid_patch_count = 2**19
    cfg.observations.policy.joint_vel.clip = (-6.0, 6.0)
    cfg.scene.robot.init_state.joint_pos.update(START_POSE)


# ---------- place: the empty beaker onto the balance ----------

@configclass
class PlaceSceneCfg(CartSceneCfg):
    """object = empty beaker, other = the beaker with the beads."""

    object = hollow_beaker("Object", EMPTY)  # the one it grasps is the real shape, with a closed cylinder it failed more often later
    other = cylinder("Other", FULL, 0.41)
    balance = balance.balance_cfg()
    barrier = None
    barrier_contact = None


@configclass
class PlateCommandsCfg:
    object_pose = weigh_mdp.PlateCommandCfg(
        asset_name="robot", body_name=FLANGE_BODY, resampling_time_range=(1000.0, 1000.0), debug_vis=False,
        ranges=weigh_mdp.PlateCommandCfg.Ranges(pos_x=(0, 0), pos_y=(0, 0), pos_z=(0, 0), roll=(0, 0), pitch=(0, 0), yaw=(0, 0)),
    )


@configclass
class PlaceRewardsCfg(SideRewardsCfg):
    # the side grasp rewards, but the beaker ends up on the plate and not on the table
    lifted = RewTerm(func=mdp.side_lifted, weight=15.0, params={"minimal_height": CARRY_HEIGHT, **SPOT})
    transport = RewTerm(func=mdp.side_transport_linear, weight=25.0, params={"minimal_height": CARRY_HEIGHT, **SPOT})
    transport_fine = RewTerm(func=mdp.side_transport, weight=10.0, params={"std": 0.1, "minimal_height": CARRY_HEIGHT, **SPOT})
    too_low = RewTerm(func=weigh_mdp.too_low, weight=-20.0, params=SPOT)
    lowered = RewTerm(func=mdp.beaker_lowered, weight=45.0, params={"std": 0.02, "support": balance.HEIGHT, **SPOT})
    released = RewTerm(func=mdp.beaker_released, weight=20.0, params={"std": 0.02, "support": balance.HEIGHT, **SPOT})
    placed = RewTerm(func=mdp.beaker_placed, weight=30.0, params={"support": balance.HEIGHT, "xy_threshold": 0.015, **SPOT})
    retreat = RewTerm(func=weigh_mdp.retreated, weight=50.0, params={"support": balance.HEIGHT, **SPOT})
    push_balance = RewTerm(func=weigh_mdp.push_distance, weight=-200.0, params={"name": "balance"})  # -2 for 1 cm
    gripper_closed_action = RewTerm(func=mdp.gripper_action_excess, weight=-10.0, params={"sign": -1.0})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-2)


@configclass
class PlaceTerminationsCfg(TerminationsCfg):
    other_pushed = DoneTerm(func=weigh_mdp.pushed, params={"name": "other", "distance": 0.02})
    balance_pushed = DoneTerm(func=weigh_mdp.pushed, params={"name": "balance", "distance": 0.04})


@configclass
class PlaceEventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_table = EventTerm(
        func=weigh_mdp.reset_table, mode="reset",
        params={"places": {"object": PLACES["empty"], "other": PLACES["full"], "balance": PLACES["balance"]}, "home": HOME},
    )


@configclass
class WeighPlaceEnvCfg(UR7eBeakerLiftEnvCfg):
    scene: PlaceSceneCfg = PlaceSceneCfg(num_envs=1024, env_spacing=3.0)
    actions: PourActionsCfg = PourActionsCfg()  # the same for all skills
    commands: PlateCommandsCfg = PlateCommandsCfg()
    rewards: PlaceRewardsCfg = PlaceRewardsCfg()
    terminations: PlaceTerminationsCfg = PlaceTerminationsCfg()
    events: PlaceEventCfg = PlaceEventCfg()
    curriculum = None

    def __post_init__(self):
        super().__post_init__()
        speed_up(self)
        self.episode_length_s = 16.0


# ---------- look: wrist camera to the display ----------

@configclass
class LookObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ARM})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ARM})
        gripper = ObsTerm(func=mdp.gripper_pos)
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b)
        on_balance = ObsTerm(func=mdp.object_pos_b, params={"object_cfg": SceneEntityCfg("receiver")})
        beads_beaker = ObsTerm(func=mdp.object_pos_b, params={"object_cfg": SceneEntityCfg("object")})
        display = ObsTerm(func=weigh_mdp.display_pos)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class LookSceneCfg(CartSceneCfg):
    """object = beaker with beads, receiver = the one on the balance."""

    object = cylinder("Object", FULL, 0.41)
    receiver = cylinder("Receiver", EMPTY, 0.16)
    balance = balance.balance_cfg()
    barrier = None
    barrier_contact = None


@configclass
class LookRewardsCfg:
    position = RewTerm(func=weigh_mdp.view_position, weight=2.0, params={"std": 0.3})
    position_fine = RewTerm(func=weigh_mdp.view_position, weight=4.0, params={"std": 0.05})
    turned = RewTerm(func=weigh_mdp.view_turned, weight=12.0)
    rotation = RewTerm(func=weigh_mdp.view_rotation, weight=4.0, params={"std": 0.5})
    rotation_fine = RewTerm(func=weigh_mdp.view_rotation, weight=4.0, params={"std": 0.1, "near": 0.1})
    seen = RewTerm(func=weigh_mdp.sees_display_bonus, weight=10.0)
    push_beaker = RewTerm(func=weigh_mdp.push_distance, weight=-200.0, params={"name": "receiver"})
    push_other = RewTerm(func=weigh_mdp.push_distance, weight=-200.0, params={"name": "object"})
    gripper_closed_action = RewTerm(func=mdp.gripper_action_excess, weight=-2.0, params={"sign": -1.0, "limit": 0.0})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-5e-3)
    joint_vel = RewTerm(func=mdp.joint_vel_l2_capped, weight=-1e-3, params={"asset_cfg": ARM})


@configclass
class LookTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    beaker_pushed = DoneTerm(func=weigh_mdp.pushed, params={"name": "receiver", "distance": 0.015})
    other_pushed = DoneTerm(func=weigh_mdp.pushed, params={"name": "object", "distance": 0.02})
    balance_pushed = DoneTerm(func=weigh_mdp.pushed, params={"name": "balance", "distance": 0.02})


@configclass
class LookEventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_table = EventTerm(
        func=weigh_mdp.reset_from_states, mode="reset",
        params={
            # it looks twice: after putting the empty beaker on the balance and after putting the other beaker back
            "files": ["weigh_after_place.pt", "weigh_after_return.pt"],
            "names": [{"receiver": "object", "object": "other", "balance": "balance"}, {"receiver": "receiver", "object": "object", "balance": "balance"}],
            "joint_speed": 0.2,
        },
    )


@configclass
class WeighLookEnvCfg(UR7eBeakerLiftEnvCfg):
    scene: LookSceneCfg = LookSceneCfg(num_envs=2048, env_spacing=3.0)
    observations: LookObservationsCfg = LookObservationsCfg()
    actions: PourActionsCfg = PourActionsCfg()
    commands = None
    rewards: LookRewardsCfg = LookRewardsCfg()
    terminations: LookTerminationsCfg = LookTerminationsCfg()
    events: LookEventCfg = LookEventCfg()
    curriculum = None

    def __post_init__(self):
        super().__post_init__()
        speed_up(self)
        self.episode_length_s = 10.0


# ---------- ready: to the start pose of the pouring ----------

@configclass
class ReadyRewardsCfg:
    near = RewTerm(func=weigh_mdp.near_start_pose, weight=2.0, params={"std": 1.0})
    near_fine = RewTerm(func=weigh_mdp.near_start_pose, weight=4.0, params={"std": 0.1})
    there = RewTerm(func=weigh_mdp.at_start_pose_bonus, weight=6.0)
    push_beaker = RewTerm(func=weigh_mdp.push_distance, weight=-200.0, params={"name": "receiver"})
    push_other = RewTerm(func=weigh_mdp.push_distance, weight=-200.0, params={"name": "object"})
    gripper_closed_action = RewTerm(func=mdp.gripper_action_excess, weight=-2.0, params={"sign": -1.0, "limit": 0.0})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-5e-3)
    joint_vel = RewTerm(func=mdp.joint_vel_l2_capped, weight=-1e-3, params={"asset_cfg": ARM})


@configclass
class ReadyEventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_table = EventTerm(
        func=weigh_mdp.reset_from_states, mode="reset",
        params={"files": ["weigh_after_look.pt"], "names": {"object": "object", "receiver": "receiver", "balance": "balance"}},
    )


@configclass
class WeighReadyEnvCfg(WeighLookEnvCfg):
    rewards: ReadyRewardsCfg = ReadyRewardsCfg()
    events: ReadyEventCfg = ReadyEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 8.0


# ---------- pour: 100 ml from the beaker with the beads into the one on the balance ----------

POUR_HEIGHT = {"carry_height": 0.14 + balance.HEIGHT}


@configclass
class WeighPourRewardsCfg(PourRewardsCfg):
    # the rewards of the pouring project, everything 39 mm higher
    lifted = RewTerm(func=pour_mdp.lifted, weight=15.0, params=POUR_HEIGHT)
    to_receiver = RewTerm(func=pour_mdp.to_receiver, weight=40.0, params=POUR_HEIGHT)
    near_receiver = RewTerm(func=pour_mdp.at_receiver, weight=20.0, params={"std": 0.15, **POUR_HEIGHT})
    at_receiver = RewTerm(func=pour_mdp.at_receiver, weight=10.0, params=POUR_HEIGHT)
    tilting = RewTerm(func=pour_mdp.tilting, weight=60.0, params=POUR_HEIGHT)
    back_upright = RewTerm(func=pour_mdp.back_upright, weight=80.0, params=POUR_HEIGHT)
    pitched = RewTerm(func=weigh_mdp.pitched, weight=-150.0)  # -10 at 15 deg


@configclass
class WeighPourTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    beaker_fell = DoneTerm(func=pour_mdp.source_fell)
    receiver_pushed = DoneTerm(func=weigh_mdp.pushed, params={"name": "receiver", "distance": 0.03})
    balance_pushed = DoneTerm(func=weigh_mdp.pushed, params={"name": "balance", "distance": 0.03})


SAME = {"object": "object", "receiver": "receiver", "balance": "balance"}


@configclass
class WeighPourEventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_table = EventTerm(
        func=weigh_mdp.reset_from_states, mode="reset", params={"files": ["weigh_after_ready.pt"], "names": SAME, "filled": "object"}
    )


@configclass
class WeighPourEnvCfg(UR7eBeakerLiftEnvCfg):
    scene: WeighSceneCfg = WeighSceneCfg(num_envs=1024, env_spacing=3.0)
    observations: PourObservationsCfg = PourObservationsCfg()
    actions: PourActionsCfg = PourActionsCfg()
    commands = None
    rewards: WeighPourRewardsCfg = WeighPourRewardsCfg()
    terminations: WeighPourTerminationsCfg = WeighPourTerminationsCfg()
    events: WeighPourEventCfg = WeighPourEventCfg()
    curriculum = None

    def __post_init__(self):
        super().__post_init__()
        speed_up(self)
        self.episode_length_s = 22.0


@configclass
class PourDryWeighSceneCfg(LookSceneCfg):
    """Without beads. The beaker on the balance can't be touched, see PourDrySceneCfg."""

    def __post_init__(self):
        super().__post_init__()
        self.receiver.spawn.rigid_props.kinematic_enabled = True
        self.receiver.spawn.collision_props.collision_enabled = False


@configclass
class WeighPourDryEventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_table = EventTerm(func=weigh_mdp.reset_table, mode="reset", params={
        "places": {"object": PLACES["full"], "balance": PLACES["balance"]}, "home": tuple(START_POSE.values()), "joint_noise": 0.06})
    reset_receiver = EventTerm(func=weigh_mdp.stand_on_balance, mode="reset", params={"name": "receiver"})


@configclass
class WeighPourDryEnvCfg(WeighPourEnvCfg):
    """First stage: grasp, lift higher, carry and tilt without beads. From the start pose, like the pouring project."""

    scene: PourDryWeighSceneCfg = PourDryWeighSceneCfg(num_envs=2048, env_spacing=3.0)
    events: WeighPourDryEventCfg = WeighPourDryEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.fill.noise = UniformNoiseCfg(n_min=-0.5, n_max=0.5)


@configclass
class WeighPourBeadsEventCfg(WeighPourDryEventCfg):
    reset_beads = EventTerm(func=weigh_mdp.reset_beads, mode="reset", params={"name": "object"})


@configclass
class WeighPourBeadsEnvCfg(WeighPourEnvCfg):
    """Second stage: with beads, still from the start pose. WeighPourEnvCfg starts where "ready" really ended."""

    events: WeighPourBeadsEventCfg = WeighPourBeadsEventCfg()


# ---------- return: the beaker with the rest of the beads back on the table ----------

@configclass
class ReturnSceneCfg(LookSceneCfg):
    object = hollow_beaker("Object", FULL)

    def __post_init__(self):
        super().__post_init__()
        self.object.spawn.mass_props.mass = 0.16 + (BEADS - pour_mdp.TARGET) * BEAD_MASS


@configclass
class ReturnRewardsCfg(SideRewardsCfg):
    retreat = RewTerm(func=weigh_mdp.retreated, weight=50.0, params=SPOT)
    still_holding = RewTerm(func=weigh_mdp.still_holding, weight=-40.0, params=SPOT)
    loose_in_air = RewTerm(func=weigh_mdp.loose_in_air, weight=-100.0)
    low_beside = RewTerm(func=weigh_mdp.low_beside, weight=-60.0)
    push_beaker = RewTerm(func=weigh_mdp.push_distance, weight=-200.0, params={"name": "receiver"})
    gripper_closed_action = RewTerm(func=mdp.gripper_action_excess, weight=-10.0, params={"sign": -1.0, "limit": 0.6})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-2)


@configclass
class ReturnTerminationsCfg(TerminationsCfg):
    open_in_air = DoneTerm(func=weigh_mdp.open_in_air)
    beaker_pushed = DoneTerm(func=weigh_mdp.pushed, params={"name": "receiver", "distance": 0.015})
    balance_pushed = DoneTerm(func=weigh_mdp.pushed, params={"name": "balance", "distance": 0.02})


@configclass
class ReturnEventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_table = EventTerm(func=weigh_mdp.reset_from_states, mode="reset", params={"files": ["weigh_after_pour.pt"], "names": SAME, "joint_noise": 0.0, "joint_speed": 0.3})


@configclass
class WeighReturnEnvCfg(UR7eBeakerLiftEnvCfg):
    scene: ReturnSceneCfg = ReturnSceneCfg(num_envs=1024, env_spacing=3.0)
    actions: PourActionsCfg = PourActionsCfg()
    rewards: ReturnRewardsCfg = ReturnRewardsCfg()
    terminations: ReturnTerminationsCfg = ReturnTerminationsCfg()
    events: ReturnEventCfg = ReturnEventCfg()
    curriculum = None

    def __post_init__(self):
        super().__post_init__()
        speed_up(self)
        self.episode_length_s = 14.0
        self.commands.object_pose.resampling_time_range = (1000.0, 1000.0)
        self.commands.object_pose.debug_vis = False
        r = self.commands.object_pose.ranges
        r.pos_x, r.pos_y = PLACES["full"]
        r.pos_z = (BEAKER_500_HEIGHT / 2, BEAKER_500_HEIGHT / 2)


@configclass
class WeighPlaceEnvCfg_PLAY(WeighPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16


@configclass
class WeighLookEnvCfg_PLAY(WeighLookEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16


@configclass
class WeighReadyEnvCfg_PLAY(WeighReadyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16


@configclass
class WeighPourEnvCfg_PLAY(WeighPourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16


@configclass
class WeighPourDryEnvCfg_PLAY(WeighPourDryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16


@configclass
class WeighReturnEnvCfg_PLAY(WeighReturnEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16


# ---------- everything together, for scripts/weigh_run.py ----------

def _skill_obs(beaker, command):
    """Observations of a skill that moves one beaker to a target, in the order of the training."""
    @configclass
    class Group(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ARM})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ARM}, clip=(-6.0, 6.0))
        gripper = ObsTerm(func=mdp.gripper_pos)
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b)
        beaker_pos = ObsTerm(func=mdp.object_pos_b, params={"object_cfg": SceneEntityCfg(beaker)})
        target = ObsTerm(func=mdp.generated_commands, params={"command_name": command})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    return Group()


def _quiet(group):
    group.enable_corruption = False
    group.joint_vel.clip = (-6.0, 6.0)
    return group


@configclass
class AllObservationsCfg:
    place: ObsGroup = _skill_obs("receiver", "plate")
    look: ObsGroup = _quiet(LookObservationsCfg.PolicyCfg())
    pour: ObsGroup = _quiet(PourObservationsCfg.PolicyCfg())
    put_back: ObsGroup = _skill_obs("object", "spot")


@configclass
class AllCommandsCfg:
    plate = PlateCommandsCfg().object_pose
    spot = mdp.UniformPoseCommandCfg(
        asset_name="robot", body_name=FLANGE_BODY, resampling_time_range=(1000.0, 1000.0), debug_vis=False,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=PLACES["full"][0], pos_y=PLACES["full"][1], pos_z=(BEAKER_500_HEIGHT / 2, BEAKER_500_HEIGHT / 2),
            roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0),
        ),
    )


@configclass
class AllRewardsCfg:
    pass


@configclass
class AllTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class AllEventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_table = EventTerm(
        func=weigh_mdp.reset_table, mode="reset",
        params={"places": {"receiver": PLACES["empty"], "object": PLACES["full"], "balance": PLACES["balance"]}, "filled": "object", "home": HOME},
    )


@configclass
class WeighAllEnvCfg(UR7eBeakerLiftEnvCfg):
    """Without cameras, for many runs at the same time."""

    scene: WeighSceneCfg = WeighSceneCfg(num_envs=100, env_spacing=3.0)
    observations: AllObservationsCfg = AllObservationsCfg()
    actions: PourActionsCfg = PourActionsCfg()
    commands: AllCommandsCfg = AllCommandsCfg()
    rewards: AllRewardsCfg = AllRewardsCfg()
    terminations: AllTerminationsCfg = AllTerminationsCfg()
    events: AllEventCfg = AllEventCfg()
    curriculum = None

    def __post_init__(self):
        self.observations.policy = self.observations.look  # only for speed_up
        super().__post_init__()
        speed_up(self)
        self.observations.policy = None
        self.episode_length_s = 1000.0  # the behavior tree decides when it ends


@configclass
class WeighAllEnvCfg_PLAY(WeighAllEnvCfg):
    scene: WeighCameraSceneCfg = WeighCameraSceneCfg(num_envs=1, env_spacing=5.0)

    def __post_init__(self):
        super().__post_init__()
        self.sim.render.enable_translucency = True
        self.sim.render.enable_reflections = True


@configclass
class WeighPourBeadsEnvCfg_PLAY(WeighPourBeadsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
