"""Ridgeback + Panda: takes a tube out of a rack on one bench, drives 1.8 m and puts it into a given hole on the other bench."""
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mobile_mdp as mdp
from .mobile_scene import BENCH, MobileCameraSceneCfg, MobileSceneCfg

START = (0.62, 0.0, BENCH + 0.25)  # tool, relative to the base
WORKSPACE = ((0.50, -0.30, BENCH + 0.095), (0.95, 0.30, BENCH + 0.35))


@configclass
class ActionsCfg:
    base = mdp.BaseVelocityActionCfg(asset_name="robot")
    arm = mdp.MobileToolVelocityActionCfg(
        asset_name="robot", joint_names=["panda_joint.*"], body_name="panda_hand",
        body_offset=mdp.MobileToolVelocityActionCfg.OffsetCfg(pos=(0.0, 0.0, mdp.TOOL)), start=START, workspace=WORKSPACE,
    )
    gripper = mdp.BinaryJointPositionActionCfg(
        asset_name="robot", joint_names=["panda_finger_joint.*"],
        open_command_expr={"panda_finger_joint.*": 0.04}, close_command_expr={"panda_finger_joint.*": 0.0},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_pos = ObsTerm(func=mdp.base_pos)
        base_velocity = ObsTerm(func=mdp.base_velocity)
        tool_from_base = ObsTerm(func=mdp.tool_from_base)
        tool_velocity = ObsTerm(func=mdp.tool_velocity)
        fingers = ObsTerm(func=mdp.fingers)
        tube_from_base = ObsTerm(func=mdp.tube_from_base)
        hole_from_base = ObsTerm(func=mdp.hole_from_base)
        cap_from_tool = ObsTerm(func=mdp.cap_from_tool)
        tube_axis = ObsTerm(func=mdp.tube_axis)
        lifted = ObsTerm(func=mdp.lifted_flag)
        hole_from_tube = ObsTerm(func=mdp.hole_from_tube)
        cap_close = ObsTerm(func=mdp.magnified, params={"of": mdp.cap_from_tool})
        hole_close = ObsTerm(func=mdp.magnified, params={"of": mdp.hole_from_tube})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_racks = EventTerm(func=mdp.reset_racks, mode="reset", params={"shift": (0.04, 0.15)})
    reset_base = EventTerm(func=mdp.reset_base, mode="reset", params={"y_range": (-0.3, 0.3)})


@configclass
class RewardsCfg:
    # the policy learns from the scripted teacher (teach_lab.py), this is only for logging
    placed = RewTerm(func=mdp.tube_placed, weight=1.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    tube_lost = DoneTerm(func=mdp.tube_lost)


def measure(env):
    values = mdp.measure(env)
    values["top base speed (m/s)"] = mdp.base_speed(env)
    return values


def teacher(env):
    from .mobile_teacher import teacher as rules
    return rules(env)


@configclass
class MobileTubeEnvCfg(ManagerBasedRLEnvCfg):
    scene: MobileSceneCfg = MobileSceneCfg(num_envs=1024, env_spacing=4.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    success = mdp.tube_placed  # for evaluate_lab.py
    measure = measure
    teacher = teacher  # for teach_lab.py

    def __post_init__(self):
        self.decimation = 4  # 25 actions per second
        self.episode_length_s = 24.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 256 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625


@configclass
class MobileTubeEnvCfg_PLAY(MobileTubeEnvCfg):
    """One env with two cameras, for record_lab.py."""

    scene: MobileCameraSceneCfg = MobileCameraSceneCfg(num_envs=1, env_spacing=6.0)

    def __post_init__(self):
        super().__post_init__()
        # the renderer doesn't see when a fixed body is moved at a reset, so the racks stay in place, only the holes change
        self.events.reset_racks.params["shift"] = (0.0, 0.0)
