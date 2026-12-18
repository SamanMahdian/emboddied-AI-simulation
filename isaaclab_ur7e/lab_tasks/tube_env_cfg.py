"""Franka Panda takes a tube out of one rack and puts it into a given hole of another one."""
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import tube_mdp as mdp
from .actions import ToolVelocityActionCfg
from .tube_scene import TubeCameraSceneCfg, TubeSceneCfg


@configclass
class ActionsCfg:
    arm = ToolVelocityActionCfg(
        asset_name="robot", joint_names=["panda_joint.*"], body_name="panda_hand",
        body_offset=ToolVelocityActionCfg.OffsetCfg(pos=(0.0, 0.0, mdp.TOOL)),
    )
    gripper = mdp.BinaryJointPositionActionCfg(
        asset_name="robot", joint_names=["panda_finger_joint.*"],
        open_command_expr={"panda_finger_joint.*": 0.04}, close_command_expr={"panda_finger_joint.*": 0.0},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        tool_pos = ObsTerm(func=mdp.tool_pos)
        tool_velocity = ObsTerm(func=mdp.tool_velocity)
        fingers = ObsTerm(func=mdp.fingers)
        cap_from_tool = ObsTerm(func=mdp.cap_from_tool)
        tube_axis = ObsTerm(func=mdp.tube_axis)
        hole_from_tube = ObsTerm(func=mdp.hole_from_tube)
        # the same two distances again, magnified for the last 3 cm: the policy flew past the hole without them
        cap_close = ObsTerm(func=mdp.magnified, params={"of": mdp.cap_from_tool})
        hole_close = ObsTerm(func=mdp.magnified, params={"of": mdp.hole_from_tube})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_racks = EventTerm(func=mdp.reset_racks, mode="reset", params={"shift": (0.05, 0.04)})


@configclass
class RewardsCfg:
    # every stage pays more than the one before
    reaching = RewTerm(func=mdp.near_cap, weight=1.0, params={"std": 0.15})
    reaching_fine = RewTerm(func=mdp.near_cap, weight=2.0, params={"std": 0.02})
    closing = RewTerm(func=mdp.closing, weight=3.0)
    lifted = RewTerm(func=mdp.lifted, weight=12.0)
    too_high = RewTerm(func=mdp.too_high, weight=-20.0)
    # three ranges: the whole way, the last 10 cm, the last 2 cm. With only the first and the last one the policy
    # got to the rack, but not over the hole.
    transport = RewTerm(func=mdp.transport, weight=15.0)
    transport_mid = RewTerm(func=mdp.transport_fine, weight=10.0, params={"std": 0.08})
    transport_fine = RewTerm(func=mdp.transport_fine, weight=10.0, params={"std": 0.015})
    inserted = RewTerm(func=mdp.inserted, weight=30.0)
    released = RewTerm(func=mdp.released, weight=20.0)
    placed = RewTerm(func=mdp.placed, weight=30.0)
    retreat = RewTerm(func=mdp.retreat, weight=10.0)
    # keeps the open/close command near its switching point, otherwise the policy never tries to let go
    gripper_action = RewTerm(func=mdp.gripper_action_excess, weight=-5.0, params={"limit": 0.3})
    # with -0.2 the outputs grew far beyond full speed. Then small changes have no effect, and the policy never found out
    # that it has to slow down over the hole
    action_size = RewTerm(func=mdp.action_size, weight=-3.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    tube_lost = DoneTerm(func=mdp.tube_lost)


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -0.2, "num_steps": 15000})


@configclass
class PandaTubeEnvCfg(ManagerBasedRLEnvCfg):
    scene: TubeSceneCfg = TubeSceneCfg(num_envs=1024, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    success = mdp.tube_placed  # for evaluate_lab.py
    measure = mdp.measure

    def __post_init__(self):
        self.decimation = 4  # 25 actions per second
        self.episode_length_s = 12.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 64 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625


@configclass
class PandaTubeEnvCfg_PLAY(PandaTubeEnvCfg):
    """One env with two cameras, for record_lab.py."""

    scene: TubeCameraSceneCfg = TubeCameraSceneCfg(num_envs=1, env_spacing=5.0)

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = False
        # the renderer doesn't see when a fixed body is moved at a reset and showed the racks in the wrong place.
        # So for videos they stay where they are, only the holes change
        self.events.reset_racks.params["shift"] = (0.0, 0.0)
        self.scene.start_rack.init_state.pos = (0.51, 0.20, 0.0)
        self.scene.goal_rack.init_state.pos = (0.45, -0.16, 0.0)
