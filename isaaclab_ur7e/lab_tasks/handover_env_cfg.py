"""OpenArm: the left arm takes a tube out of a rack, hands it to the right arm, which puts it into another rack."""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import handover_mdp as mdp
from .actions import ToolVelocityActionCfg
from .handover_scene import ORIENTATION, START, TABLE, WORKSPACE, HandoverCameraSceneCfg, HandoverSceneCfg
from .tube_env_cfg import PandaTubeEnvCfg


def arm(side):
    def to_base(p):
        return (p[0], p[1], p[2] + TABLE)

    return ToolVelocityActionCfg(
        asset_name="robot", joint_names=[f"openarm_{side}_joint.*"], body_name=f"openarm_{side}_hand",
        body_offset=ToolVelocityActionCfg.OffsetCfg(pos=(0.0, 0.0, mdp.TOOL)),
        start=to_base(START[side]), orientation=ORIENTATION[side], workspace=tuple(to_base(p) for p in WORKSPACE[side]),
    )


def gripper(side):
    joints = f"openarm_{side}_finger_joint.*"
    return mdp.BinaryJointPositionActionCfg(
        asset_name="robot", joint_names=[joints], open_command_expr={joints: mdp.OPEN[side]}, close_command_expr={joints: 0.0}
    )


@configclass
class ActionsCfg:
    left_arm = arm("left")
    right_arm = arm("right")
    left_gripper = gripper("left")
    right_gripper = gripper("right")


L, R = {"side": "left"}, {"side": "right"}


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        left_tool = ObsTerm(func=mdp.tool_pos, params=L)
        right_tool = ObsTerm(func=mdp.tool_pos, params=R)
        left_velocity = ObsTerm(func=mdp.tool_velocity, params=L)
        right_velocity = ObsTerm(func=mdp.tool_velocity, params=R)
        fingers = ObsTerm(func=mdp.fingers)
        left_grasp = ObsTerm(func=mdp.grasp_from_tool, params=L)
        right_grasp = ObsTerm(func=mdp.grasp_from_tool, params=R)
        left_grasp_close = ObsTerm(func=mdp.grasp_close, params=L)
        right_grasp_close = ObsTerm(func=mdp.grasp_close, params=R)
        tube_axis = ObsTerm(func=mdp.tube_axis)
        meet_from_tube = ObsTerm(func=mdp.meet_from_tube)
        hole_from_tube = ObsTerm(func=mdp.hole_from_tube)
        hole_close = ObsTerm(func=mdp.hole_close)
        phase = ObsTerm(func=mdp.phase)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_racks = EventTerm(func=mdp.reset_handover, mode="reset", params={"shift": (0.025, 0.025), "states": None, "share": 0.0})


@configclass
class RewardsCfg:
    left_near = RewTerm(func=mdp.left_near, weight=1.0, params={"std": 0.15})
    left_near_fine = RewTerm(func=mdp.left_near, weight=2.0, params={"std": 0.02})
    left_grasped = RewTerm(func=mdp.left_grasped, weight=3.0)
    lifted = RewTerm(func=mdp.lifted, weight=12.0)
    to_meet = RewTerm(func=mdp.to_meet, weight=15.0)
    right_near = RewTerm(func=mdp.right_near, weight=6.0, params={"std": 0.15})
    right_near_fine = RewTerm(func=mdp.right_near, weight=10.0, params={"std": 0.02})
    right_grasped = RewTerm(func=mdp.right_grasped, weight=12.0)
    left_lets_go = RewTerm(func=mdp.left_lets_go, weight=15.0)
    handed = RewTerm(func=mdp.handed, weight=15.0)
    carry = RewTerm(func=mdp.carry, weight=15.0)
    carry_mid = RewTerm(func=mdp.carry_fine, weight=10.0, params={"std": 0.08})
    carry_fine = RewTerm(func=mdp.carry_fine, weight=10.0, params={"std": 0.015})
    into_hole = RewTerm(func=mdp.into_hole, weight=30.0)
    right_lets_go = RewTerm(func=mdp.right_lets_go, weight=20.0)
    placed = RewTerm(func=mdp.placed, weight=30.0)
    hands_away = RewTerm(func=mdp.hands_away, weight=10.0)
    action_size = RewTerm(func=mdp.arm_action_size, weight=-3.0)
    gripper_action = RewTerm(func=mdp.gripper_action_excess, weight=-0.5)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    tube_lost = DoneTerm(func=mdp.tube_lost)



def teacher(env):
    from .handover_teacher import teacher as rules
    return rules(env)

@configclass
class OpenArmHandoverEnvCfg(PandaTubeEnvCfg):
    scene: HandoverSceneCfg = HandoverSceneCfg(num_envs=1024, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum = None
    teacher = teacher  # for teach_lab.py
    success = mdp.tube_placed
    measure = mdp.measure

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 256 * 1024  # more links close to each other


@configclass
class OpenArmHandoverTrainEnvCfg(OpenArmHandoverEnvCfg):
    """For PPO: half of the episodes start in the middle of a scripted handover (states from check_handover.py --save).
    PPO didn't learn the handover with it, the policy in policies/ comes from teach_lab.py."""

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_racks.params.update(states="logs/handover_states.pt", share=0.5)


@configclass
class OpenArmHandoverTrainEnvCfg_PLAY(OpenArmHandoverTrainEnvCfg):
    pass


@configclass
class OpenArmHandoverEnvCfg_PLAY(OpenArmHandoverEnvCfg):
    """One env with two cameras, for record_lab.py."""

    scene: HandoverCameraSceneCfg = HandoverCameraSceneCfg(num_envs=1, env_spacing=5.0)

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = False
        # see PandaTubeEnvCfg_PLAY
        self.events.reset_racks.params["shift"] = (0.0, 0.0)
        self.scene.start_rack.init_state.pos = (0.34, 0.24, 0.0)
        self.scene.goal_rack.init_state.pos = (0.31, -0.21, 0.0)
