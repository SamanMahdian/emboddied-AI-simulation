"""Builds ur7e_tasks/assets/ur7e_2f140.usd. Run this once after installing.

    python isaaclab_ur7e/scripts/build_robot_usd.py --headless

NVIDIA's ur5e.usd only has the 2F-85 as a gripper variant, the 2F-140 only
comes with their ur10e.usd. So this takes the arm from the UR5e, the gripper
from the UR10e and bolts them together with the same flange joint.
Both files come from NVIDIA's public asset server. The result is not in git,
because the meshes are theirs.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402

from ur7e_tasks.robot import ROBOT_USD  # noqa: E402

UR = f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots"


def flat(name, gripper):
    stage = Usd.Stage.Open(f"{UR}/{name}/{name}.usd")
    sets = stage.GetDefaultPrim().GetVariantSets()
    sets.GetVariantSet("Gripper").SetVariantSelection(gripper)
    # no instancing, otherwise the flattened file has prototypes outside the robot prim.
    # NVIDIA's file has leftover copies of some gripper parts, rotated by 90 deg. They are hidden as
    # long as the parts are instanced, so only keep the children an instance really has.
    for prim in list(stage.Traverse()):
        if prim.IsInstance():
            real = {child.GetName() for child in prim.GetPrototype().GetAllChildren()}
            prim.SetInstanceable(False)
            for child in prim.GetAllChildren():
                if child.GetName() not in real:
                    print("removed leftover part:", child.GetPath())
                    child.SetActive(False)
    return Usd.Stage.Open(stage.Flatten())


arm = flat("ur5e", "None")
donor = flat("ur10e", "Robotiq_2f_140")


def world(stage, path):
    return UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))


# gripper pose relative to the flange, same as on the UR10e
gripper_in_flange = world(donor, "/ur10e/ee_link") * world(donor, "/ur10e/wrist_3_link").GetInverse()
gripper_pose = gripper_in_flange * world(arm, "/ur5e/wrist_3_link")

if arm.GetPrimAtPath("/ur5e/ee_link"):
    arm.RemovePrim("/ur5e/ee_link")
src, dst = donor.GetRootLayer(), arm.GetRootLayer()
Sdf.CopySpec(src, "/ur10e/ee_link", dst, "/ur5e/ee_link")
Sdf.CopySpec(src, "/ur10e/joints/ee_joint", dst, "/ur5e/joints/ee_joint")

# paths that still point at the ur10e
for prim in arm.Traverse():
    for rel in prim.GetRelationships():
        old = rel.GetTargets()
        new = [t.ReplacePrefix("/ur10e", "/ur5e") for t in old]
        if new != old:
            rel.SetTargets(new)

ee = UsdGeom.Xformable(arm.GetPrimAtPath("/ur5e/ee_link"))
ee.ClearXformOpOrder()
for attr in ee.GetPrim().GetAttributes():
    if attr.GetName().startswith("xformOp:"):
        ee.GetPrim().RemoveProperty(attr.GetName())
ee.AddTransformOp().Set(Gf.Matrix4d(gripper_pose))

# The original linkage is closed by two extra joints and has loose outer fingers.
# Under fast RL motions it came apart and the fingers went into the beaker. So:
#  - the outer finger is fixed to the knuckle (one piece on the real gripper)
#  - the parallel motion comes from mimic joints on finger_joint, like the right
#    knuckle already has, instead of the loop joints
GRIPPER = "/ur5e/ee_link"
for side in ("left", "right"):
    arm.RemovePrim(f"{GRIPPER}/{side}_inner_knuckle_joint")
    arm.GetPrimAtPath(f"{GRIPPER}/{side}_outer_finger_joint").SetTypeName("PhysicsFixedJoint")
    # gearing: q + gearing * q_finger_joint = 0
    for joint, gearing in ((f"{side}_inner_finger_joint", 1.0), (f"{side}_inner_finger_pad_joint", -1.0)):
        # mimic joints are ignored on joints without limits
        limits = UsdPhysics.RevoluteJoint(arm.GetPrimAtPath(f"{GRIPPER}/{joint}"))
        limits.CreateLowerLimitAttr(-60.0)
        limits.CreateUpperLimitAttr(60.0)
        mimic = PhysxSchema.PhysxMimicJointAPI.Apply(arm.GetPrimAtPath(f"{GRIPPER}/{joint}"), "rotX")
        mimic.CreateGearingAttr(gearing)
        mimic.CreateOffsetAttr(0.0)
        mimic.CreateReferenceJointAxisAttr("rotX")
        mimic.CreateReferenceJointRel().SetTargets([f"{GRIPPER}/finger_joint"])
        for name, value in (("naturalFrequency", 1000.0), ("dampingRatio", 1.0)):
            mimic.GetPrim().CreateAttribute(f"physxMimicJoint:rotX:{name}", Sdf.ValueTypeNames.Float).Set(value)

arm.SetDefaultPrim(arm.GetPrimAtPath("/ur5e"))
missing = [str(t) for p in arm.Traverse() for r in p.GetRelationships() for t in r.GetTargets()
           if not arm.GetObjectAtPath(t)]
roots = [str(p.GetPath()) for p in arm.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
os.makedirs(os.path.dirname(ROBOT_USD), exist_ok=True)
dst.Export(ROBOT_USD)

print("broken targets:", sorted(set(missing)) or "none")
print("articulation roots:", roots)
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.guide],
                          True, True)
for side in ("left", "right"):
    finger = arm.GetPrimAtPath(f"/ur5e/ee_link/{side}_inner_finger")
    for child in finger.GetChildren():
        box = cache.ComputeRelativeBound(child, finger).ComputeAlignedRange()
        print(f"{side} {child.GetName()} box in finger frame: {box.GetMin()} {box.GetMax()}")
print(f"saved {ROBOT_USD}")
# app.close() hangs here with the DirectX 12 renderer, so exit directly
sys.stdout.flush()
os._exit(0)
