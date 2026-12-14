"""Builds models/ur7e_2f140.xml: UR arm from MuJoCo Menagerie + Robotiq 2F-140 from robosuite.

The UR7e uses the same DH parameters and link masses as the UR5e (see UR's
"DH parameters for calculations of kinematics and dynamics" page), so the
Menagerie UR5e model is used as is, only renamed.

Run once after changing anything in assets/:
    python build_model.py
"""
import os
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
UR_XML = os.path.join(HERE, "assets", "ur5e", "ur5e.xml")
GRIPPER_XML = os.path.join(HERE, "assets", "robotiq_2f140", "robotiq_2f140.xml")
OUT = os.path.join(HERE, "models", "ur7e_2f140.xml")


def use_absolute_mesh_paths(spec, folder):
    for mesh in spec.meshes:
        mesh.file = os.path.join(HERE, "assets", folder, os.path.basename(mesh.file))
    spec.meshdir = ""


ur = mujoco.MjSpec.from_file(UR_XML)
gripper = mujoco.MjSpec.from_file(GRIPPER_XML)
gripper.compiler.degree = False  # robosuite joint ranges are in radians, MuJoCo default is degrees
use_absolute_mesh_paths(ur, "ur5e")
use_absolute_mesh_paths(gripper, "robotiq_2f140")

ur.modelname = "ur7e_2f140"

# home: tool pointing down above the table. The table is on +x and with the UR
# base frame (same as the real robot) the arm needs shoulder_pan = pi to face it.
arm_q = [3.1416, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]

# menagerie rounds some link lengths to the mm (0.163 instead of 0.1625 etc.),
# which gives ~1 mm flange error vs. the DH table. Use the exact DH values.
ur.body("shoulder_link").pos = [0, 0, 0.1625]                 # d1
ur.body("wrist_1_link").pos = [0, 0, 0.3922]                  # a3
ur.body("wrist_2_link").pos = [0, 0.1333 - 0.138 + 0.131, 0]  # so the y offsets add up to d4
ur.body("wrist_3_link").pos = [0, 0, 0.0997]                  # d5
ur.site("attachment_site").pos = [0, 0.0996, 0]               # d6

# the real UR controller compensates gravity, the menagerie position servos don't
# (the tool sags ~1 cm). gravcomp does the same job here.
for body in ur.bodies:
    if body.name in ["shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"]:
        body.gravcomp = 1

# robosuite debug sites we don't need (the long green line etc.)
for name in ["grip_site_cylinder", "ee_x", "ee_y", "ee_z"]:
    gripper.delete(gripper.site(name))
gripper.site("grip_site").rgba = [1, 0, 0, 0]  # TCP between the fingers, hidden

# robosuite couples the linkage with tendons and drives both sides with two
# actuators. I find one actuator + joint equalities (like a URDF mimic) easier
# to control and to compare with Isaac Lab, so replace them.
for el in list(gripper.equalities) + list(gripper.tendons) + list(gripper.actuators):
    gripper.delete(el)

MIMIC = {  # joint: multiplier of finger_joint, signs found by checking that the pads stay parallel
    "left_inner_finger_joint": 1,
    "left_inner_knuckle_joint": -1,
    "right_outer_knuckle_joint": -1,
    "right_inner_finger_joint": 1,
    "right_inner_knuckle_joint": -1,
}
for joint, k in MIMIC.items():
    gripper.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=joint, name2="finger_joint",
                         data=[0, k] + [0] * 10, solref=[0.005, 1])

# 0 = open, 0.7 = closed. forcerange keeps the squeeze roughly in the real gripper's range
gripper.add_actuator(name="fingers", target="finger_joint", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                     gainprm=[20] + [0] * 9, biasprm=[0, -20, -1] + [0] * 7,
                     biastype=mujoco.mjtBias.mjBIAS_AFFINE, ctrlrange=[0, 0.7], ctrllimited=True,
                     forcerange=[-5, 5], forcelimited=True)

ur.site("attachment_site").attach_body(gripper.body("right_gripper"), "gripper_", "")

# the linkage parts overlap a bit, so no collisions between the gripper's own
# bodies, except the two fingertips (they should still touch when closed)
gripper_bodies = [b.name for b in ur.bodies if b.name.startswith("gripper_") and b.name != "gripper_eef"]
for i, b1 in enumerate(gripper_bodies):
    for b2 in gripper_bodies[i + 1:]:
        if {b1, b2} != {"gripper_left_inner_finger", "gripper_right_inner_finger"}:
            ur.add_exclude(bodyname1=b1, bodyname2=b2)

key = ur.key("home")
key.qpos = arm_q + [0.0] * 6
key.ctrl = arm_q + [0.0]

model = ur.compile()  # make sure it compiles before saving
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    # store mesh paths relative to models/ so the repo works from any folder
    xml = ur.to_xml().replace(os.path.join(HERE, "assets", "").replace(os.sep, "/"), "../assets/")
    xml = xml.replace(os.path.join(HERE, "assets", ""), "../assets/")  # windows paths
    f.write(xml)

print(f"saved {OUT}")
print(f"nq={model.nq} nu={model.nu} bodies={model.nbody}")
