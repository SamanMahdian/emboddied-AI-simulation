"""Builds models/panda.xml from the MuJoCo Menagerie Franka Emika Panda.

Changes to the Menagerie model (assets/panda is an unmodified copy):
  - a "tcp" site between the fingertip pads (same idea as the UR7e scene)
  - gravcomp on the arm links, like the real robot's torque controller does
  - nothing else: joint limits, PD gains and the tendon gripper stay as they are

    python build_model.py
"""
import os

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "assets", "panda", "panda.xml")
OUT = os.path.join(HERE, "models", "panda.xml")

# center of the fingertip pads, measured from the hand frame: finger body at
# 0.0584 + pad center at ~0.045
TCP_OFFSET = 0.1034

spec = mujoco.MjSpec.from_file(SRC)
spec.modelname = "panda"
for mesh in spec.meshes:
    mesh.file = os.path.join(HERE, "assets", "panda", "assets", os.path.basename(mesh.file))
spec.meshdir = ""

spec.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.005, 0, 0], rgba=[1, 0, 0, 0])
for i in range(1, 8):
    spec.body(f"link{i}").gravcomp = 1

model = spec.compile()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
xml = spec.to_xml()
for root in [os.path.join(HERE, "assets", "panda", "assets", "").replace(os.sep, "/"),
             os.path.join(HERE, "assets", "panda", "assets", "")]:
    xml = xml.replace(root, "../assets/panda/assets/")
with open(OUT, "w") as f:
    f.write(xml)
print(f"saved {OUT}")
print(f"nq={model.nq} nu={model.nu} arm joints=7, gripper ctrl 0 (closed) .. 255 (open)")
