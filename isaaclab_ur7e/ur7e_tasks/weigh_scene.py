"""Scene for pouring and weighing: the empty beaker, the half full one and the balance on the cart."""
from isaaclab.assets import AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

import isaaclab.sim as sim_utils

from .balance import balance_cfg
from .cart_scene import BEAKER_500_HEIGHT, GLASS_USD, CartCameraSceneCfg, CartSceneCfg, camera, look_at
from .pour_scene import BEADS, bead, hollow_beaker

Z = BEAKER_500_HEIGHT / 2 + 0.001
FULL, EMPTY = (0.56, 0.25, Z), (0.56, 0.03, Z)


@configclass
class WeighSceneCfg(CartSceneCfg):
    """object = the beaker with beads, receiver = the empty one that goes on the balance."""

    object = hollow_beaker("Object", FULL)
    receiver = hollow_beaker("Receiver", EMPTY)
    balance = balance_cfg()
    beads = RigidObjectCollectionCfg(rigid_objects={f"bead_{i}": bead(i) for i in range(BEADS)})
    barrier = None
    barrier_contact = None


@configclass
class WeighCameraSceneCfg(CartCameraSceneCfg):
    """With cameras, glass beakers and the force sensor for the display."""

    object = hollow_beaker("Object", FULL, visible=False)
    receiver = hollow_beaker("Receiver", EMPTY, visible=False)
    glass = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Object/glass", spawn=sim_utils.UsdFileCfg(usd_path=GLASS_USD))
    receiver_glass = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Receiver/glass", spawn=sim_utils.UsdFileCfg(usd_path=GLASS_USD))
    balance = balance_cfg()
    beads = RigidObjectCollectionCfg(rigid_objects={f"bead_{i}": bead(i) for i in range(BEADS)})
    barrier = None
    barrier_contact = None
    balance_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Balance",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Receiver", "{ENV_REGEX_NS}/Object", *("{ENV_REGEX_NS}/Bead_" + str(i) for i in range(BEADS))],
    )
    view_display = camera("View_display", (0.30, -0.42, 0.34), look_at((0.30, -0.42, 0.34), (0.54, -0.20, 0.05)), 40.0, 1280, 720)
