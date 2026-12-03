"""Tabletop dual PiPER, using the pinned taskBoardAssembly AgileX asset."""

import math

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import CameraCfg
from Galaxea_Lab_External import GALAXEA_LAB_ASSETS_DIR
from .galaxea_robots import _spawn_lite_with_collision_overrides


def spawn_piper(prim_path, cfg, translation=None, orientation=None, **kwargs):
    prim = _spawn_lite_with_collision_overrides(prim_path, cfg, translation, orientation, **kwargs)
    for path in sim_utils.find_matching_prim_paths(prim_path):
        for joint in Usd.PrimRange(prim.GetStage().GetPrimAtPath(path)):
            if not joint.GetName().endswith("gripper_finger_joint2"):
                continue
            # Imported soft mimic permits jaw asymmetry under contact. Match
            # taskBoardAssembly's rigid q2=-q1 coupling with one active drive.
            for attr in joint.GetAttributes():
                if "physxMimicJoint:" in attr.GetName() and attr.GetName().endswith((":naturalFrequency", ":dampingRatio")):
                    attr.Set(0.0)
            if joint.HasAPI(UsdPhysics.DriveAPI, "linear"):
                drive = UsdPhysics.DriveAPI(joint, "linear")
                drive.CreateMaxForceAttr(0.0)
                drive.CreateStiffnessAttr(0.0)
                drive.CreateDampingAttr(0.0)
    return prim


PIPER_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        func=spawn_piper,
        usd_path=f"{GALAXEA_LAB_ASSETS_DIR}/Robots/PiPER/piper.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, max_depenetration_velocity=5.0,
            linear_damping=0.1, angular_damping=0.1,
            enable_gyroscopic_forces=False, max_contact_impulse=1e3,
            solver_position_iteration_count=128, solver_velocity_iteration_count=128,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=128, solver_velocity_iteration_count=128,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Rotate the task-board workcell to face gearbox world +X. Bases
        # remain 820 mm apart, centred on the existing 909 mm table surface.
        pos=(0.30, 0.0, 0.909),
        rot=(math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
        joint_pos={
            **{f"{side}_arm_joint{i}": q for side in ("left", "right")
               for i, q in enumerate((0.0, 0.5, -0.9, 0.0, 0.4, 0.0), 1)},
            ".*_gripper_finger_joint1": 0.045,
            ".*_gripper_finger_joint2": -0.045,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[".*_arm_joint[1-6]"], stiffness=4200.0, damping=200.0,
            friction=0.0, armature=0.1, effort_limit_sim=87.0, velocity_limit_sim=3.0,
        ),
        "grippers": ImplicitActuatorCfg(
            joint_names_expr=[".*_gripper_finger_joint1"], stiffness=25000.0, damping=1000.0,
            friction=0.2, armature=0.2, effort_limit_sim=100.0, velocity_limit_sim=0.07,
        ),
        "mimic_followers": ImplicitActuatorCfg(
            joint_names_expr=[".*_gripper_finger_joint2"], stiffness=0.0, damping=0.0,
            friction=0.0, armature=0.2, effort_limit_sim=0.0, velocity_limit_sim=0.07,
        ),
    },
)


def wrist_camera_pose():
    """Optical centre in vendor hand_cam coordinates, as in taskBoardAssembly."""
    mount = Rotation.from_euler("xyz", [0, -0.3, 1.57])
    origin = np.array([0.0, 0.10, 0.08])
    forward = np.array([0.0, 0.0, 0.13503]) - origin
    forward /= np.linalg.norm(forward)
    right = np.array([-1.0, 0.0, 0.0])
    camera = Rotation.from_matrix(np.column_stack([right, np.cross(right, forward), -forward]))
    return tuple(mount.inv().apply(origin - [0, 0.075, 0.03])), tuple((mount.inv() * camera).as_quat()[[3, 0, 1, 2]])


def camera_cfg(frame, name, focal_length, pos, rot):
    return CameraCfg(
        prim_path=f"/World/envs/env_.*/Robot/{frame}/{name}",
        update_period=0.0, height=480, width=640,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_length, focus_distance=100.0, horizontal_aperture=6.055,
            clipping_range=(0.01, 100.0),
        ),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="opengl"),
    )


PIPER_HEAD_CAMERA_CFG = camera_cfg(
    "camera_head_mount", "head_cam", 4.2, (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.3826834324, 0.9238795325),
)
PIPER_LEFT_CAMERA_CFG = camera_cfg("left_hand_cam", "left_hand_cam", 2.12, *wrist_camera_pose())
PIPER_RIGHT_CAMERA_CFG = camera_cfg("right_hand_cam", "right_hand_cam", 2.12, *wrist_camera_pose())
