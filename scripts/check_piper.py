"""Check dual PiPER reset, rigid grippers, camera pixels and recorded actions.

source scripts/env.sh
python scripts/check_piper.py --headless --enable_cameras --output data/piper_smoke
The JSON report is authoritative; this is a diagnostic, not a successful demo.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("data/piper_smoke"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.enable_cameras:
    parser.error("--enable_cameras is required")
args.output = args.output.resolve()
args.output.mkdir(parents=True, exist_ok=True)
(args.output / "report.json").unlink(missing_ok=True)
os.environ["ROCO_ROBOT_BUNDLE"] = "piper"
os.environ["ROCO_DATA_DIR"] = str(args.output)
app = AppLauncher(args).app

import h5py
import numpy as np
import torch
from PIL import Image
from pxr import UsdUtils
from Galaxea_Lab_External import GALAXEA_LAB_ASSETS_DIR
from Galaxea_Lab_External.robots.piper_rule_policy import PiperRulePolicy
from Galaxea_Lab_External.robots.r1_lite_feedback_policy import R1LiteFeedbackPolicy
from Galaxea_Lab_External.tasks.direct.galaxea_lab_external.galaxea_lab_external_env import GalaxeaLabExternalEnv
from Galaxea_Lab_External.tasks.direct.galaxea_lab_external.galaxea_lab_external_env_cfg import GalaxeaLabExternalEnvCfg

env = None
try:
    # Regressions for the two physically observed failure modes: do not lift
    # while jaws are still closing, and do not keep ratcheting a held grip.
    policy = PiperRulePolicy.__new__(PiperRulePolicy)
    policy.scene = {"robot": SimpleNamespace(data=SimpleNamespace(
        joint_pos=torch.tensor([[0.031]]), joint_vel=torch.tensor([[0.0026]]),
    ))}
    policy._planetary_state = "close"
    policy._grasp_position = torch.zeros(1, 3)
    policy._stable = lambda condition, duration: bool(condition)
    policy._transition = lambda state: setattr(policy, "_planetary_state", state)
    gripper = SimpleNamespace(joint_ids=[0])
    with patch.object(policy, "_planetary_command", return_value=(None, None)):
        policy._pick_action(None, gripper, None, None, None, None, 1.0, 0.05)
        assert policy._planetary_state == "close"
        policy.scene["robot"].data.joint_vel.zero_()
        policy._pick_action(None, gripper, None, None, None, None, 1.5, 0.05)
        assert policy._planetary_state == "lift"
        # A stationary grasp must also work when the contact solver reports
        # noisy velocity despite less than 0.1 mm of measured jaw travel.
        policy._planetary_state = "close"
        policy.scene["robot"].data.joint_vel.fill_(0.0026)
        for elapsed in (0.05, 0.15, 0.25, 0.35):
            policy._pick_action(None, gripper, None, None, None, None, elapsed, 0.05)
            assert policy._planetary_state == "close"
        policy._pick_action(None, gripper, None, None, None, None, 0.45, 0.05)
        assert policy._planetary_state == "lift"
    held = policy._holding_opening
    policy.scene["robot"].data.joint_pos.fill_(0.040)
    with patch.object(R1LiteFeedbackPolicy, "_planetary_command", return_value=(None, None)) as command:
        policy._planetary_command(None, gripper, None, None, 0.0, 0.05)
        assert command.call_args.args[4] == held

    asset = Path(GALAXEA_LAB_ASSETS_DIR) / "Robots/PiPER"
    provenance = json.loads((asset / "vendor/provenance.json").read_text())
    for name, digest in provenance["files"].items():
        assert hashlib.sha256((asset / name).read_bytes()).hexdigest() == digest, name
    layers, _, unresolved = UsdUtils.ComputeAllDependencies(str(asset / "piper.usd"))
    assert not unresolved, unresolved
    assert all(Path(layer.realPath).is_relative_to(asset) for layer in layers)
    cfg = GalaxeaLabExternalEnvCfg()
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.episode_length_s = 10.0
    env = GalaxeaLabExternalEnv(cfg)
    with torch.inference_mode():
        env.reset(seed=42)
        assert env._torso_joint_idx == []
        assert cfg.action_space == 14
        for _ in range(40):
            env.step(torch.zeros((1, 14), device=env.device))
        report = {"robot": "piper", "action_size": 14, "torso_dofs": 0, "cameras": {}, "mimic_error_m": {},
                  "asset_checksums_passed": True, "usd_dependencies_local": True}
        report["grasp_regressions_passed"] = True
        for name in ("head", "left_hand", "right_hand"):
            rgb = env.obs[f"{name}_rgb"][0].cpu().numpy()
            depth = env.obs[f"{name}_depth"][0].cpu().numpy()
            assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
            assert rgb.max() > rgb.min()
            assert np.any(np.isfinite(depth) & (depth > 0))
            Image.fromarray(rgb).save(args.output / f"{name}.png")
            report["cameras"][name] = {"shape": list(rgb.shape), "depth_valid_fraction": float(np.mean(np.isfinite(depth) & (depth > 0)))}
        for side in ("left", "right"):
            ids = env.robot.find_joints(f"{side}_gripper_finger_joint[12]")[0]
            error = float(env.robot.data.joint_pos[0, ids].sum().abs())
            assert error < 0.0005, (side, error)
            report["mimic_error_m"][side] = error
        env.save_hdf5_file_name = str(args.output / "diagnostic.hdf5")
        env._write_hdf5_episode(success=False)
        path = next((args.output / "fail").glob("*diagnostic.hdf5"))
        with h5py.File(path) as h:
            assert h["observations/state"].shape == (40, 14)
            assert h["action"].shape == (40, 14)
            assert h["observations/torso_joint_pos"].shape == (40, 0)
            np.testing.assert_allclose(h["action"][:, 6], 2 * h["actions/left_gripper_action"][:])
            np.testing.assert_allclose(h["action"][:, 13], 2 * h["actions/right_gripper_action"][:])
            # The uncommanded right arm retains its home target throughout.
            home = env.robot.data.default_joint_pos[0, env._right_arm_joint_idx].cpu().numpy()
            np.testing.assert_allclose(h["actions/right_arm_action"][:], np.broadcast_to(home, (40, 6)))
            report["recording_frames"] = len(h["action"])
        env.reset(seed=43)
        assert env.robot.data.joint_pos[:, env._joint_idx].isfinite().all()
        cfg.record_data = False
        ids = env._joint_idx
        target = env.robot.data.default_joint_pos[:, ids].clone()
        target[:, ids.index(env._right_gripper_dof_idx[0])] = 0.0
        env.rule_policy.get_action = lambda: (target, ids)
        for _ in range(30):
            env.step(torch.zeros((1, 14), device=env.device))
        fingers = env.robot.find_joints("right_gripper_finger_joint[12]")[0]
        closed = env.robot.data.joint_pos[0, fingers]
        assert float(closed.abs().max()) < 0.0005, closed
        assert float(closed.sum().abs()) < 0.0005, closed
        report["closed_mimic_positions_m"] = closed.cpu().tolist()
        env.reset(seed=44)
        np.testing.assert_allclose(env.robot.data.joint_pos[0, fingers].cpu(), [0.045, -0.045], atol=1e-5)
        report["reset_passed"] = True
        report["passed"] = True
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
except Exception as error:
    (args.output / "report.json").write_text(json.dumps({"passed": False, "error": str(error)}, indent=2) + "\n")
    raise
finally:
    if env is not None:
        env.close()
    app.close()
