"""Recording integrity checks shared by assembly collection entrypoints."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def source_manifest(root, robot=None):
    root = Path(root)
    files = list((root / "source/Galaxea_Lab_External/Galaxea_Lab_External").rglob("*.py"))
    files.extend(root / "scripts" / name for name in (
        "assembly_dataset.py", "collect_assembly_data.py", "record_assembly_episode.py",
    ))
    if robot == "piper":
        assets = root / "source/Galaxea_Lab_External/assets/Robots/PiPER"
        if not (assets / "piper.usd").is_file():
            raise FileNotFoundError(f"Missing PiPER asset: {assets / 'piper.usd'}")
        files.extend(p for p in assets.rglob("*") if p.is_file()
                     and (p.suffix.lower() in {".usd", ".urdf", ".stl", ".dae", ".json"} or p.name == "LICENSE"))
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
    }


def verify_recording(directory, *, expected_score=5):
    """Check the actual saved arrays against the pre-reset outcome and trace."""
    directory = Path(directory)
    result = json.loads((directory / "episode.json").read_text())
    assert expected_score in (4, 5)
    success = expected_score == 5
    assert result["assembly_score"] == expected_score
    assert bool(result["assembly_success"]) == success
    if success:
        assert result["failure"] is None
        assert all(result[k] for k in ("verified_first_three", "verified_fourth", "verified_fifth"))
    else:
        assert not result["verified_fifth"]
    path = directory / result["recording"]
    dt = result["control_dt"]
    scores_by_tick = {}
    for line in (directory / "trace.jsonl").read_text().splitlines():
        row = json.loads(line)
        tick = round(row["simulation_seconds"] / dt)
        if tick in scores_by_tick:
            assert scores_by_tick[tick] == row["assembly_score"]
        scores_by_tick[tick] = row["assembly_score"]
    arm_count = 7 if result["robot"] == "r1_pro" else 6
    torso_count = {"r1_pro": 4, "r1_lite": 3, "piper": 0}[result["robot"]]
    height, width = (480, 640) if result["robot"] == "piper" else (240, 320)
    with h5py.File(path, "r") as h:
        assert bool(h.attrs["success"]) == success and bool(h.attrs["sim"])
        for key in ("seed", "robot", "source_commit", "runtime_label"):
            assert h.attrs[key] == result[key]
        for key in ("physics_dt", "control_dt", "robot_solver_position_iterations", "robot_solver_velocity_iterations"):
            assert h.attrs[key] == result[key]
        times, scores = h["current_time"][:], h["score"][:]
        assert times.ndim == 1 and len(times) > 10 and np.isfinite(times).all()
        np.testing.assert_allclose(np.diff(times), dt, atol=2e-5, rtol=0)
        ticks = np.rint(times / dt).astype(int)
        np.testing.assert_allclose(times, ticks * dt, atol=2e-5, rtol=0)
        assert scores.shape == times.shape and scores.dtype.kind in "iu"
        expected = [scores_by_tick[int(tick)] for tick in ticks]
        np.testing.assert_array_equal(scores, expected)
        assert scores[0] == 0 and scores[-1] == expected_score and np.all((scores >= 0) & (scores <= 5))
        assert -2e-5 <= result["simulation_seconds"] - times[-1] <= dt + 2e-5
        count = len(times)
        for camera in ("head", "left_hand", "right_hand"):
            rgb, depth = h[f"observations/{camera}_rgb"], h[f"observations/{camera}_depth"]
            assert rgb.shape == (count, height, width, 3) and rgb.dtype == np.dtype("uint8")
            assert depth.shape == (count, height, width) and depth.dtype == np.dtype("float32")
            for index in np.unique(np.linspace(0, count - 1, 5, dtype=int)):
                frame, distance = rgb[index], depth[index]
                assert int(frame.max()) > int(frame.min())
                assert np.any(np.isfinite(distance) & (distance > 0))
            assert not np.array_equal(rgb[0], rgb[-1])
        for side in ("left", "right"):
            for kind in ("pos", "vel"):
                values = h[f"observations/{side}_arm_joint_{kind}"][:]
                assert values.shape == (count, arm_count) and np.isfinite(values).all()
                values = h[f"observations/{side}_gripper_joint_{kind}"][:]
                assert values.shape == (count,) and np.isfinite(values).all()
            values = h[f"actions/{side}_arm_action"][:]
            assert values.shape == (count, arm_count) and np.isfinite(values).all()
            values = h[f"actions/{side}_gripper_action"][:]
            assert values.shape == (count,) and np.isfinite(values).all()
        for key in ("actions/torso_action", "observations/torso_joint_pos", "observations/torso_joint_vel"):
            values = h[key][:]
            assert values.shape == (count, torso_count) and np.isfinite(values).all()
        if result["robot"] == "piper":
            assert h.attrs["joint_vector_gripper_units"] == "full_jaw_opening_metres"
            for vector, group, suffix in (("observations/state", "observations", "joint_pos"),
                                          ("observations/velocity", "observations", "joint_vel"),
                                          ("action", "actions", "action")):
                values = h[vector][:]
                expected = np.concatenate([
                    array for side in ("left", "right")
                    for array in (h[f"{group}/{side}_arm_{suffix}"][:],
                                  2 * h[f"{group}/{side}_gripper_{suffix}"][:].reshape(-1, 1))
                ], axis=-1)
                assert values.shape == (count, 14) and np.isfinite(values).all()
                np.testing.assert_allclose(values, expected)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "passed": True,
        "seed": result["seed"],
        "robot": result["robot"],
        "recording": path.name,
        "frames_per_camera": count,
        "final_score": expected_score,
        "assembly_success": success,
        "all_scores_match_trace": True,
        "finite_states_and_actions": True,
        "camera_content_samples_per_camera": 5,
        "bytes": path.stat().st_size,
        "sha256": digest,
    }
