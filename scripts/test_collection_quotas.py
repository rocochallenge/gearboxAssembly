"""CPU-only checks for collection quotas, resume, and saved-outcome validation."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import h5py
import numpy as np

import collect_assembly_data as collector
from assembly_dataset import verify_recording, write_json


class QuotaTests(unittest.TestCase):
    def run_collection(self, output, scores, successes, limit):
        calls = []

        def simulate(command, **kwargs):
            seed = int(command[command.index("--seed") + 1])
            score = scores[seed]
            directory = Path(command[command.index("--output") + 1])
            keep = "--keep-score4" in command
            calls.append((seed, keep))
            recording = "episode.partial.hdf5" if score == 5 or (score == 4 and keep) else None
            if recording:
                (directory / recording).write_bytes(f"mock episode {seed}".encode())
            write_json(directory / "episode.json", {
                "assembly_success": score == 5, "assembly_score": score, "failure": None,
                "source_manifest": {}, "recording": recording,
            })
            return SimpleNamespace(returncode=0)

        def verify(directory, *, expected_score):
            result = json.loads((directory / "episode.json").read_text())
            self.assertEqual(result["assembly_score"], expected_score)
            path = directory / result["recording"]
            return {"passed": True, "final_score": expected_score, "recording": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}

        args = ["collect", "--robot", "piper", "--output", str(output), "--successes", str(successes),
                "--score4-limit", str(limit), "--seed-start", "0", "--max-attempts", "0",
                "--source-commit", "test", "--runtime-label", "test"]
        old_signals = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            with patch("sys.argv", args), patch.object(collector, "source_manifest", return_value={}), \
                    patch.object(collector.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)), \
                    patch.object(collector.subprocess, "run", side_effect=simulate), \
                    patch.object(collector, "verify_recording", side_effect=verify), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(collector.main(), 0)
        finally:
            for sig, handler in old_signals.items():
                signal.signal(sig, handler)
        return json.loads((output / "status.json").read_text()), calls

    def test_100_successes_and_at_most_20_partials_with_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            scores = [4] * 25 + [5] * 100 + [4, 5]
            status, calls = self.run_collection(output, scores, 100, 20)
            self.assertEqual(status["state"], "complete")
            self.assertEqual(status["successful_episodes"], 100)
            self.assertEqual(status["score4_episodes"], 20)
            self.assertEqual(len(calls), 125)
            self.assertTrue(all(keep for _, keep in calls[:20]))
            self.assertFalse(any(keep for _, keep in calls[20:]))
            self.assertEqual(len(list(output.glob("seed*/episode_score4.hdf5"))), 20)
            self.assertFalse((output / "seed125").exists())
            resumed, calls = self.run_collection(output, scores, 100, 20)
            self.assertEqual(calls, [])
            self.assertEqual(resumed["successful_episodes"], 100)
            self.assertEqual(resumed["score4_episodes"], 20)

    def test_success_quota_stops_even_when_partial_quota_unfilled(self):
        with tempfile.TemporaryDirectory() as temporary:
            status, calls = self.run_collection(Path(temporary), [3, 5, 4, 5, 4], 2, 20)
            self.assertEqual(len(calls), 4)
            self.assertEqual(status["score4_episodes"], 1)
            self.assertEqual(status["successful_episodes"], 2)


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def fixture(self, final_score):
        count, height, width = 12, 480, 640
        times = np.arange(1, count + 1, dtype=np.float32) * .05
        scores = np.zeros(count, dtype=np.int32)
        scores[6:] = final_score
        success = final_score == 5
        result = {
            "assembly_success": success, "assembly_score": final_score,
            "failure": None if success else "ring placement timeout",
            "verified_first_three": True, "verified_fourth": True, "verified_fifth": success,
            "recording": "fixture.hdf5", "control_dt": .05, "physics_dt": .01,
            "simulation_seconds": float(times[-1]), "robot": "piper", "seed": 42,
            "source_commit": "test", "runtime_label": "test",
            "robot_solver_position_iterations": 32, "robot_solver_velocity_iterations": 8,
        }
        write_json(self.directory / "episode.json", result)
        (self.directory / "trace.jsonl").write_text("".join(
            json.dumps({"simulation_seconds": float(t), "assembly_score": int(s)}) + "\n"
            for t, s in zip(times, scores)
        ))
        with h5py.File(self.directory / result["recording"], "w") as h:
            h.attrs.update({k: result[k] for k in (
                "robot", "seed", "source_commit", "runtime_label", "control_dt", "physics_dt",
                "robot_solver_position_iterations", "robot_solver_velocity_iterations",
            )})
            h.attrs.update(success=success, sim=True, joint_vector_gripper_units="full_jaw_opening_metres")
            h["current_time"], h["score"] = times, scores
            for camera in ("head", "left_hand", "right_hand"):
                rgb = h.create_dataset(f"observations/{camera}_rgb", (count, height, width, 3),
                                       dtype="u1", chunks=(1, height, width, 3), compression="lzf", fillvalue=1)
                rgb[:, 0, 0, :] = 0
                rgb[-1, 1, 1, :] = 2
                h.create_dataset(f"observations/{camera}_depth", (count, height, width), dtype="f4", fillvalue=1)
            for side in ("left", "right"):
                for suffix in ("pos", "vel"):
                    h[f"observations/{side}_arm_joint_{suffix}"] = np.zeros((count, 6), dtype="f4")
                    h[f"observations/{side}_gripper_joint_{suffix}"] = np.ones(count, dtype="f4") * .02
                h[f"actions/{side}_arm_action"] = np.zeros((count, 6), dtype="f4")
                h[f"actions/{side}_gripper_action"] = np.ones(count, dtype="f4") * .03
            for key in ("actions/torso_action", "observations/torso_joint_pos", "observations/torso_joint_vel"):
                h[key] = np.empty((count, 0), dtype="f4")
            for key in ("action", "observations/state", "observations/velocity"):
                values = np.zeros((count, 14), dtype="f4")
                values[:, [6, 13]] = .06 if key == "action" else .04
                h[key] = values
        return result

    def test_valid_success_and_partial_have_distinct_labels(self):
        self.fixture(5)
        self.assertTrue(verify_recording(self.directory)["assembly_success"])
        self.fixture(4)
        checked = verify_recording(self.directory, expected_score=4)
        self.assertFalse(checked["assembly_success"])
        self.assertEqual(checked["final_score"], 4)
        with self.assertRaises(AssertionError):
            verify_recording(self.directory)

    def test_final_score_must_match_saved_frames_and_trace(self):
        result = self.fixture(4)
        with h5py.File(self.directory / result["recording"], "r+") as h:
            h["score"][-1] = 3
        with self.assertRaises(AssertionError):
            verify_recording(self.directory, expected_score=4)

    def test_truncated_episode_is_rejected(self):
        result = self.fixture(5)
        result["simulation_seconds"] += 10
        write_json(self.directory / "episode.json", result)
        with self.assertRaises(AssertionError):
            verify_recording(self.directory)

    def test_incorrect_full_jaw_opening_is_rejected(self):
        result = self.fixture(5)
        with h5py.File(self.directory / result["recording"], "r+") as h:
            h["action"][:, 6] = .03
        with self.assertRaises(AssertionError):
            verify_recording(self.directory)


if __name__ == "__main__":
    unittest.main()
