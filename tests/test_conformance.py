"""Conformance tests for the UniBot-V1 policy interface (template §1-§4).

Run standalone (no pytest needed):
    python -m unittest discover -s tests -v

Covers the validation contract enforced by the production evaluator:
  * metadata schema: control_space, obs_delta_indices, image_resize,
    action_chunk_size, token
  * observation shapes (stacking + image resize)
  * action schema: keys, shapes, dtype, token
  * end-to-end websocket handshake + get_action/reset through PolicyService

Motivated by live-test integration issues where a malformed metadata field or
action silently broke evaluator interaction.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "example"))

from example_env import ActionError, ExampleEnv  # noqa: E402
from example_policy import ExamplePolicy  # noqa: E402


def _env(token="test-token", control_space="joint"):
    os.environ["UNIBOT_SUBMISSION_TOKEN"] = token
    os.environ["UNIBOT_CONTROL_SPACE"] = control_space
    pol = ExamplePolicy()
    return pol, ExampleEnv(pol.metadata)


class MetadataConformance(unittest.TestCase):
    def test_reference_policy_accepted_joint_and_ee(self):
        for space in ("joint", "ee"):
            pol, env = _env(control_space=space)
            md = pol.metadata
            self.assertEqual(md["control_space"], space)
            self.assertIsInstance(md["action_chunk_size"], int)
            self.assertGreater(md["action_chunk_size"], 0)
            obs = env.reset()
            for _ in range(3):
                obs = env.step(pol.get_action(obs))

    def test_obs_delta_indices_rejects_bad_specs(self):
        pol, _ = _env()
        base = dict(pol.metadata["obs_delta_indices"])
        bad_cases = {
            "empty": {},
            "unknown key": {**base, "observation.nope": [0]},
            "positive offset": {**base, "observation.state.left_arm": [1]},
            "not increasing": {**base, "observation.state.left_arm": [0, -1]},
            "duplicate": {**base, "observation.state.left_arm": [-1, -1]},
            "non-int": {**base, "observation.state.left_arm": [-1.0, 0]},
            "language not [0]": {**base, "observation.language": [-1, 0]},
        }
        for name, spec in bad_cases.items():
            md = {**pol.metadata, "obs_delta_indices": spec}
            with self.subTest(name=name):
                os.environ["UNIBOT_SUBMISSION_TOKEN"] = "test-token"
                with self.assertRaises(ActionError):
                    ExampleEnv(md)

    def test_missing_newest_frame_warns_but_is_allowed(self):
        pol, _ = _env()
        md = {**pol.metadata,
              "obs_delta_indices": {**pol.metadata["obs_delta_indices"],
                                    "observation.state.left_arm": [-3, -1]}}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            ExampleEnv(md)
        self.assertTrue(any("not 0" in str(x.message) for x in w))

    def test_image_resize_rules(self):
        pol, _ = _env()
        good = {**pol.metadata, "image_resize": {"observation.images.cam_left_high": [32, 48]}}
        env = ExampleEnv(good)
        obs = env.reset()
        self.assertEqual(obs["observation.images.cam_left_high"].shape[:3], (4, 32, 48))

        bad_cases = {
            "not mapping": [],
            "not an image key": {"observation.language": [64, 64]},
            "not declared": {**pol.metadata["image_resize"], "observation.images.cam_left_high": [64, 64]},
            "bad size": {**pol.metadata["image_resize"], "observation.images.cam_left_high": [64]},
            "zero size": {**pol.metadata["image_resize"], "observation.images.cam_left_high": [0, 64]},
            "float size": {**pol.metadata["image_resize"], "observation.images.cam_left_high": [64.0, 64]},
        }
        for name, size in bad_cases.items():
            md = {**pol.metadata, "image_resize": size}
            if name == "not declared":
                md["obs_delta_indices"] = {k: v for k, v in pol.metadata["obs_delta_indices"].items()
                                           if k != "observation.images.cam_left_high"}
            with self.subTest(name=name):
                with self.assertRaises(ActionError):
                    ExampleEnv(md)

    def test_bad_action_chunk_size_and_control_space(self):
        pol, _ = _env()
        for bad in (0, -1, True, 2.5, "8"):
            with self.subTest(action_chunk_size=bad):
                with self.assertRaises(ActionError):
                    ExampleEnv({**pol.metadata, "action_chunk_size": bad})
        with self.assertRaises(ActionError):
            ExampleEnv({**pol.metadata, "control_space": "cartesian"})

    def test_token_mismatch_rejected(self):
        pol, env = _env()
        os.environ["UNIBOT_SUBMISSION_TOKEN"] = "other-token"
        with self.assertRaises(ActionError):
            ExampleEnv(pol.metadata)
        os.environ["UNIBOT_SUBMISSION_TOKEN"] = "test-token"


class ActionConformance(unittest.TestCase):
    def setUp(self):
        self.pol, self.env = _env()
        self.obs = self.env.reset()

    def test_reference_action_valid(self):
        for _ in range(2):
            self.obs = self.env.step(self.pol.get_action(self.obs))

    def test_bad_actions_rejected(self):
        good = self.pol.get_action(self.obs)
        cases = {
            "missing key": {k: v for k, v in good.items() if k != "action.left_arm"},
            "unknown key": {**good, "action.extra": np.zeros((8, 1), np.float32)},
            "wrong shape": {**good, "action.left_arm": np.zeros((7, 8), np.float32)},
            "wrong chunk": {**good, "action.right_arm": np.zeros((4, 7), np.float32)},
            "wrong dtype": {**good, "action.pivot": np.zeros((8, 7), np.float32).astype(np.float64)},
            "not ndarray": {**good, "action.left_gripper": [[0.0]] * 8},
            "bad token": {**good, "meta.token": "wrong"},
        }
        for name, action in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ActionError):
                    self.env.step(action)
        # obs keys/shapes follow the declared stacking
        for key, offsets in self.pol.metadata["obs_delta_indices"].items():
            if key == "observation.language":
                self.assertIsInstance(self.obs[key], str)
            else:
                self.assertEqual(self.obs[key].shape[0], len(offsets))


class EndToEndWebsocket(unittest.TestCase):
    @staticmethod
    def _free_port():
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        p = s.getsockname()[1]
        s.close()
        return p

    def test_server_client_roundtrip(self):
        port = self._free_port()
        env = {**os.environ,
               "UNIBOT_SUBMISSION_TOKEN": "e2e-token",
               "UNIBOT_CONTROL_SPACE": "joint"}
        srv = subprocess.Popen(
            [sys.executable, str(ROOT / "example" / "run_server.py"), str(port)],
            cwd=str(ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        try:
            # wait until the server accepts a connection
            deadline = 100
            for _ in range(deadline):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    import time
                    time.sleep(0.1)
            else:
                self.fail(f"server did not start:\n{srv.stdout.read() if srv.stdout else ''}")
            probe = subprocess.run(
                [sys.executable, str(ROOT / "example" / "run_client.py"),
                 f"ws://127.0.0.1:{port}"],
                cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(probe.returncode, 0, probe.stdout + probe.stderr)
            self.assertIn("All steps passed validation", probe.stdout)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
            if srv.stdout:
                srv.stdout.close()


if __name__ == "__main__":
    unittest.main()
