"""Local checks for the A10 batch, checkpoint, and Modal result paths."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

from a10_overfit import checkpoint_record, save_progress
from backbone import VisionPatchLinear
from benchmark_a10 import EFFECTIVE_BATCH, full_batches, pack_update
from observe import full_epoch_updates
from train import restore


class A10Checks(unittest.TestCase):
    def test_patch_linear_matches_independent_conv3d_patches(self):
        convolution = torch.nn.Conv3d(3, 5, kernel_size=(2, 4, 4), stride=(2, 4, 4))
        patches = torch.randn(24, 3, 2, 4, 4)
        expected = convolution(patches).flatten(1)
        torch.testing.assert_close(VisionPatchLinear(convolution)(patches.flatten(1)), expected)

    def test_epoch_tail_carries_into_full_updates(self):
        events = [str(i) for i in range(769)]
        total = full_epoch_updates(len(events), 3, EFFECTIVE_BATCH)
        self.assertEqual(total, 72)
        updates = full_batches(events, total)
        draws = [event for update in updates for event in update]
        self.assertEqual(len(draws), 2304)
        self.assertEqual(set(draws[:769]), set(events))
        self.assertEqual(set(draws[769:1538]), set(events))
        self.assertEqual(len(draws[1538:]), 766)
        self.assertEqual(updates, full_batches(events, total))
        lengths = {event: int(event) for event in updates[24]}
        features = {event: torch.zeros(1, 1, 1, 2) for event in updates[24]}
        micros = pack_update(updates[24], 8, lengths, features)
        self.assertEqual([len(micro) for micro in micros], [8, 8, 8, 8])
        self.assertCountEqual([event for micro in micros for event, _ in micro], updates[24])

    def test_rolling_checkpoint_restores_optimizer(self):
        plan = {"device": "cpu"}
        net = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(net.parameters(), lr=2e-5)
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            for step in (10, 20):
                optimizer.zero_grad()
                net(torch.ones(1, 3)).square().sum().backward()
                optimizer.step()
                save_progress(directory, net, optimizer, step, plan)

            path, = directory.glob("progress-*.pt")
            self.assertEqual(path.name, "progress-000020.pt")
            resumed = torch.nn.Linear(3, 2)
            resumed_optimizer = torch.optim.AdamW(resumed.parameters())
            self.assertEqual(restore(path, resumed, resumed_optimizer, plan), 20)
            torch.testing.assert_close(resumed.weight, net.weight)
            self.assertTrue(all(state["step"].item() == 2 for state in resumed_optimizer.state.values()))


@unittest.skipUnless(find_spec("modal"), "Modal SDK required")
class ModalChecks(unittest.TestCase):
    def test_timeout_and_preemption_are_retryable(self):
        from modal.exception import FunctionTimeoutError, RemoteError
        from modal_a10_overfit import retry_phase

        self.assertEqual(retry_phase(FunctionTimeoutError("timed out")), "timed_out")
        self.assertEqual(retry_phase(RemoteError("aborted due to preemption")), "preempted")
        self.assertIsNone(retry_phase(RemoteError("invalid input")))

    def test_resume_uses_the_run_volume(self):
        from modal_a10_overfit import previous_observe100_run, write_json

        with tempfile.TemporaryDirectory() as root:
            project = Path(root)
            run = project / "runs" / "modal-a10-observe100-ln-example"
            run.mkdir(parents=True)
            storage = {"volume": "haoyu-stage1-a10-observe100-example", "environment": "main"}
            write_json(run / "storage.json", storage)
            write_json(run / "status.json", {"phase": "timed_out", "attempt": 2})
            with patch("modal_a10_overfit.ROOT", project):
                self.assertEqual(previous_observe100_run(run),
                                 (storage["volume"], {"phase": "timed_out", "attempt": 2}))
                write_json(run / "storage.json", {**storage, "volume": "different-volume"})
                with self.assertRaisesRegex(ValueError, "do not match"):
                    previous_observe100_run(run)

    def test_workload_image_uploads_selected_sources(self):
        import modal_a10_short

        builder = MagicMock()
        for method in ("apt_install", "pip_install_from_requirements", "env", "pip_install",
                       "run_function", "add_local_file", "add_local_dir"):
            getattr(builder, method).return_value = builder
        bundle = Path("test-bundle")
        with patch.object(modal_a10_short.modal.Image, "debian_slim", return_value=builder):
            image = modal_a10_short.workload_image(bundle, ("a10_overfit.py", "generation.py"))
        self.assertIs(image, builder)
        uploaded = {call.args[0].name for call in builder.add_local_file.call_args_list}
        self.assertEqual(uploaded, {"config.json", *modal_a10_short.WORKLOAD_SOURCES,
                                    "a10_overfit.py", "generation.py"})
        builder.add_local_dir.assert_called_once_with(bundle, "/opt/benchmark-input")

    def test_receive_deduplicates_checkpoint_and_saves_two_splits(self):
        from modal_a10_overfit import download_checkpoints, receive, write_json

        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            run = Path(root)
            path = run / "step-000072.pt"
            payload = b"checkpoint contents"
            path.write_bytes(payload)
            checkpoint = checkpoint_record(path)
            path.unlink()
            write_json(run / "checkpoint-manifest.json", [checkpoint])
            manifest = receive(iter([
                ("feature_checkpoint", {"split": "train", "done": 769, "total": 769}),
                ("checkpoint", checkpoint),
                ("validation", ({"step": 72}, [{"event": "val/0"}])),
                ("test", ({"step": 72}, [{"event": "test/0"}])),
                ("status", {"phase": "complete", "step": 72, "total": 72}),
            ]), run, "app", attempt=2)
            self.assertEqual(manifest, [checkpoint])
            self.assertEqual(json.loads((run / "status.json").read_text())["attempt"], 2)
            self.assertEqual(json.loads((run / "validation.json").read_text())["events"], [{"event": "val/0"}])
            self.assertEqual(json.loads((run / "test.json").read_text())["events"], [{"event": "test/0"}])
            volume = MagicMock()
            volume.read_file.return_value = iter([payload[:5], payload[5:]])
            download_checkpoints(volume, manifest, run)
            self.assertEqual(path.read_bytes(), payload)
