import unittest

import torch

from estimator import EventAnticipator, cosine_error, detect_boundaries, est_rest_loss
from train_estimator import Video, regions


class EstimatorTest(unittest.TestCase):
    def test_batch_predictions_use_the_same_causal_history_as_streaming(self):
        torch.manual_seed(42)
        model = EventAnticipator(feature_dim=5, width=8, heads=2, history=3).eval()
        frames = torch.randn(8, 5)
        with torch.no_grad():
            batch = model.errors(frames, 1, len(frames))
            online = []
            for t in range(1, len(frames)):
                past = frames[max(0, t-3):t]
                padded = torch.cat((past, torch.full((3-len(past), 5), 99.)))
                prediction = model(padded[None], torch.tensor([len(past)]))
                online.append(cosine_error(prediction, frames[t]))
        torch.testing.assert_close(batch, torch.cat(online))

    def test_rest_windows_exclude_pre_video_padding(self):
        model = EventAnticipator(feature_dim=5, width=8, heads=2, history=3)
        frames = torch.randn(7, 5)
        labels = torch.tensor([0., 0., 0., 1., 0., 0., 1.])
        errors, region_labels, valid = regions(model, Video(frames, labels, [3, 6]), 1, 7, 3)
        self.assertEqual(valid.sum(1).tolist(), [1, 2, 3, 4, 4, 4])
        torch.testing.assert_close(region_labels[:, -1], labels[1:])
        loss, _, _ = est_rest_loss(errors, region_labels, valid)
        loss.backward()
        self.assertTrue(torch.isfinite(model.readout.grad).all())

    def test_obd_does_not_use_the_current_score_in_its_threshold_and_keeps_outliers(self):
        # 0.9 is immediately detectable against the flat history. It stays in
        # the queue and keeps the following slight rise from triggering a cut.
        self.assertEqual(detect_boundaries([.2, .2, .2, .9, .21, .22], 3, 1.5), [4])


if __name__ == "__main__":
    unittest.main()
