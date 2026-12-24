import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient
from torch.nn import functional as F

from app.config import settings
from app.main import app
from app.services.explain import load_explainer
from src.data.datasets import fundus_tensor
from src.data.images import to_canonical
from src.data.labels import LABELS
from src.training.checkpoint import classifier


class ExplainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name) / "model.pt"
        cls.enterClassContext(patch.object(settings, "model_path", path))
        cls.enterClassContext(patch.object(settings, "image_size", 96))
        cls.addClassCleanup(load_explainer.cache_clear)
        cls.client = cls.enterClassContext(TestClient(app))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            cls.model = classifier("finetune", pretrained=False).eval()
        with torch.no_grad():
            cls.model[1].weight[0].zero_()
            cls.model[1].weight[1].abs_()
        torch.save(
            {
                "config": {"mode": "finetune", "size": 96},
                "labels": LABELS,
                "state_dict": cls.model.state_dict(),
            },
            path,
        )
        bgr = np.zeros((80, 120, 3), dtype=np.uint8)
        cv2.ellipse(bgr, (65, 40), (50, 35), 0, 0, 360, (50, 90, 180), -1)
        cls.png = cv2.imencode(".png", bgr)[1].tobytes()
        cls.rgb = to_canonical(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 96)

    def post(self, label="D", **fields):
        return self.client.post(
            "/explain",
            files={"file": ("eye.png", self.png, "image/png")},
            data={"label": label, **fields},
        )

    def test_map_matches_linear_cam_after_global_average_pooling(self):
        # For this architecture Grad-CAM is CAM up to a constant scale.
        image = fundus_tensor(self.rgb).unsqueeze(0)
        activations = []
        handle = self.model[0].layer4.register_forward_hook(
            lambda module, inputs, output: activations.append(output)
        )
        try:
            with torch.no_grad():
                probability = self.model(image)[0, 1].sigmoid().item()
        finally:
            handle.remove()
        weights = self.model[1].weight[1].detach()
        cam = torch.einsum("bchw,c->bhw", activations[0], weights).relu()
        expected = F.interpolate(cam[:, None], size=(96, 96), mode="bilinear")
        expected = (255 * expected / expected.max()).round().numpy()[0, 0]

        response = self.post(view="heatmap")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/png")
        self.assertAlmostEqual(
            float(response.headers["X-Class-Probability"]), probability
        )
        actual = cv2.imdecode(np.frombuffer(response.content, np.uint8), -1)
        self.assertEqual(actual.max(), 255)
        np.testing.assert_allclose(actual, expected, atol=1)

    def test_zero_map_leaves_overlay_unchanged(self):
        response = self.post(label="N")
        self.assertEqual(response.status_code, 200)
        overlay = cv2.imdecode(np.frombuffer(response.content, np.uint8), -1)
        np.testing.assert_array_equal(overlay, self.rgb[:, :, ::-1])

    def test_invalid_uploads(self):
        self.assertEqual(self.post(label="X").status_code, 422)
        self.assertEqual(self.post(view="unknown").status_code, 422)
        with patch.object(self, "png", b"invalid"):
            self.assertEqual(self.post().status_code, 400)
        for limit in ("MAX_BYTES", "MAX_PIXELS"):
            with patch(f"app.routers.explain.{limit}", 10):
                self.assertEqual(self.post().status_code, 413)

    def test_unavailable_checkpoint_does_not_break_service(self):
        with patch.object(
            settings, "model_path", settings.model_path.with_name("missing.pt")
        ):
            with self.assertLogs("app.routers.explain", level="ERROR"):
                self.assertEqual(self.post().status_code, 503)
            self.assertEqual(self.client.get("/health").status_code, 200)

    def test_nan_weights_return_503_and_are_not_cached(self):
        checkpoint = torch.load(settings.model_path, weights_only=True)
        path = settings.model_path.with_name("nan.pt")
        checkpoint["state_dict"]["1.weight"][LABELS.index("D"), 0] = float("nan")
        torch.save(checkpoint, path)
        with patch.object(settings, "model_path", path):
            with self.assertLogs("app.routers.explain", level="ERROR"):
                response = self.post()
                self.assertEqual(response.status_code, 503)
            self.assertNotIn("X-Class-Probability", response.headers)
            checkpoint["state_dict"] = self.model.state_dict()
            torch.save(checkpoint, path)
            self.assertEqual(self.post().status_code, 200)

    def test_nonfinite_outputs_return_503(self):
        with patch("app.routers.explain.load_explainer") as load:
            for value, probability in [
                (float("nan"), 0.5),
                (0.0, float("nan")),
                (float("inf"), 0.5),
            ]:
                with self.subTest(value=value, probability=probability):
                    load.return_value.return_value = (
                        torch.full((96, 96), value),
                        probability,
                    )
                    with self.assertLogs("app.routers.explain", level="ERROR"):
                        response = self.post(view="heatmap")
                        self.assertEqual(response.status_code, 503)
                    self.assertNotIn("X-Class-Probability", response.headers)

    def test_reject_incompatible_checkpoint(self):
        with self.assertRaises(ValueError):
            load_explainer(settings.model_path, 224)
        bad_path = settings.model_path.with_name("wrong_labels.pt")
        torch.save(
            {"config": {"mode": "finetune", "size": 96}, "labels": LABELS[::-1]},
            bad_path,
        )
        with self.assertRaises(ValueError):
            load_explainer(bad_path, 96)
