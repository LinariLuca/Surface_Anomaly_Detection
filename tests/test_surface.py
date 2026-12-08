import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from surface_anomaly import config, detect, evaluate
from surface_anomaly.detectors import PCA, ConvAE, MeanImage, image_score
from surface_anomaly.synth import DEFECTS, SIZE, TEXTURES, defective, make_set, normal


class SynthTest(unittest.TestCase):
    def test_shapes_range_and_labels(self):
        images, masks, kinds = make_set("metal", 5, 3, seed=0)
        self.assertEqual(images.shape, (5 + 3 * len(DEFECTS), SIZE, SIZE))
        self.assertTrue(images.min() >= 0 and images.max() <= 1)
        self.assertEqual(list(kinds[:5]), ["good"] * 5)
        self.assertEqual(masks[:5].sum(), 0)                       # good surfaces have no damaged pixel
        self.assertTrue(all(masks[5:].reshape(len(masks) - 5, -1).sum(axis=1) >= 5))  # every defect marks some pixels

    def test_same_seed_same_images_different_seed_different_images(self):
        a, b, c = (make_set("fabric", 3, 1, seed=s)[0] for s in (7, 7, 8))
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_every_surface_and_defect_works(self):
        rng = np.random.default_rng(0)
        for texture in TEXTURES:
            for kind in DEFECTS:
                image, mask = defective(texture, kind, rng)
                self.assertEqual(image.shape, (SIZE, SIZE))
                self.assertEqual(mask.dtype, bool)
        with self.assertRaises(ValueError):
            normal("wood", rng)

    def test_patch_defect_keeps_the_brightness(self):
        """The structural defect must not be findable by brightness alone, otherwise the test would be unfair."""
        rng = np.random.default_rng(1)
        for texture in TEXTURES:
            gaps = []
            for _ in range(30):
                image, mask = defective(texture, "patch", rng)
                gaps.append(abs(image[mask].mean() - image[~mask].mean()))
            self.assertLess(np.mean(gaps), 0.04, texture)


class DetectorsTest(unittest.TestCase):
    def test_mean_image_is_perfect_on_a_copy_of_the_training_image_and_sees_a_change(self):
        good = np.tile(np.random.default_rng(0).random((SIZE, SIZE), dtype=np.float32), (10, 1, 1))
        model = MeanImage().fit(good)
        self.assertLess(model.anomaly_maps(good[:1]).max(), 1e-10)
        bad = good[:1].copy()
        bad[0, 20:30, 20:30] += 0.5
        self.assertGreater(model.anomaly_maps(bad).max(), 0.05)

    def test_pca_rebuilds_what_is_in_its_span_and_not_what_is_outside(self):
        rng = np.random.default_rng(0)
        basis = rng.random((3, SIZE, SIZE))
        good = np.tensordot(rng.random((200, 3)), basis, axes=1).astype(np.float32)
        model = PCA(components=3).fit(good)
        self.assertLess(model.anomaly_maps(good[:5]).max(), 1e-6)
        bad = good[:1].copy()
        bad[0, 30:40, 30:40] += 1.0                        # a blob that no combination of the 3 patterns can draw
        self.assertGreater(model.anomaly_maps(bad).max(), 0.1)

    def test_autoencoder_learns_saves_and_reloads(self):
        images = make_set("fabric", 64, 0, seed=0)[0]
        model = ConvAE(epochs=6, latent=16).fit(images)
        self.assertLess(model.losses[-1], 0.5 * model.losses[0])        # it really learns
        with tempfile.TemporaryDirectory() as folder:
            model.save(Path(folder) / "m.pt")
            again = ConvAE.load(Path(folder) / "m.pt")
        self.assertTrue(np.allclose(model.anomaly_maps(images[:4]), again.anomaly_maps(images[:4]), atol=1e-6))
        self.assertEqual(again.latent, 16)

    def test_image_score_is_the_strongest_spot(self):
        maps = np.zeros((2, SIZE, SIZE))
        maps[1, 5, 5] = 3.0
        self.assertEqual(list(image_score(maps)), [0.0, 3.0])


class EvaluateTest(unittest.TestCase):
    def test_bootstrap_of_a_perfect_and_of_a_random_scorer(self):
        rng = np.random.default_rng(0)
        labels = np.r_[np.zeros(100), np.ones(100)].astype(int)
        boot = evaluate.bootstrap_auroc(labels, {"perfect": labels.astype(float), "random": rng.random(200)}, rounds=200)
        self.assertTrue(np.all(boot["perfect"] == 1.0))
        self.assertAlmostEqual(boot["random"].mean(), 0.5, delta=0.05)
        self.assertEqual(len(boot["perfect"]), len(boot["random"]))     # same re-draws for every method

    def test_threshold_lets_about_5_percent_of_good_images_raise_an_alarm(self):
        scores = np.random.default_rng(0).random(2000)
        self.assertAlmostEqual((scores > evaluate.alarm_threshold(scores)).mean(), config.FALSE_ALARM_RATE, delta=0.01)


class DetectTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        good = make_set("fabric", 128, 0, seed=0)[0]
        ConvAE(epochs=8, latent=16).fit(good).save(Path(self.folder.name) / "ae_fabric.pt")
        patcher = mock.patch.object(config, "MODELS", Path(self.folder.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        detect._model_and_threshold.cache_clear()
        self.addCleanup(detect._model_and_threshold.cache_clear)
        self.addCleanup(self.folder.cleanup)

    def test_load_gray_resizes_and_scales(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.png"
            Image.fromarray((np.random.default_rng(0).random((200, 300, 3)) * 255).astype(np.uint8)).save(path)
            gray = detect.load_gray(path)
        self.assertEqual(gray.shape, (SIZE, SIZE))
        self.assertTrue(0 <= gray.min() and gray.max() <= 1)

    def test_a_hole_scores_higher_than_a_good_surface_and_unknown_surface_is_refused(self):
        rng = np.random.default_rng(5)
        good = detect.inspect_array(normal("fabric", rng), "fabric")
        hole = detect.inspect_array(defective("fabric", "hole", rng)[0], "fabric")
        self.assertGreater(hole["score"], good["score"])
        self.assertTrue(hole["defective"])
        with self.assertRaises(ValueError):
            detect.inspect_array(normal("fabric", rng), "wood")

    def test_inspect_file_writes_a_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder) / "in.png", Path(folder) / "out.png"
            Image.fromarray((normal("fabric", np.random.default_rng(2)) * 255).astype(np.uint8)).save(source)
            message = detect.inspect_file(source, "fabric", str(out))
            self.assertTrue(out.exists() and Image.open(out).width == 2 * SIZE * 4)
        self.assertIn("score", message)

    def test_window_builds_and_shows_a_sample(self):
        import tkinter
        try:
            root = tkinter.Tk()
        except tkinter.TclError:
            self.skipTest("no display")
        root.withdraw()                                  # never opens a visible window
        from surface_anomaly.gui import App
        app = App(root)
        app.texture.set("fabric")
        app.damaged()
        self.assertIn(app.verdict.cget("text"), ("DEFECT SUSPECTED", "Looks good"))
        root.destroy()


if __name__ == "__main__":
    unittest.main()
