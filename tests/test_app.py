import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app  # noqa: E402
import dpp4_bridge  # noqa: E402


def _make_jpeg_bytes(width: int = 120, height: int = 80, color=(90, 120, 150), orientation: int | None = None, exif_dt: str | None = None) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = color
    # Draw sharp checkerboard rectangle so focus/edge detectors have real texture
    cv2.rectangle(arr, (10, 10), (width - 10, height - 10), (220, 220, 220), 2)
    cv2.line(arr, (15, 15), (width - 15, height - 15), (20, 20, 20), 2)
    img = Image.fromarray(arr)
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    if exif_dt is not None:
        exif[0x9003] = exif_dt  # DateTimeOriginal (when read via subifd/exif)
        exif[0x0132] = exif_dt  # DateTime
    exif[0x0110] = "Canon EOS R5"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    return buf.getvalue()


class PhotoOrganizerTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.work = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_security_path_traversal_rejected(self):
        outside = self.work.parent / "outside_secret.jpg"
        outside.write_bytes(_make_jpeg_bytes())
        try:
            res = self.client.get(f"/api/thumbnail?folder={self.work}&file=../outside_secret.jpg&size=abc")
            self.assertEqual(res.status_code, 400)

            res_tp = self.client.post(
                "/api/top-picks/toggle",
                json={"folderPath": str(self.work), "filename": "../outside_secret.jpg", "action": "add"},
            )
            self.assertEqual(res_tp.status_code, 400)

            res_save = self.client.post(
                "/api/edit/save",
                json={"folderPath": str(self.work), "filename": "..\\outside_secret.jpg", "recipe": {}},
            )
            self.assertEqual(res_save.status_code, 400)
        finally:
            if outside.exists():
                outside.unlink()

    def test_thumbnail_invalid_size_and_subdir_lookup(self):
        top_dir = self.work / "Top Picks"
        top_dir.mkdir()
        img_path = top_dir / "pick_one.JPG"
        img_path.write_bytes(_make_jpeg_bytes(160, 100))

        # Should not 500 on invalid size; should find image inside Top Picks/
        res = self.client.get(f"/api/thumbnail?folder={self.work}&file=pick_one.JPG&size=notanumber")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.mimetype, "image/jpeg")

    def test_burst_clustering_ignores_same_mtime_without_exif_and_clusters_real_exif(self):
        # 1. Two non-sequential images WITHOUT EXIF datetime written at the exact same second
        alpha = self.work / "holiday_beach.JPG"
        beta = self.work / "portrait_cafe.JPG"
        Image.new("RGB", (120, 90), (80, 110, 140)).save(alpha, format="JPEG")
        Image.new("RGB", (120, 90), (140, 100, 80)).save(beta, format="JPEG")
        now_ts = alpha.stat().st_mtime
        os.utime(alpha, (now_ts, now_ts))
        os.utime(beta, (now_ts, now_ts))

        res = self.client.post("/api/scan", json={"path": str(self.work), "burstWindow": 1.0})
        data = res.get_json()
        self.assertEqual(res.status_code, 200)
        self.assertTrue(data["success"])
        self.assertEqual(len(data["burstGroups"]), 0)
        self.assertEqual(len(data["standalonePhotos"]), 2)

        # 2. Add two images WITH real EXIF DateTime within 1s -> should form 1 burst
        b1 = self.work / "CANON_A.JPG"
        b2 = self.work / "CANON_B.JPG"
        b1.write_bytes(_make_jpeg_bytes(160, 120, exif_dt="2026:10:15 12:00:00"))
        b2.write_bytes(_make_jpeg_bytes(160, 120, exif_dt="2026:10:15 12:00:01"))
        res2 = self.client.post("/api/scan", json={"path": str(self.work), "burstWindow": 1.0})
        data2 = res2.get_json()
        self.assertEqual(len(data2["burstGroups"]), 1)
        self.assertEqual(data2["burstGroups"][0]["totalShots"], 2)

    def test_exif_orientation_upright_and_preserved_on_save(self):
        # Save landscape buffer (160x90) tagged Orientation=6 (rotate 90 CW -> upright is 90x160)
        shot = self.work / "portrait_rotated.JPG"
        shot.write_bytes(_make_jpeg_bytes(width=160, height=90, orientation=6, exif_dt="2026:10:15 13:10:00"))

        loaded_bgr = app.load_image_bgr(shot)
        self.assertIsNotNone(loaded_bgr)
        h, w = loaded_bgr.shape[:2]
        self.assertGreater(h, w, "Expected EXIF Orientation=6 image to load upright (h > w)")

        res_save = self.client.post(
            "/api/edit/save",
            json={"folderPath": str(self.work), "filename": "portrait_rotated.JPG", "recipe": {"brightness": 0.5}},
        )
        self.assertEqual(res_save.status_code, 200)
        out_path = Path(res_save.get_json()["savedPath"])
        self.assertTrue(out_path.exists())
        with Image.open(out_path) as saved_im:
            self.assertGreater(saved_im.height, saved_im.width)
            saved_exif = saved_im.getexif()
            self.assertEqual(saved_exif.get(0x0112), 1)
            self.assertEqual(saved_exif.get(0x0110), "Canon EOS R5")

    def test_top_picks_copy_after_sorting_and_deduplicated_listing(self):
        review_dir = self.work / "Needs_Review"
        review_dir.mkdir()
        (review_dir / "IMG_5001.JPG").write_bytes(_make_jpeg_bytes(140, 100))

        # Copy from Needs_Review into Top Picks
        res = self.client.post(
            "/api/top-picks/toggle",
            json={"folderPath": str(self.work), "filename": "IMG_5001.JPG", "action": "add"},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertIn("IMG_5001.JPG", payload["affectedFiles"])

        # Add generated DPP4 artifacts in Top Picks and confirm they enrich rather than duplicate list
        top_dir = self.work / "Top Picks"
        (top_dir / "Edited_IMG_5001.JPG").write_bytes(_make_jpeg_bytes(140, 100))
        (top_dir / "DPP4_Edited_IMG_5001.JPG").write_bytes(_make_jpeg_bytes(140, 100))
        (top_dir / "IMG_5001_DPP4.JPG").write_bytes(_make_jpeg_bytes(140, 100))
        (top_dir / "IMG_5001.dr4").write_bytes(b"DR4MOCK")

        tp_res = self.client.get(f"/api/top-picks?folder={self.work}")
        items = tp_res.get_json()["items"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["filename"], "IMG_5001.JPG")
        self.assertTrue(items[0]["hasEdited"])
        self.assertTrue(items[0]["hasDpp4Edited"])
        self.assertTrue(items[0]["hasDr4"])

    def test_recipe_rgb_transforms_respond_to_kelvin_alo_and_monochrome(self):
        base = np.full((64, 64, 3), (70, 90, 130), dtype=np.uint8)
        bright = app._apply_dpp4_recipe_rgb(
            base,
            {"brightness": 1.0, "colorTempK": 5400, "alo": "Strong", "contrast": 1, "unsharpStrength": 0},
        )
        self.assertGreater(float(np.mean(bright)), float(np.mean(base)))

        warm = app._apply_dpp4_recipe_rgb(base, {"colorTempK": 7200, "alo": "Off", "unsharpStrength": 0})
        cool = app._apply_dpp4_recipe_rgb(base, {"colorTempK": 3600, "alo": "Off", "unsharpStrength": 0})
        self.assertGreater(
            float(np.mean(warm[:, :, 0])) - float(np.mean(warm[:, :, 2])),
            float(np.mean(cool[:, :, 0])) - float(np.mean(cool[:, :, 2])),
        )

        mono = app._apply_dpp4_recipe_rgb(base, {"pictureStyle": "Monochrome", "unsharpStrength": 0})
        self.assertLess(float(np.std(mono[32, 32])), 2.0)

    def test_live_online_reference_pixel_metrics_blending(self):
        fake_ref_bytes = _make_jpeg_bytes(80, 60, color=(200, 140, 80))

        class FakeResp:
            def __init__(self, content: bytes):
                self._c = content

            def read(self, _n: int = -1):
                return self._c

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        scene = {
            "focalLength": 85.0,
            "fNumber": 2.8,
            "iso": 200,
            "sceneCategory": "Portrait & Natural Skin Tones",
            "searchQuery": "portrait photography 85mm",
            "recommendedPictureStyle": "Portrait",
            "meanSaturation": 60.0,
            "hasFace": True,
        }
        api_json = b'{"query":{"pages":{"1":{"imageinfo":[{"thumburl":"https://upload.wikimedia.org/fake.jpg"}]}}}}'

        with mock.patch.object(app.urllib.request, "urlopen", side_effect=[FakeResp(api_json), FakeResp(fake_ref_bytes)]):
            refs = app._get_reference_presets_and_online_matches(scene, {})

        self.assertTrue(refs[0].get("liveAnalyzed"))
        self.assertEqual(refs[0].get("liveReferenceUrl"), "https://upload.wikimedia.org/fake.jpg")

    def test_dpp4_bridge_parser_and_endpoints(self):
        parsed = dpp4_bridge._parse_bridge_stdout("noise line\nDPP4_BRIDGE_JSON:{\"success\":true,\"guiOpened\":false}\n")
        self.assertTrue(parsed["success"])
        norm = dpp4_bridge._normalize_recipe({"brightness": "1.25", "colorSaturation": -2})
        self.assertAlmostEqual(norm["brightness"], 1.25)
        self.assertEqual(norm["colorSaturation"], -2.0)

        # Demo mode execution succeeds cross-platform
        demo_exec = self.client.post(
            "/api/edit/execute-dpp4",
            json={"folderPath": "", "filename": "IMG_3101.CR3", "recipe": {"brightness": 0.5}},
        )
        self.assertEqual(demo_exec.status_code, 200)
        self.assertTrue(demo_exec.get_json()["isDemo"])

        # Real folder with mocked DPP4 exe + blocked hung process reports 409 on GUI-only launch
        (self.work / "shot.JPG").write_bytes(_make_jpeg_bytes(100, 80))
        fake_exe = self.work / "Dpp4.exe"
        fake_exe.write_text("stub")
        with mock.patch.object(app, "_find_dpp4_exe", return_value=fake_exe), mock.patch.object(
            dpp4_bridge,
            "execute_dpp4_bridge",
            return_value={
                "success": True,
                "guiOpened": False,
                "blockedByHungProcess": True,
                "hungPids": [30528],
                "engine": {"attempted": False, "succeeded": False},
            },
        ):
            res_blocked = self.client.post(
                "/api/edit/launch-dpp4",
                json={"folderPath": str(self.work), "filename": "shot.JPG", "recipe": {}, "autoApply": False},
            )
            self.assertEqual(res_blocked.status_code, 409)
            self.assertTrue(res_blocked.get_json()["blockedByHungProcess"])

        # With native engine succeeding even while GUI is blocked, execute-dpp4 returns 200 with full engine artifacts
        with mock.patch.object(app, "_find_dpp4_exe", return_value=fake_exe), mock.patch.object(
            dpp4_bridge,
            "execute_dpp4_bridge",
            return_value={
                "success": True,
                "guiOpened": False,
                "blockedByHungProcess": True,
                "hungPids": [30528],
                "engine": {
                    "attempted": True,
                    "succeeded": True,
                    "dr4Written": True,
                    "dr4Path": str(self.work / "Top Picks" / "shot.dr4"),
                    "renderedSaved": True,
                    "renderedJpgPath": str(self.work / "Top Picks" / "DPP4_Edited_shot.JPG"),
                },
            },
        ):
            res_eng = self.client.post(
                "/api/edit/execute-dpp4",
                json={"folderPath": str(self.work), "filename": "shot.JPG", "recipe": {"brightness": 0.4}, "openGui": True},
            )
            self.assertEqual(res_eng.status_code, 200)
            body = res_eng.get_json()
            self.assertTrue(body["success"])
            self.assertTrue(body["autoApplied"])
            self.assertTrue(body["blockedByHungProcess"])
            self.assertTrue(body["dr4Path"].endswith("shot.dr4"))


if __name__ == "__main__":
    unittest.main()
