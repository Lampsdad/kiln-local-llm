"""Model discovery must stay cheap on a Windows drive mounted under WSL.

Count filesystem calls instead of timing them. Use only temporary files.
"""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.dont_write_bytecode = True
from kiln.core import config, control, features, hardware, inventory, plan


class Discovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.models = self.root / "models"
        self.models.mkdir()
        for patch in (mock.patch.object(plan, "MODELS_DIR", str(self.models)),
                      mock.patch.object(config, "PATH", str(self.root / "config.json")),
                      mock.patch.dict(os.environ)):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("KILN_SLOTS", None)

    def put(self, family, quant):
        fam = hardware.MODELS[family]
        for name in hardware.weights_files(fam, quant):
            (self.models / name).write_bytes(b"x")
        return self.models / hardware.weights_file(fam, quant)

    def rows(self):
        return {r["id"]: r for r in control.model_rows(32768, "base")}

    def test_one_listing_and_one_lookup_per_present_file(self):
        first = self.put("qwen4-35b", "Q4_K")
        self.put("qwen4-35b", "Q8_0")
        self.put("base", "UD-Q5_K_XL")
        self.put("ablit", "UD-Q5_K_XL")
        head = next(iter(hardware.MODELS["base"]["mtp_heads"].values())).local
        (self.models / head).write_bytes(b"x")
        (self.models / "unrelated.txt").touch()
        config.set_slots(2)
        features.known()
        paths = []

        def count(fn):
            def wrapped(path, *args, **kwargs):
                if isinstance(path, (str, Path)) and Path(path).parent == self.models:
                    paths.append(Path(path).name)
                return fn(path, *args, **kwargs)
            return wrapped

        with mock.patch.object(os, "listdir", wraps=os.listdir) as listed, \
                mock.patch.object(os, "stat", count(os.stat)), \
                mock.patch.object(os, "lstat", count(os.lstat)), \
                mock.patch.object(config, "read", wraps=config.read) as read:
            rows = self.rows()
        listed.assert_called_once_with(str(self.models))
        read.assert_called_once()
        self.assertCountEqual(paths, [p.name for p in self.models.glob("*.gguf")])
        self.assertEqual(rows["base"]["disk"]["kept"][0][0], head)
        self.assertTrue(rows["ablit"]["has_mtp_head"])
        self.assertIn(first.name, rows["qwen4-35b"]["disk"]["files"])
        self.assertEqual([q["quant"] for q in rows["qwen4-35b"]["quant_options"]],
                         ["Q8_0", "Q4_K"])

    def test_new_poll_sees_missing_empty_replaced_and_removed_files(self):
        self.models.rmdir()
        self.assertIsNone(self.rows()["9b"]["disk"])
        self.models.mkdir()
        weights = self.put("9b", "Q8_0")
        self.assertEqual(self.rows()["9b"]["quant"], "Q8_0")
        weights.write_bytes(b"")
        row = self.rows()["9b"]
        self.assertEqual(row["quant"], "")
        self.assertEqual(row["disk"]["files"], [weights.name])
        self.put("9b", "Q8_0")
        self.assertEqual(self.rows()["9b"]["quant"], "Q8_0")
        weights.unlink()
        self.assertIsNone(self.rows()["9b"]["disk"])

    def test_paths_can_be_read_without_listing_the_directory(self):
        self.put("9b", "Q8_0")
        with mock.patch.object(os, "listdir", side_effect=PermissionError):
            self.assertEqual(self.rows()["9b"]["quant"], "Q8_0")

    def test_planning_uses_all_part_sizes_and_extras(self):
        weights = self.put("qwen4-35b", "Q4_K")
        parts = hardware.parts_of(str(weights))
        fam = hardware.MODELS["qwen4-35b"]
        extras = [self.models / next(iter(fam[key].values())).local
                  for key in ("mtp_heads", "mmproj")]
        for i, path in enumerate(parts + extras, 1):
            with open(path, "wb") as f:
                f.truncate(i * hardware.MIB)
        disk = inventory.scan(self.models)
        self.assertEqual(hardware.weights_bytes(str(weights), disk), 6 * hardware.MIB)
        files = plan.on_disk("qwen4-35b", disk)
        self.assertEqual([hardware.file_mib(p, disk) for p in files[1:]], [4, 5])
        self.assertEqual(plan.planned_ctx("qwen4-35b", files, 32768, disk=disk),
                         plan.planned_ctx("qwen4-35b", files, 32768))
        os.unlink(parts[-1])
        fresh = inventory.scan(self.models)
        with self.assertRaises(FileNotFoundError):
            hardware.weights_bytes(str(weights), fresh)
        row = self.rows()["qwen4-35b"]
        self.assertEqual(row["quant"], "")
        self.assertCountEqual(row["disk"]["files"],
                              [Path(p).name for p in parts[:-1] + extras])

    def test_case_only_differences_follow_the_actual_filesystem(self):
        name = "Qwen3.8-9B-Q8_0.gguf"
        (self.models / name.lower()).write_bytes(b"x")
        expected = "Q8_0" if (self.models / name).is_file() else ""
        self.assertEqual(self.rows()["9b"]["quant"], expected)

    def test_links_use_target_bytes_for_fit_and_link_itself_for_removal(self):
        target = self.root / "elsewhere"
        target.write_bytes(b"weights")
        link = self.models / "Qwen3.8-9B-Q8_0.gguf"
        try:
            link.symlink_to(target)
        except OSError as e:
            self.skipTest("symlinks unavailable: %s" % e)
        disk = inventory.scan(self.models)
        self.assertEqual(disk.size(link.name), 7)
        self.assertTrue(stat.S_ISLNK(disk.entry(link.name).st_mode))
        self.assertEqual(disk.entry(link.name).st_size, os.lstat(link).st_size)
        self.assertEqual(self.rows()["9b"]["quant"], "Q8_0")
        target.unlink()
        row = self.rows()["9b"]
        self.assertEqual(row["quant"], "")
        self.assertEqual(row["disk"]["files"], [link.name])

    def test_status_reads_fresh_settings_once_and_respects_slot_overrides(self):
        self.put("9b", "Q8_0")
        self.put("base", "UD-Q5_K_XL")
        # Exercise switch selection without probing local clients or services.
        for feature in features.known():
            if feature.board_rows:
                patch = mock.patch.object(feature, "board_rows", return_value=None)
                patch.start()
                self.addCleanup(patch.stop)
        with mock.patch.object(control, "sweep_logs"):
            ctl = control.Control()
        slow = {"machine": {"vram_mib": 32768}, "recommend": None,
                "llama": {"installed": False}}
        config.write({"default_model": "9b", "features": {"judge": True}})
        with mock.patch.object(ctl, "slow", return_value=slow), \
                mock.patch.object(control.server, "read_key", return_value=""), \
                mock.patch.object(control, "processes", return_value=(False, False)), \
                mock.patch.object(control, "_locate", return_value=("local", 0, False)), \
                mock.patch.object(config, "read", wraps=config.read) as read:
            status = ctl.status()
            self.assertEqual((status["start_default"], status["slots"]), ("9b", 2))
            config.write({"default_model": "base", "slots": 3})
            status = ctl.status()
            self.assertEqual((status["start_default"], status["slots"]), ("base", 3))
            os.environ["KILN_SLOTS"] = "1"
            status = ctl.status()
            self.assertEqual((status["slots"], status["slots_saved"]), (1, 3))
            self.assertEqual({r["slots"] for r in status["models"]}, {1})
        self.assertEqual(read.call_count, 3)


if __name__ == "__main__":
    unittest.main()
