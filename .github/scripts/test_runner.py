"""Changing the worker count must never lose a test or run it twice."""
import hermetic  # noqa: F401  (first: moves this to a private copy)
import unittest
from unittest import mock

import run_tests as runner


class Scheduling(unittest.TestCase):
    def test_every_case_is_scheduled_once(self):
        # The runner uses class names for shared fixtures and method names
        # for the longer terminal and batch tests.
        suite = unittest.TestSuite()
        for name in ("OnlyOurs", "CursorHookScript", "Other"):
            cls = type(name, (unittest.TestCase,), {})
            for method in ("test_estimated_speed_keeps_its_place_before_download",
                           "test_key_set_stores_the_key_exactly_as_typed",
                           "test_a", "test_b", "test_c", "test_d", "test_e"):
                setattr(cls, method, lambda self: None)
                suite.addTest(cls(method))
        for module in ("test_server", "test_judge", "test_tunnel",
                       "test_tui", "test_windows_cli", "test_selfupdate"):
            for count in range(2, 9):
                with self.subTest(module=module, count=count):
                    parts = [runner.partition(suite, module, i, count)
                             for i in range(count)]
                    self.assertCountEqual([t for part in parts for t in part], suite)
                    if module == "test_judge":
                        for i, part in enumerate(parts):
                            for case in part:
                                self.assertEqual(type(case).__name__ == "CursorHookScript",
                                                 i != 0)

    def test_serial_and_new_files_stay_whole(self):
        for platform in ("win32", "linux", "darwin"):
            with mock.patch.object(runner.sys, "platform", platform):
                self.assertEqual(runner.group_for("test_new"), "main")
                self.assertEqual(list(runner.batches(["test_new"], 8)),
                                 [("test_new", ["-m", "unittest", "-v", "test_new"])])
                self.assertEqual(list(runner.batches(["test_judge"], 1)),
                                 [("test_judge", ["-m", "unittest", "-v", "test_judge"])])


if __name__ == "__main__":
    unittest.main()
