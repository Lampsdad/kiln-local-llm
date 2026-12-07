#!/usr/bin/env python3
"""download.py's checks that run before anything is fetched."""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import download  # noqa: E402


class Quant(unittest.TestCase):
    def run_unix(self, **env):
        base = {"V_ID": "qwen4-35b", "V_LABEL": "Qwen4-35B-A3B",
                "V_QUANTS": "Q8_0 Q4_K"}
        base.update(env)
        fetched = []
        with mock.patch.dict(os.environ, base, clear=False), \
                mock.patch.object(download, "build_too_old", lambda vid: False), \
                mock.patch.object(download, "kv", lambda *a: fetched.append(a) or {}), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            rc = download.unix()
        return rc, out.getvalue(), fetched

    def test_a_quant_the_model_lacks_stops_before_any_fetch(self):
        # A bare get is Qwen4 on a 32 GB NVIDIA card, so a 27B quant on
        # its own would ask for a Qwen4 file that does not exist.
        rc, out, fetched = self.run_unix(QUANT="UD-Q4_K_XL")
        self.assertEqual(rc, 1)
        self.assertEqual(fetched, [])
        self.assertIn("has no UD-Q4_K_XL quant", out)
        self.assertIn("VARIANT=base QUANT=UD-Q4_K_XL ./kiln.sh get", out)

    def test_the_27b_is_not_told_to_name_itself(self):
        rc, out, _ = self.run_unix(V_ID="base", V_LABEL="Qwen3.8-27B",
                                   V_QUANTS="UD-Q5_K_XL UD-Q4_K_XL",
                                   QUANT="Q4_K")
        self.assertEqual(rc, 1)
        self.assertNotIn("VARIANT=base", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
