import os
import subprocess
import sys
import sysconfig
import unittest

FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


@unittest.skipUnless(FREE_THREADED, "needs a free-threaded build")
class FreeThreadingTestCase(unittest.TestCase):
    def test_import_keeps_gil_disabled(self):
        # in a fresh interpreter, as importing a module that doesn't declare
        # free-threading support enables the GIL for the rest of the process
        env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
        result = subprocess.run(
            [sys.executable, "-c", "import netCDF4"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        # cftime (imported by netCDF4) may still enable the GIL, depending on
        # its version, so only check that netCDF4 itself doesn't
        self.assertNotIn("netCDF4._netCDF4", result.stderr)


if __name__ == "__main__":
    unittest.main()
