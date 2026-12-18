import os
from pathlib import Path
import tempfile
import unittest

import netCDF4


class PluginPathTestCase(unittest.TestCase):
    @unittest.skipUnless(netCDF4.__has_plugin_path__, "requires netCDF-C 4.9.3")
    def test_plugin_path(self):
        original = netCDF4.get_plugin_path()
        env = os.environ.get("HDF5_PLUGIN_PATH")
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first directory"
            second = Path(tmp) / "second"
            first.mkdir()
            second.mkdir()
            try:
                netCDF4.set_plugin_path([first, str(second)])
                self.assertEqual(netCDF4.get_plugin_path(), [str(first), str(second)])
                self.assertEqual(os.environ.get("HDF5_PLUGIN_PATH"), env)

                # A bad second path must not replace the existing list.
                with self.assertRaises(ValueError):
                    netCDF4.set_plugin_path([second, "bad\0path"])
                self.assertEqual(netCDF4.get_plugin_path(), [str(first), str(second)])

                netCDF4.set_plugin_path(str(second))
                self.assertEqual(netCDF4.get_plugin_path(), [str(second)])
                netCDF4.set_plugin_path([])
                self.assertEqual(netCDF4.get_plugin_path(), [])
            finally:
                netCDF4.set_plugin_path(original)
        self.assertEqual(netCDF4.get_plugin_path(), original)

    @unittest.skipIf(netCDF4.__has_plugin_path__, "requires older netCDF-C")
    def test_unavailable(self):
        with self.assertRaises(netCDF4.NetCDF4MissingFeatureException):
            netCDF4.get_plugin_path()
        with self.assertRaises(netCDF4.NetCDF4MissingFeatureException):
            netCDF4.set_plugin_path([])


if __name__ == "__main__":
    unittest.main()