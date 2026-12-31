import os
import pathlib
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.testing import assert_array_equal

import netCDF4

SHAPE = (6, 500, 700)
CHUNKS = (2, 300, 400)
DATA = np.arange(np.prod(SHAPE), dtype="i4").reshape(SHAPE)


class DirectReadTestCase(unittest.TestCase):
    """Large reads of uncompressed data don't use the HDF5 library"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.tmp.name) / "a.nc"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, data=DATA, dtype="i4", unlimited=False, name="v", **kwargs):
        with netCDF4.Dataset(self.path, "w") as nc:
            group = nc.createGroup("a/b")
            for i, n in enumerate(data.shape):
                group.createDimension("xyz"[i], None if unlimited and i == 0 else n)
            kwargs.setdefault("chunksizes", CHUNKS)
            v = group.createVariable(name, dtype, ("x", "y", "z"), **kwargs)
            v[:] = data

    def check(self, data=DATA, name="v"):
        with netCDF4.Dataset(self.path) as nc:
            v = nc[f"a/b/{name}"]
            v.set_auto_mask(False)
            for index in (
                np.s_[:],
                np.s_[1:],
                np.s_[1:5, 7:, :],
                np.s_[:, 100:450, 50:650],
                np.s_[2],
                np.s_[:, :, 3:300],
                np.s_[::-1],
                np.s_[::2, ::3],
            ):
                got = v[index]
                assert_array_equal(got, data[index])
                self.assertEqual(got.shape, data[index].shape)
            return v

    def test_layouts(self):
        for kwargs in (
            {},
            {"contiguous": True, "chunksizes": None},
            {"unlimited": True},
            {"zlib": True},
            {"fletcher32": True},
            {"chunksizes": (1, 10, 10)},
            {"dtype": "f8"},
            {"dtype": "i2"},
            {"dtype": "f4", "endian": "big"},
            {"dtype": "f4", "endian": "little"},
        ):
            with self.subTest(**kwargs):
                data = DATA.astype(str(kwargs.get("dtype", "i4")))
                self.write(data, **kwargs)
                self.check(data)

    def test_repeated_reads(self):
        """Data that is read again comes from the chunk cache of HDF5"""
        self.write()
        for cache_size in (0, 2**20, 2**26):
            with self.subTest(cache_size=cache_size), netCDF4.Dataset(self.path) as nc:
                v = nc["a/b/v"]
                v.set_var_chunk_cache(size=cache_size)
                for _ in range(4):
                    assert_array_equal(v[:], DATA)
                    assert_array_equal(v[1:, 50:], DATA[1:, 50:])

    def test_threads(self):
        self.write()
        with netCDF4.Dataset(self.path) as nc, ThreadPoolExecutor(8) as executor:

            def read(i):
                # both a shared Dataset and one that is opened and closed here
                assert_array_equal(nc["a/b/v"][i % 3 :], DATA[i % 3 :])
                with netCDF4.Dataset(self.path) as other:
                    assert_array_equal(other["a/b/v"][:, i:], DATA[:, i:])

            list(executor.map(read, range(100)))

    def test_name_of_unrelated_dimension(self):
        """These variables have a different name in the HDF5 file"""
        self.write(name="y")
        self.check(name="y")

    def test_unwritten_chunks(self):
        self.write()
        expected = np.full((8, *SHAPE[1:]), netCDF4.default_fillvals["i4"], "i4")
        expected[:2] = DATA[:2]
        with netCDF4.Dataset(self.path, "w") as nc:
            group = nc.createGroup("a/b")
            for name, n in zip("xyz", expected.shape):
                group.createDimension(name, n)
            v = group.createVariable("v", "i4", tuple("xyz"), chunksizes=CHUNKS)
            v[:2] = DATA[:2]
        self.check(expected)

    def test_shorter_than_unlimited_dimension(self):
        with netCDF4.Dataset(self.path, "w") as nc:
            nc.createDimension("x", None)
            nc.createDimension("y", 700)
            long = nc.createVariable("long", "i4", ("x", "y"), chunksizes=(500, 700))
            short = nc.createVariable("short", "i4", ("x", "y"), chunksizes=(500, 700))
            long[:] = DATA[0].repeat(4, axis=0)
            short[:] = DATA[0]
        with netCDF4.Dataset(self.path) as nc:
            data = nc["short"][:]
            self.assertEqual(data.shape, (2000, 700))
            assert_array_equal(data[:500], DATA[0])
            self.assertTrue(data[500:].mask.all())

    def test_changes_of_other_dataset(self):
        """Data that another Dataset hasn't written to the file yet is not missed"""
        self.write()
        with netCDF4.Dataset(self.path, "a") as writer:
            writer["a/b/v"][:] = DATA + 1
            with netCDF4.Dataset(self.path) as reader:
                assert_array_equal(reader["a/b/v"][:], DATA + 1)
                writer["a/b/v"][:] = DATA + 2
                assert_array_equal(reader["a/b/v"][:], DATA + 2)

    @unittest.skipIf(sys.platform == "win32", "can't replace open files")
    def test_replaced_file(self):
        """The file that was opened is read, not a new one with the same name"""
        self.write()
        old = netCDF4.Dataset(self.path)
        os.rename(self.path, self.path.with_name("old.nc"))
        self.write(DATA + 1)
        with netCDF4.Dataset(self.path) as new:
            assert_array_equal(old["a/b/v"][:], DATA)
            assert_array_equal(new["a/b/v"][:], DATA + 1)
        old.close()

    def test_relative_path(self):
        self.write()
        cwd = os.getcwd()
        try:
            os.chdir(self.path.parent)
            nc = netCDF4.Dataset(self.path.name)
        finally:
            os.chdir(cwd)
        with nc:
            assert_array_equal(nc["a/b/v"][:], DATA)

    def test_closed(self):
        self.write()
        nc = netCDF4.Dataset(self.path)
        v = nc["a/b/v"]
        v[:]
        nc.close()
        with self.assertRaises(RuntimeError):
            v[:]
        # nothing keeps the file open
        netCDF4.Dataset(self.path, "a").close()


if __name__ == "__main__":
    unittest.main()
