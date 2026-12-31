import gc
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.testing import assert_array_equal

import netCDF4

NTHREADS = 8
FORMATS = ("NETCDF4", "NETCDF3_CLASSIC", "NETCDF4_CLASSIC", "NETCDF3_64BIT_OFFSET")


def data_of(i):
    return np.arange(20000, dtype="i4").reshape(100, 200) + i


def write(path, i, fmt="NETCDF4", **kwargs):
    with netCDF4.Dataset(path, "w", format=fmt) as nc:
        nc.createDimension("x", 100)
        nc.createDimension("y", 200)
        nc.title = f"file {i}"
        v = nc.createVariable("data", "i4", ("x", "y"), **kwargs)
        v.units = "m"
        v[:] = data_of(i)


def check(path, i):
    with netCDF4.Dataset(path) as nc:
        assert nc.title == f"file {i}"
        assert nc["data"].units == "m"
        assert_array_equal(nc["data"][:], data_of(i))
        assert_array_equal(nc["data"][i % 100, ::3], data_of(i)[i % 100, ::3])
        return nc.data_model


class ThreadsTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def map(self, function, items):
        with ThreadPoolExecutor(NTHREADS) as executor:
            return list(executor.map(function, items))

    def test_different_files(self):
        """Files with different formats can be written and read at the same time"""

        def roundtrip(i):
            path = self.dir / f"{i}.nc"
            fmt = FORMATS[i % len(FORMATS)]
            write(path, i, fmt)
            for _ in range(5):
                assert check(path, i) == fmt

        self.map(roundtrip, range(100))

    def test_same_dataset(self):
        """One Dataset can be read by several threads"""
        write(self.dir / "a.nc", 0, zlib=True, chunksizes=(10, 50))
        expected = data_of(0)
        with netCDF4.Dataset(self.dir / "a.nc") as nc:
            v = nc["data"]

            def read(i):
                assert_array_equal(v[i % 100], expected[i % 100])
                assert_array_equal(v[:, i % 200], expected[:, i % 200])

            self.map(read, range(2000))

    def test_garbage_collected(self):
        """Datasets that are closed by the garbage collector don't disturb other threads"""
        write(self.dir / "a.nc", 0)

        def read(i):
            nc = netCDF4.Dataset(self.dir / "a.nc")
            assert_array_equal(nc["data"][i % 100], data_of(0)[i % 100])

        self.map(read, range(300))
        # close the ones that are left, Windows can't delete open files
        gc.collect()

    @unittest.skipUnless(hasattr(os, "fork"), "needs fork")
    def test_fork(self):
        """A forked process can use netCDF4 while the parent has other threads reading"""
        write(self.dir / "a.nc", 0)
        code = """if True:
            import os, sys, threading, netCDF4
            stop = False
            def read():
                while not stop:
                    with netCDF4.Dataset(sys.argv[1]) as nc:
                        nc["data"][:]
            thread = threading.Thread(target=read)
            thread.start()
            status = 0
            for _ in range(20):
                pid = os.fork()
                if pid == 0:
                    with netCDF4.Dataset(sys.argv[1]) as nc:
                        ok = int(nc["data"][1, 1]) == 201
                    os._exit(0 if ok else 1)
                status |= os.waitpid(pid, 0)[1]
            stop = True
            thread.join()
            sys.exit(status != 0)
        """
        subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code, str(self.dir / "a.nc")],
            check=True,
            timeout=60,
        )

    def test_exit_with_daemon_thread(self):
        """The interpreter can exit while a daemon thread is reading"""
        write(self.dir / "a.nc", 0)
        code = """if True:
            import sys, threading, time, netCDF4
            nc = netCDF4.Dataset(sys.argv[1])
            def read():
                while True:
                    nc["data"][:]
            threading.Thread(target=read, daemon=True).start()
            time.sleep(0.2)
        """
        subprocess.run([sys.executable, "-c", code, str(self.dir / "a.nc")], timeout=60)


if __name__ == "__main__":
    unittest.main()
