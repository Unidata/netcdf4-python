import os, sys, shutil
import tempfile
import unittest
import netCDF4
import pathlib


@unittest.skipIf(not netCDF4.__has_nc_inq_path__, "missing `nc_inq_path`")
class test_filepath(unittest.TestCase):
    def setUp(self):
        self.netcdf_file = pathlib.Path(__file__).parent / "netcdf_dummy_file.nc"
        self.nc = netCDF4.Dataset(self.netcdf_file)

    def tearDown(self):
        self.nc.close()

    def test_filepath(self):
        assert self.nc.filepath() == str(self.netcdf_file)

    def test_filepath_with_non_ascii_characters(self):
        # create nc-file in a filepath using a cp1252 string
        tmpdir = tempfile.mkdtemp()
        filepath = os.path.join(tmpdir,b'Pl\xc3\xb6n.nc'.decode('cp1252'))
        nc = netCDF4.Dataset(filepath,'w',encoding='cp1252')
        filepatho = nc.filepath(encoding='cp1252')
        assert filepath == filepatho
        assert filepath.encode('cp1252') == filepatho.encode('cp1252')
        nc.close()
        shutil.rmtree(tmpdir)

    def test_create_in_missing_directory_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            parent = pathlib.Path(tmpdir)
            for format in ("NETCDF4", "NETCDF3_CLASSIC"):
                with self.subTest(format=format):
                    missing_path = parent / "missing" / "data.nc"
                    for mode in ("w", "x", "a"):
                        with self.subTest(mode=mode):
                            with self.assertRaises(FileNotFoundError) as error:
                                netCDF4.Dataset(missing_path, mode, format=format)
                            self.assertEqual(error.exception.filename, str(missing_path))
                            self.assertFalse(missing_path.parent.exists())

                    path = parent / f"{format}.nc"
                    with netCDF4.Dataset(path, "w", format=format) as dataset:
                        dataset.createDimension("x", 2)
                    with netCDF4.Dataset(path, "r") as dataset:
                        self.assertEqual(len(dataset.dimensions["x"]), 2)

    def test_no_such_file_raises(self):
        fname = 'not_a_nc_file.nc'
        with self.assertRaisesRegex(OSError, fname):
            netCDF4.Dataset(fname, 'r')


if __name__ == '__main__':
    unittest.main()
