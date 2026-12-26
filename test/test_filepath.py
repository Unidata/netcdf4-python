import os, sys, shutil
import tempfile
import unittest
import netCDF4
import pathlib


def in_code_page(name):
    """On Windows, netcdf-c can only open file names in the ANSI code page."""
    if sys.platform != "win32":
        return True
    try:
        name.encode("mbcs")
    except UnicodeEncodeError:
        return False
    return True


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

    def test_non_ascii_names_on_disk(self):
        # which of these names are in the code page depends on the Windows language
        for name in filter(in_code_page, ("Plön", "測定")):
            for format in "NETCDF4", "NETCDF3_CLASSIC":
                with self.subTest(name=name, format=format), tempfile.TemporaryDirectory() as tmpdir:
                    filepath = os.path.join(tmpdir, name, name + ".nc")
                    os.mkdir(os.path.dirname(filepath))
                    with netCDF4.Dataset(filepath, "w", format=format) as nc:
                        assert nc.filepath() == filepath
                        nc.title = "created"
                    assert os.path.isfile(filepath)
                    with netCDF4.Dataset(filepath, "a") as nc:
                        nc.history = "appended"
                    with netCDF4.Dataset(filepath) as nc:
                        assert nc.filepath() == filepath
                        assert nc.ncattrs() == ["title", "history"]
                    with self.assertRaises(OSError):
                        netCDF4.Dataset(filepath, "x")

    @unittest.skipIf(in_code_page("\U0001f30a"), "needs a Windows code page without emoji")
    def test_name_not_in_code_page(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(UnicodeEncodeError):
                netCDF4.Dataset(os.path.join(tmpdir, "\U0001f30a.nc"), "w")
            assert os.listdir(tmpdir) == []

    @unittest.skipIf(not netCDF4.__has_nc_open_mem__, "missing `nc_open_mem`")
    def test_name_of_in_memory_dataset(self):
        # not a file, so the name can have any characters
        name = "\U0001f30a.nc"
        with netCDF4.Dataset(name, memory=self.netcdf_file.read_bytes()) as nc:
            assert nc.filepath() == name

    def test_filepath_uses_encoding_of_dataset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, b'Pl\xc3\xb6n.nc'.decode('cp1252'))
            with netCDF4.Dataset(filepath, "w", encoding="cp1252") as nc:
                assert nc.filepath() == filepath
                assert nc.createGroup("group").filepath() == filepath

    def test_no_such_file_raises(self):
        fname = 'not_a_nc_file.nc'
        with self.assertRaisesRegex(OSError, fname):
            netCDF4.Dataset(fname, 'r')
        # the name in the message is not garbled either
        fname = 'not_a_nc_file_\xf6.nc'
        with self.assertRaisesRegex(OSError, fname):
            netCDF4.Dataset(fname, 'r', encoding='cp1252')


if __name__ == '__main__':
    unittest.main()
