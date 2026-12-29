import unittest, os, tempfile
from packaging.version import Version
from numpy.testing import assert_array_almost_equal
import netCDF4

# test udf_slot Dataset kwarg (issue #1490), used to select a user-defined
# format (UDF) for files with no magic number. The mmCIF read test only runs
# if the NetCDF Expansion Pack (NEP) mmCIF reader is registered with netcdf-c
# (e.g. via NCRCENV_RC pointing to NEP's .ncrc).

NC_ENOTBUILT = -128 # nc_open error if no format is registered for a slot

MMCIF = """\
data_TINY
#
_entry.id TINY
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . VAL A 1 1 ? 6.204 16.869 4.854 1.00 49.05 1 A 1
ATOM 2 C CA . VAL A 1 1 ? 6.913 17.759 4.607 1.00 43.14 1 A 1
ATOM 3 C C . VAL A 1 1 ? 8.504 17.378 4.797 1.00 24.80 1 A 1
#
"""
CARTN_X = [6.204, 6.913, 8.504]

has_udf = Version(netCDF4.__netcdf4libversion__.split('-')[0]) >= Version('4.10.0')

def _open_errno(filename, slot):
    """errno from opening filename with udf_slot=slot (0 if it opens)"""
    try:
        with netCDF4.Dataset(filename, udf_slot=slot) as ds:
            # set in UDFSlotTestCase.setUp
            assert 'is_netcdf' not in ds.ncattrs(), f"udf_slot={slot} was ignored"
        return 0
    except OSError as e:
        return e.errno

def _write(text):
    f = tempfile.NamedTemporaryFile(suffix='.cif', delete=False, mode='w')
    f.write(text)
    f.close()
    return f.name

def _has_nep_mmcif():
    # only False if netcdf-c says that nothing is registered for the slot, so
    # that the read test fails (instead of being skipped) for any other error.
    if not has_udf:
        return False
    filename = _write(MMCIF)
    try:
        return _open_errno(filename, netCDF4.NEP_UDF_MMCIF) != NC_ENOTBUILT
    finally:
        os.remove(filename)

has_nep_mmcif = _has_nep_mmcif()


class UDFSlotTestCase(unittest.TestCase):

    def setUp(self):
        self.file = tempfile.NamedTemporaryFile(suffix='.nc', delete=False).name
        with netCDF4.Dataset(self.file, 'w') as ds:
            ds.is_netcdf = 'yes'

    def tearDown(self):
        os.remove(self.file)

    @unittest.skipIf(has_udf, "only for netcdf-c < 4.10.0")
    def test_missing_feature(self):
        """udf_slot requires netcdf-c >= 4.10.0"""
        with self.assertRaises(netCDF4.NetCDF4MissingFeatureException):
            netCDF4.Dataset(self.file, udf_slot=netCDF4.NEP_UDF_MMCIF)

    def test_open_modes(self):
        """only allowed for plain read-only opens"""
        slot = netCDF4.NEP_UDF_MMCIF
        for kwargs in (dict(mode='w'), dict(mode='a'), dict(mode='r+'),
                       dict(mode='rs'), dict(mode='r', diskless=True)):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                netCDF4.Dataset(self.file, udf_slot=slot, **kwargs)
        with open(self.file, 'rb') as f:
            buf = f.read()
        with self.assertRaises(ValueError):
            netCDF4.Dataset('inmemory.nc', memory=buf, udf_slot=slot)
        # udf_slot=None is the default
        netCDF4.Dataset(self.file, udf_slot=None).close()

    @unittest.skipUnless(has_udf, "udf_slot requires netcdf-c >= 4.10.0")
    def test_invalid_slots(self):
        for slot in (-1, 64):
            with self.assertRaises(ValueError):
                netCDF4.Dataset(self.file, udf_slot=slot)
        for slot in ('8', 8.0):
            with self.assertRaises(TypeError):
                netCDF4.Dataset(self.file, udf_slot=slot) # type: ignore[arg-type]

    @unittest.skipUnless(has_udf, "udf_slot requires netcdf-c >= 4.10.0")
    def test_slot_reaches_netcdf_c(self):
        """netcdf-c uses the requested slot, instead of detecting the format"""
        # netcdf-c has either 10 or 64 slots, depending on the version.
        try:
            nslots = 64
            _open_errno(self.file, 10)
        except ValueError:
            nslots = 10
        # _open_errno checks that the file isn't read as netCDF. Skip the slot
        # used by NEP's nxCDF, which is a reader for netCDF-4 files.
        errnos = [_open_errno(self.file, slot) for slot in range(nslots)
                  if slot != netCDF4.NEP_UDF_NXCDF]
        # NEP's CDF and DICOM readers aren't in any of the packages used for
        # testing, so there is always at least one unused slot.
        self.assertIn(NC_ENOTBUILT, errnos)


@unittest.skipUnless(has_nep_mmcif, "NEP mmCIF reader not registered")
class NEPmmCIFTestCase(unittest.TestCase):

    def setUp(self):
        # without the leading data_ magic number netcdf-c can't detect the format
        self.file = _write("# no magic number\n" + MMCIF)

    def tearDown(self):
        os.remove(self.file)

    def runTest(self):
        """open mmCIF file with no magic number using NEP_UDF_MMCIF"""
        with self.assertRaises(OSError):
            netCDF4.Dataset(self.file)
        with netCDF4.Dataset(self.file, udf_slot=netCDF4.NEP_UDF_MMCIF) as ds:
            assert ds.entry_id == 'TINY'
            assert len(ds.dimensions['atom']) == 3
            assert_array_almost_equal(ds['atom_site_Cartn_x'][0], CARTN_X)


if __name__ == '__main__':
    unittest.main()
