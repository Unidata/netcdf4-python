import tempfile
import unittest
import netCDF4
from numpy.testing import assert_array_equal
import numpy as np
import pathlib

test_dir = pathlib.Path(__file__).parent


class Test_Unsigned(unittest.TestCase):
    """
    Test autoconversion to unsigned ints when _Unsigned attribute is True.
    This attribute is is set by netcdf-java to designate unsigned
    integer data stored with a signed integer type in netcdf-3.
    If _Unsigned=True, a view to the data as unsigned integers is returned.
    set_autoscale can be used to turn this off (default is on)
    See issue #656 (pull request #658).
    """
    def test_unsigned_default_fill(self):
        # Unwritten values still use the signed storage type's default (issue #1547).
        dtype: str # otherwise mypy infers a dtype that createVariable doesn't accept (numpy >= 2.6)
        for dtype in ('i2', 'i4', 'i8', '>i2'):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / 'unsigned.nc'
                with netCDF4.Dataset(path, 'w') as ds:
                    ds.createDimension('x', 3)
                    v = ds.createVariable('v', np.dtype(dtype), ('x',),
                                          endian='big' if dtype.startswith('>') else 'native')
                    v[0] = 5
                    v[2] = -2
                    v._Unsigned = 'true'

                with netCDF4.Dataset(path) as ds:
                    v = ds['v']
                    data = v[:]
                    assert_array_equal(np.ma.getmaskarray(data), [False, True, False])
                    self.assertEqual(data[0], 5)
                    self.assertEqual(data[2], np.iinfo(data.dtype).max - 1)
                    self.assertTrue(np.ma.is_masked(v[1]))

                    v.set_auto_scale(False)
                    assert_array_equal(np.ma.getmaskarray(v[:]), [False, True, False])
                    self.assertEqual(v[2], -2)

    def test_unsigned_attribute_byteorder(self):
        # A scalar read can be native-endian even when the stored variable isn't.
        dtype = np.dtype('i2').newbyteorder('S')
        cases = [
            ('_FillValue', -3, [False, False, False, True]),
            ('missing_value', [8, -3], [False, True, False, True]),
            ('valid_min', 7, [True, False, False, False]),
            ('valid_max', 7, [False, True, True, True]),
            ('valid_range', [5, 10], [True, False, True, True]),
        ]
        for attr, value, expected in cases:
            with self.subTest(attr=attr), tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / 'unsigned.nc'
                with netCDF4.Dataset(path, 'w') as ds:
                    ds.createDimension('x', 4)
                    v = ds.createVariable('v', dtype, ('x',),
                                          endian='big' if np.little_endian else 'little',
                                          fill_value=-3 if attr == '_FillValue' else None)
                    v[:] = [4, 8, 12, -3]
                    if attr != '_FillValue':
                        v.setncattr(attr, np.array(value, dtype='i2'))
                    v._Unsigned = 'true'

                with netCDF4.Dataset(path) as ds:
                    v = ds['v']
                    assert_array_equal(np.ma.getmaskarray(v[:]), expected)
                    self.assertEqual([np.ma.is_masked(v[i]) for i in range(4)], expected)

    def test_unsigned(self):
        with netCDF4.Dataset(test_dir / "ubyte.nc") as f:
            data = f['ub'][:]
            assert data.dtype.str[1:] == 'u1'
            assert_array_equal(data,np.array([0,255],np.uint8))
            f.set_auto_scale(False)
            data2 = f['ub'][:]
            assert data2.dtype.str[1:] == 'i1'
            assert_array_equal(data2,np.array([0,-1],np.int8))
            data = f['sb'][:]
            assert data.dtype.str[1:] == 'i1'
            # issue #1232 _Unsigned='false' is same as not having _Unsigned set.
            data = f['sb2'][:]
            assert data.dtype.str[1:] == 'i1'

        # issue 671
        with netCDF4.Dataset(test_dir / "issue671.nc") as f:
            data1 = f['soil_moisture'][:]
            assert np.ma.isMA(data1) 
            f.set_auto_scale(False)
            data2 = f['soil_moisture'][:]
            assert data1.mask.sum() == data2.mask.sum() 

        # issue 794
        # test that valid_min/valid_max/_FillValue are
        # treated as unsigned integers.
        with netCDF4.Dataset(test_dir / "20171025_2056.Cloud_Top_Height.nc") as f:
            data = f['HT'][:]
            assert data.mask.sum() == 57432 
            assert int(data.max()) == 15430 
            assert int(data.min()) == 0 
            assert data.dtype == np.float32 


if __name__ == '__main__':
    unittest.main()
