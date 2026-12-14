"""
Check that compound types are only read when the numpy dtype has the same
memory layout (size and offsets) as the type in the netcdf-c library. Reading
with a dtype that is too small overflows the data buffer.

compound_layout.nc has to be created with h5py, since fixed-length strings
cannot be members of a compound type created with the netcdf-c library:

    import h5py, numpy as np
    inner = np.dtype([('p', 'i1'), ('q', 'S5')])
    types = {
        # library size 12, offsets 0,1,8. Aligned numpy dtype has size 8.
        'string_middle': [('a', 'i1'), ('s', 'S5'), ('d', '<f4')],
        # library size 6, aligned numpy dtype has size 2.
        'string_last': [('a', 'i1'), ('s', 'S5')],
        # size is 8 for both, only the offset of 'b' is different.
        'string_offset': [('a', 'i1'), ('s', 'S2'), ('b', 'i1'), ('d', '<f4')],
        # mismatch is in the nested type.
        'string_nested': [('a', 'i1'), ('n', inner), ('d', '<f4')],
        # supported, netcdf-c converts these to the aligned layout.
        'packed': [('a', 'i1'), ('b', '<f8'), ('c', '<i2')],
        'padded': np.dtype({'names': ['a', 'b', 'c'],
                            'formats': ['i1', '<f8', '<i2'],
                            'offsets': [4, 20, 50], 'itemsize': 64}),
    }
    with h5py.File('compound_layout.nc', 'w', track_order=True) as f:
        f['inner'] = inner
        for name, dt in types.items():
            data = np.zeros(1, dt)
            if 'c' in data.dtype.names:
                data['a'], data['b'], data['c'] = 1, 2.5, 3
            # names are only so that netcdf-c can find the types.
            f[name + '_t'] = data.dtype
            f.attrs.create(name, data, dtype=f[name + '_t'])
            f.create_dataset(name + '_var', data=data, dtype=f[name + '_t'])

The types are named (committed) because netcdf-c < 4.9.3 ignores those that are
not. There is only one element per variable and attribute, so that a version
without the check fails these tests instead of crashing.
"""
import os
import tempfile
import unittest
import warnings

import numpy as np
from numpy.testing import assert_array_equal

from netCDF4 import Dataset

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'compound_layout.nc')
UNSUPPORTED = ['string_middle', 'string_last', 'string_offset', 'string_nested']
SUPPORTED = ['packed', 'padded']


class CompoundLayoutReadTestCase(unittest.TestCase):

    def setUp(self):
        with warnings.catch_warnings(record=True) as self.warnings:
            warnings.simplefilter('always')
            self.nc = Dataset(FILE)

    def tearDown(self):
        self.nc.close()

    def test_unsupported_types_and_variables_skipped(self):
        messages = [str(w.message) for w in self.warnings]
        for name in UNSUPPORTED:
            with self.subTest(name=name):
                self.assertNotIn(name + '_t', self.nc.cmptypes)
                self.assertNotIn(name + '_var', self.nc.variables)
                self.assertTrue(any(f"'{name}_var' has unsupported compound" in m
                                    for m in messages))

    def test_unsupported_attributes(self):
        for name in UNSUPPORTED:
            with self.subTest(name=name):
                with self.assertRaisesRegex(KeyError, 'unsupported datatype'):
                    self.nc.getncattr(name)

    def test_supported_layouts(self):
        aligned = np.dtype([('a', 'i1'), ('b', 'f8'), ('c', 'i2')], align=True)
        expected = np.array([(1, 2.5, 3)], aligned)
        for name in SUPPORTED:
            with self.subTest(name=name):
                self.assertEqual(self.nc.cmptypes[name + '_t'].dtype, aligned)
                assert_array_equal(self.nc[name + '_var'][:], expected)
                assert_array_equal(self.nc.getncattr(name), expected[0])


class CompoundLayoutWriteTestCase(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.file = os.path.join(self.tmpdir.name, 'test.nc')

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_compound_type_from_other_dataset(self):
        """the type ids are the same, but the sizes are not"""
        other = os.path.join(self.tmpdir.name, 'other.nc')
        with Dataset(self.file, 'w') as nc, Dataset(other, 'w') as nc2:
            small = nc2.createCompoundType(np.dtype([('a', 'f4')]), 'small')
            large = nc.createCompoundType(np.dtype([('a', 'f8', (4,))]), 'large')
            self.assertEqual(small._nc_type, large._nc_type)  # type: ignore[attr-defined]
            nc.createDimension('x', 1)
            with self.assertRaisesRegex(ValueError, 'does not match'):
                nc.createVariable('v', small, ('x',))
            self.assertNotIn('v', nc.variables)
            nc.createVariable('v', large, ('x',))

    def test_packed_attribute(self):
        packed = np.dtype([('a', 'i1'), ('b', 'f8'), ('s', 'S3')])
        data = np.array([(1, 2.5, b'abc'), (4, 5.5, b'def')], packed)
        with Dataset(self.file, 'w') as nc:
            nc.createCompoundType(packed, 'packed')
            nc.setncattr('att', data)
        with Dataset(self.file) as nc:
            att = nc.getncattr('att')
            for name in ('a', 'b', 's'):
                assert_array_equal(att[name], data[name])


if __name__ == '__main__':
    unittest.main()
