from netCDF4 import Dataset, stringtochar, chartostring
import random, numpy, string
from typing import Any
import unittest
import os
from numpy.testing import assert_array_equal, assert_array_almost_equal
import numpy as np

def generateString(length, alphabet=string.ascii_letters + string.digits + string.punctuation):
    return(''.join([random.choice(alphabet) for i in range(length)]))

# test conversion of arrays of fixed-length strings
# to arrays of characters (with an extra dimension), and vice-versa.

FILE_NAME = 'tst_stringarr.nc'
FILE_FORMAT = 'NETCDF4_CLASSIC'
n2 = 20; nchar = 12; nrecs = 4
data = numpy.empty((nrecs,n2),'S'+repr(nchar))
for nrec in range(nrecs):
    for n in range(n2):
        data[nrec,n] = generateString(nchar)
datau = data.astype('U')
datac = stringtochar(data, encoding='ascii')

nx, n_strlen = 3, 12
unicode_strings = np.array(['Münster', 'Liége', '東京'],dtype='U'+str(n_strlen))
unicode_strings2 = np.array(['Münster', 'Москва', '東京'],dtype='U'+str(n_strlen))
unicode_strings2_bytes = [b'M', b'\xc3', b'\xbc', b'n', b's', b't', b'e', b'r', b'\xd0', b'\x9c', b'\xd0', b'\xbe', b'\xd1', b'\x81', b'\xd0', b'\xba', b'\xd0', b'\xb2', b'\xd0', b'\xb0', b'\xe6', b'\x9d', b'\xb1', b'\xe4', b'\xba', b'\xac']

class StringArrayTestCase(unittest.TestCase):

    def setUp(self):
        self.file = FILE_NAME
        nc = Dataset(FILE_NAME,'w',format=FILE_FORMAT)  # type: ignore #  FILE_FORMAT
        nc.createDimension('n1',None)
        nc.createDimension('n2',n2)
        nc.createDimension('nchar',nchar)
        nc.createDimension("x", nx)
        nc.createDimension("nstr", n_strlen)
        v = nc.createVariable('strings','S1',('n1','n2','nchar'))
        v2 = nc.createVariable('strings2','S1',('n1','n2','nchar'))
        # if _Encoding set, string array should automatically be converted
        # to a char array and vice-versan
        v2._Encoding = 'ascii'
        v3 = nc.createVariable('strings3','S1',('n1','n2','nchar'))
        v3._Encoding = 'ascii'
        for nrec in range(nrecs):
            datac = stringtochar(data,encoding='ascii')
            v[nrec] = datac[nrec]
        v2[:-1] = data[:-1]
        v2[-1] = data[-1]
        v2[-1,-1] = data[-1,-1] # write single element
        v2[-1,-1] = data[-1,-1].tobytes() # write single python string
        # _Encoding should be ignored if an array of characters is specified
        v3[:] = stringtochar(data, encoding='ascii')
        # test unicode strings (issue #1440)
        v4 = nc.createVariable("strings4", "S1", dimensions=("x", "nstr",))
        v4._Encoding = "UTF-8"
        v4[:] = unicode_strings
        v4[1] = "Москва"
        nc.close()

    def tearDown(self):
        # Remove the temporary files
        os.remove(self.file)

    def runTest(self):
        """testing functions for converting arrays of chars to fixed-len strings"""
        nc = Dataset(FILE_NAME)
        assert nc.dimensions['n1'].isunlimited() == True
        v = nc.variables['strings']
        v2 = nc.variables['strings2']
        v3 = nc.variables['strings3']
        v4 = nc.variables['strings4']
        assert np.all(v4[:]==unicode_strings2)
        v4.set_auto_chartostring(False)
        assert (v4[:].compressed().tolist() == unicode_strings2_bytes)
        assert v.dtype.str[1:] in ['S1','U1']
        assert v.shape == (nrecs,n2,nchar)
        for nrec in range(nrecs):
            data2 = chartostring(v[nrec],encoding='ascii')
            assert_array_equal(data2,datau[nrec])
        data2 = v2[:]
        data2[0] = v2[0]
        data2[0,1] = v2[0,1]
        assert_array_equal(data2,datau)
        data3 = v3[:]
        assert_array_equal(data3,datau)
        # these slices should return a char array, not a string array
        data4 = v2[:,:,0]
        assert data4.dtype.itemsize == 1
        assert_array_equal(data4, datac[:,:,0])
        data5 = v2[0,0:nchar,0]
        assert data5.dtype.itemsize == 1
        assert_array_equal(data5, datac[0,0:nchar,0])
        # test turning auto-conversion off.
        v2.set_auto_chartostring(False)
        data6 = v2[:]
        assert data6.dtype.itemsize == 1
        assert_array_equal(data6, datac)
        nc.set_auto_chartostring(False)
        data7 = v3[:]
        assert data7.dtype.itemsize == 1
        assert_array_equal(data7, datac)
        nc.close()

class EncodedCharTestCase(unittest.TestCase):
    def setUp(self):
        self.nc = Dataset('encoded_chars.nc', 'w', diskless=True)
        for name, size in [('x', 3), ('y', 2), ('nchar', 6)]:
            self.nc.createDimension(name, size)

    def tearDown(self):
        self.nc.close()

    def createVariable(self, name, dims, encoding):
        v = self.nc.createVariable(name, 'S1', dims + ('nchar',))
        v._Encoding = encoding
        return v

    def test_shapes_and_types(self):
        """write strings of any length, in arrays of any shape or in lists"""
        strings = [['a', 'bcd'], ['', 'abcdef'], ['ab', 'c']]
        for encoding in ['ascii', 'utf-8', 'latin-1', 'utf-16-le']:
            v = self.createVariable(encoding, ('x', 'y'), encoding)
            if encoding == 'utf-16-le': # 2 bytes for each character
                strings = [['a', 'bcd'], ['', 'abc'], ['ab', 'c']]
            inputs: dict[str, Any] = {'U': np.array(strings), 'list': strings}
            if encoding != 'utf-16-le':
                inputs['S'] = np.array(strings, 'S')
            for name, values in inputs.items():
                with self.subTest(encoding=encoding, input=name):
                    v[:] = values
                    assert_array_equal(v[:], strings)
                    v[1] = values[0]
                    assert_array_equal(v[1], strings[0])

    def test_ascii_itemsize_matches(self):
        """2 characters of 4 bytes are not 8 characters"""
        self.nc.createDimension('n8', 8)
        v = self.nc.createVariable('n8', 'S1', ('y', 'n8'))
        v._Encoding = 'ascii'
        v[:] = np.array(['ab', 'c'])
        assert_array_equal(v[:], ['ab', 'c'])

    def test_non_ascii(self):
        v = self.createVariable('utf8', ('x', 'y'), 'utf-8')
        strings = np.array([['\xe9', 'cd'], ['a\xe9', '\u20ac'], ['', 'x']])
        v[:] = strings
        assert_array_equal(v[:], strings)
        v = self.createVariable('utf8_bytes', ('x', 'y'), 'utf-8')
        v[:] = np.char.encode(strings, 'utf-8')
        assert_array_equal(v[:], strings)

    def test_too_long(self):
        """a multi-byte character that does not fit is dropped as a whole"""
        v = self.createVariable('cut', ('x',), 'utf-8')
        v[:] = np.array(['a\xe9\xe9\xe9', '\u20ac\u20ac\u20ac', 'abcdefgh'])
        assert_array_equal(v[:], ['a\xe9\xe9', '\u20ac\u20ac', 'abcdef'])

    def test_not_encodable(self):
        v = self.createVariable('ascii', ('x',), 'ascii')
        with self.assertRaises(UnicodeError):
            v[:] = np.array(['\xe9', 'b', 'c'])
        with self.assertRaises(UnicodeError):
            v[:] = np.array([b'\xe9', b'bb', b'c'])

if __name__ == '__main__':
    unittest.main()
