from netCDF4 import Dataset, MFDataset, MFTime, date2index
import numpy as np
from numpy.random import seed, randint
from numpy.testing import assert_array_equal, assert_equal
from numpy import ma
import tempfile, unittest, os, datetime
import cftime
from packaging.version import Version

nx=100; ydim=5; zdim=10
nfiles = 10
ninc = nx/nfiles
files = [tempfile.NamedTemporaryFile(suffix='.nc', delete=False).name for nfile in range(nfiles)]
data = randint(0,10,size=(nx,ydim,zdim))
missval = 99
data[::10] = missval
data = ma.masked_values(data,missval)

class VariablesTestCase(unittest.TestCase):

    def setUp(self):
        self.files = files
        for nfile,file in enumerate(self.files):
            f = Dataset(file,'w',format='NETCDF4_CLASSIC')
            f.createDimension('x',None)
            f.createDimension('y',ydim)
            f.createDimension('z',zdim)
            f.history = 'created today'
            x = f.createVariable('x','i',('x',))
            x.units = 'zlotys'
            dat = f.createVariable('data','i',('x','y','z',))
            dat.long_name = 'phony data'
            dat.missing_value = missval
            nx1 = int(nfile*ninc); nx2 = int(ninc*(nfile+1))
            #x[0:ninc] = np.arange(nfile*ninc,ninc*(nfile+1))
            x[:] = np.arange(nfile*ninc,ninc*(nfile+1))
            #dat[0:ninc] = data[nx1:nx2]
            dat[:] = data[nx1:nx2]
            f.close()

    def tearDown(self):
        # Remove the temporary files
        for file in self.files:
            os.remove(file)

    def runTest(self):
        """testing multi-file dataset access"""
        f = MFDataset(self.files,check=True)
        f.set_auto_maskandscale(True) # issue570
        f.set_always_mask(False)
        assert f.history == 'created today'
        assert_array_equal(np.arange(0,nx),f.variables['x'][:])
        # Keep the global stride across file boundaries, including files
        # with no selected records.
        assert_array_equal(f.variables['x'][8:94:17], np.arange(8,94,17))
        varin = f.variables['data']
        datin = varin[:]
        assert isinstance(data, np.ma.masked_array)
        assert_array_equal(datin.mask,data.mask)
        assert_array_equal(datin.filled(),data.filled())
        # The first file contributes no masked records to this slice.
        f.set_always_mask(True)
        assert_array_equal(varin[1:12].filled(),data[1:12].filled())
        varin.set_auto_maskandscale(False)
        data2 = data.filled()
        assert varin.long_name == 'phony data'
        assert len(varin) == nx
        assert varin.shape == (nx,ydim,zdim)
        assert varin.dimensions == ('x','y','z')
        assert_array_equal(varin[4:-4:4,3:5,2:8],data2[4:-4:4,3:5,2:8])
        assert varin[0,0,0] == data2[0,0,0]
        assert_array_equal(varin[:],data2)
        assert getattr(varin,'nonexistantatt',None) == None
        f.close()
        # test master_file kwarg (issue #835).
        f = MFDataset(self.files,master_file=self.files[-1],check=True)
        assert_array_equal(np.arange(0,nx),f.variables['x'][:])
        varin = f.variables['data']
        assert_array_equal(varin[4:-4:4,3:5,2:8],data2[4:-4:4,3:5,2:8])
        f.close()
        # testing multi-file get_variables_by_attributes
        f = MFDataset(self.files,check=True)
        assert f.get_variables_by_attributes(axis='T') == []
        assert f.get_variables_by_attributes(units='zlotys')[0] == f['x']
        assert f.isopen()
        f.close()
        assert not f.isopen()

class NonuniformTimeTestCase(unittest.TestCase):
    ninc = 365
    def setUp(self):

        self.files = [tempfile.NamedTemporaryFile(suffix='.nc', delete=False).name for nfile in range(2)]
        for nfile,file in enumerate(self.files):
            f = Dataset(file,'w',format='NETCDF4_CLASSIC')
            f.createDimension('time',None)
            f.createDimension('y',ydim)
            f.createDimension('z',zdim)
            f.history = 'created today'

            time = f.createVariable('time', 'f', ('time', ))
            #time.units = 'days since {0}-01-01'.format(1979+nfile)
            yr = 1979+nfile
            time.units = 'days since %s-01-01' % yr

            # Do not set the calendar attribute on the created files to test calendar
            # overload.
            # time.calendar = 'standard'

            x = f.createVariable('x','f',('time', 'y', 'z'))
            x.units = 'potatoes per square mile'

            nx1 = self.ninc*nfile;
            nx2 = self.ninc*(nfile+1)

            time[:] = np.arange(self.ninc)
            x[:] = np.arange(nx1, nx2).reshape(self.ninc,1,1) * np.ones((1, ydim, zdim))

            f.close()

    def tearDown(self):
        # Remove the temporary files
        for file in self.files:
            os.remove(file)


    def runTest(self):
        # The test files have no calendar attribute on the time variable.
        calendar = 'standard'

        # Get the real dates
        dates = []
        for file in self.files:
            ds = Dataset(file)
            t = ds.variables['time']
            dates.extend(cftime.num2date(t[:], t.units, calendar))
            ds.close()
        # Compare with the MF dates
        ds = MFDataset(self.files,check=True)
        t = ds.variables['time']
        T = MFTime(t, calendar=calendar)
        assert_equal(T.calendar, calendar)
        assert_equal(len(T), len(t))
        assert_equal(T.shape, t.shape)
        assert_equal(T.dimensions, t.dimensions)
        assert_equal(T.typecode(), t.typecode())
        # skip this until cftime pull request #55 is in a released
        # version (1.0.1?). Otherwise, fix for issue #808 breaks this
        if Version(cftime.__version__) >= Version('1.0.1'):
            assert_array_equal(cftime.num2date(T[:], T.units, T.calendar), dates)
        assert_equal(cftime.date2index(datetime.datetime(1980, 1, 2), T), 366)
        ds.close()

        # Test exception is raised when no calendar attribute is available on the
        # time variable.
        with MFDataset(self.files, check=True) as ds:
            with self.assertRaises(ValueError):
                MFTime(ds.variables['time'])

        # Test exception is raised when the calendar attribute is different on the
        # variables. First, add calendar attributes to file. Note this will modify
        # the files inplace.
        calendars = ['standard', 'gregorian']
        for idx, file in enumerate(self.files):
            with Dataset(file, 'a') as ds:
                ds.variables['time'].calendar = calendars[idx]
        with MFDataset(self.files, check=True) as ds:
            with self.assertRaises(ValueError):
                MFTime(ds.variables['time'])


class MixedTimeUnitsTestCase(unittest.TestCase):
    # MFTime must convert between time steps (hours vs days), not only
    # between reference dates.
    def setUp(self):
        self.files = [tempfile.NamedTemporaryFile(suffix='.nc', delete=False).name for nfile in range(2)]
        units = ['days since 2000-01-01', 'hours since 2000-02-01']
        values = [[0, 1, 2], [0, 24, 48]]
        for file, unit, value in zip(self.files, units, values):
            with Dataset(file, 'w', format='NETCDF4_CLASSIC') as f:
                f.createDimension('time', None)
                time = f.createVariable('time', 'i', ('time',))
                time.units = unit
                time.calendar = 'standard'
                time[:] = value

    def tearDown(self):
        for file in self.files:
            os.remove(file)

    def runTest(self):
        with MFDataset(self.files) as ds:
            T = MFTime(ds.variables['time'])
            assert_array_equal(T[:], [0, 1, 2, 31, 32, 33])
            assert_equal(T[4], 32)
            T = MFTime(ds.variables['time'], units='hours since 2000-01-01')
            assert_array_equal(T[:], [0, 24, 48, 744, 768, 792])
            assert_equal(date2index(datetime.datetime(2000, 2, 2), T), 4)

        # Both files count whole days, but the second starts at noon.
        with Dataset(self.files[1], 'a') as f:
            time = f.variables['time']
            time.units = 'days since 2000-02-01 12:00:00'
            time[:] = [0, 1, 2]
        with MFDataset(self.files) as ds:
            T = MFTime(ds.variables['time'])
            assert_array_equal(T[:], [0, 1, 2, 31.5, 32.5, 33.5])
            assert_equal(T[3], 31.5)
            T = MFTime(ds.variables['time'], units='days since 2000-02-01 12:00:00')
            assert_array_equal(T[:], [-31.5, -30.5, -29.5, 0, 1, 2])


if __name__ == '__main__':
    unittest.main()
