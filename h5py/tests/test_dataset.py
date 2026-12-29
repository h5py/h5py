# This file is part of h5py, a Python interface to the HDF5 library.
#
# http://www.h5py.org
#
# Copyright 2008-2013 Andrew Collette and contributors
#
# License:  Standard 3-clause BSD; see "license.txt" for full license terms
#           and contributor agreement.

"""
    Dataset testing operations.

    Tests all dataset operations, including creation, with the exception of:

    1. Slicing operations for read and write, handled by module test_slicing
    2. Type conversion for read and write (currently untested)
"""

import pathlib
import os
import sys
import numpy as np
import platform
import pytest
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

from h5py import File, Dataset
from h5py._hl.base import is_empty_dataspace, product
from h5py import h5d, h5f, h5t
import h5py

from .common import ut, TestCase, NUMPY_RELEASE_VERSION, is_main_thread, make_name
from .data_files import get_data_file_path
from ..h5py_warnings import H5pyDeprecationWarning


class BaseDataset(TestCase):
    def setUp(self):
        self.f = File(self.mktemp(), 'w')

    def tearDown(self):
        if self.f:
            self.f.close()


class TestRepr(BaseDataset):
    """
        Feature: repr(Dataset) behaves sensibly
    """
    endian_mark = '>' if sys.byteorder=='big' else '<'

    def test_repr_basic(self):
        name = make_name()
        ds = self.f.create_dataset(name, (4,), dtype='int32')
        assert repr(ds) == f'<HDF5 dataset "{name}": shape (4,), type "{self.endian_mark}i4">'

    @pytest.mark.thread_unsafe
    def test_repr_closed(self):
        """ repr() works on live and dead datasets """
        ds = self.f.create_dataset(make_name(), (4,), dtype="f4")
        self.f.close()
        assert repr(ds) == '<Closed HDF5 dataset>'

    def test_repr_anonymous(self):
        ds = self.f.create_dataset(None, (4,), dtype='int32')
        assert repr(ds) == f'<HDF5 dataset (anonymous): shape (4,), type "{self.endian_mark}i4">'


class TestCreateShape(BaseDataset):

    """
        Feature: Datasets can be created from a shape only
    """

    def test_create_scalar(self):
        """ Create a scalar dataset """
        dset = self.f.create_dataset(make_name(), (), dtype='f4')
        self.assertEqual(dset.shape, ())

    def test_create_simple(self):
        """ Create a size-1 dataset """
        dset = self.f.create_dataset(make_name(), (1,), dtype='f4')
        self.assertEqual(dset.shape, (1,))

    def test_create_integer(self):
        """ Create a size-1 dataset with integer shape"""
        dset = self.f.create_dataset(make_name(), 1, dtype='f4')
        self.assertEqual(dset.shape, (1,))

    def test_create_extended_1d(self):
        """ Create an extended dataset with tuple shape """
        dset = self.f.create_dataset(make_name(), (63,), dtype='f4')
        self.assertEqual(dset.shape, (63,))
        self.assertEqual(dset.size, 63)

    def test_create_extended_2d(self):
        """ Create an extended dataset with 2 dimensions """
        dset = self.f.create_dataset(make_name(), (6, 10), dtype='f4')
        self.assertEqual(dset.shape, (6, 10))
        self.assertEqual(dset.size, (60))

    def test_create_integer_extended(self):
        """ Create an extended dataset with integer shape """
        dset = self.f.create_dataset(make_name(), 63, dtype='f4')
        self.assertEqual(dset.shape, (63,))
        self.assertEqual(dset.size, 63)

    def test_default_dtype(self):
        """ Confirm that the default dtype is float """
        dset = self.f.create_dataset(make_name(), (63,), dtype='f4')
        self.assertEqual(dset.dtype, np.dtype('=f4'))

    def test_missing_shape(self):
        """ Missing shape raises TypeError """
        with self.assertRaises(TypeError):
            self.f.create_dataset(make_name())

    def test_long_double(self):
        """ Confirm that the default dtype is float """
        dset = self.f.create_dataset(make_name(), (63,), dtype=np.longdouble)
        if platform.machine() in ['ppc64le']:
            pytest.xfail("Storage of long double deactivated on %s" % platform.machine())
        self.assertEqual(dset.dtype, np.longdouble)

    @ut.skipIf(not hasattr(np, "complex256"), "No support for complex256")
    def test_complex256(self):
        """ Confirm that the default dtype is float """
        dset = self.f.create_dataset(make_name(), (63,),
                                     dtype=np.dtype('complex256'))
        self.assertEqual(dset.dtype, np.dtype('complex256'))

    def test_name_bytes(self):
        dset = self.f.create_dataset(make_name("foo").encode('utf-8'), (1,), dtype='f4')
        self.assertEqual(dset.shape, (1,))

        dset2 = self.f.create_dataset((make_name("bar{}/baz")).encode('utf-8'), (2,), dtype='f4')
        self.assertEqual(dset2.shape, (2,))

    def test_no_dtype(self):
        # From h5py 4.0, either dtype or data will be required
        with pytest.warns(H5pyDeprecationWarning):
            dset = self.f.create_dataset(make_name(), (5,))

        assert dset.dtype == np.dtype('f4')

class TestCreateData(BaseDataset):

    """
        Feature: Datasets can be created from existing data
    """

    def test_create_scalar(self):
        """ Create a scalar dataset from existing array """
        data = np.ones((), 'f')
        dset = self.f.create_dataset(make_name(), data=data)
        self.assertEqual(dset.shape, data.shape)

    def test_create_extended(self):
        """ Create an extended dataset from existing data """
        data = np.ones((63,), 'f')
        dset = self.f.create_dataset(make_name(), data=data)
        self.assertEqual(dset.shape, data.shape)

    def test_dataset_intermediate_group(self):
        """ Create dataset with missing intermediate groups """
        name = make_name("/foo{}/bar/baz")
        ds = self.f.create_dataset(name, shape=(10, 10), dtype='<i4')
        self.assertIsInstance(ds, h5py.Dataset)
        self.assertTrue(name in self.f)

    def test_reshape(self):
        """ Create from existing data, and make it fit a new shape """
        data = np.arange(30, dtype='f')
        dset = self.f.create_dataset(make_name(), shape=(10, 3), data=data)
        self.assertEqual(dset.shape, (10, 3))
        self.assertArrayEqual(dset[...], data.reshape((10, 3)))

    def test_appropriate_low_level_id(self):
        " Binding Dataset to a non-DatasetID identifier fails with ValueError "
        with self.assertRaises(ValueError):
            Dataset(self.f['/'].id)

    def check_h5_string(self, dset, cset, length):
        tid = dset.id.get_type()
        assert isinstance(tid, h5t.TypeStringID)
        assert tid.get_cset() == cset
        if length is None:
            assert tid.is_variable_str()
        else:
            assert not tid.is_variable_str()
            assert tid.get_size() == length

    def test_create_bytestring(self):
        """ Creating dataset with byte string yields vlen ASCII dataset """
        def check_vlen_ascii(dset):
            self.check_h5_string(dset, h5t.CSET_ASCII, length=None)
        check_vlen_ascii(self.f.create_dataset(make_name("a"), data=b'abc'))
        check_vlen_ascii(self.f.create_dataset(make_name("b"), data=[b'abc', b'def']))
        check_vlen_ascii(self.f.create_dataset(make_name("c"), data=[[b'abc'], [b'def']]))
        check_vlen_ascii(self.f.create_dataset(
            make_name("d"), data=np.array([b'abc', b'def'], dtype=object)
        ))

    def test_create_np_s(self):
        dset = self.f.create_dataset(make_name(), data=np.array([b'abc', b'def'], dtype='S3'))
        self.check_h5_string(dset, h5t.CSET_ASCII, length=3)

    def test_create_strings(self):
        def check_vlen_utf8(dset):
            self.check_h5_string(dset, h5t.CSET_UTF8, length=None)
        check_vlen_utf8(self.f.create_dataset(make_name("a"), data='abc'))
        check_vlen_utf8(self.f.create_dataset(make_name("b"), data=['abc', 'def']))
        check_vlen_utf8(self.f.create_dataset(make_name("c"), data=[['abc'], ['def']]))
        check_vlen_utf8(self.f.create_dataset(
            make_name("d"), data=np.array(['abc', 'def'], dtype=object)
        ))

    def test_create_np_u(self):
        with self.assertRaises(TypeError):
            self.f.create_dataset(make_name(), data=np.array([b'abc', b'def'], dtype='U3'))

    def test_empty_create_via_None_shape(self):
        name = make_name()
        self.f.create_dataset(name, dtype='f')
        self.assertTrue(is_empty_dataspace(self.f[name].id))

    def test_empty_create_via_Empty_class(self):
        name = make_name()
        self.f.create_dataset(name, data=h5py.Empty(dtype='f'))
        self.assertTrue(is_empty_dataspace(self.f[name].id))

    def test_create_incompatible_data(self):
        # Shape tuple is incompatible with data
        with self.assertRaises(ValueError):
            self.f.create_dataset(make_name(), shape=4, data= np.arange(3))


class TestReadDirectly:

    """
        Feature: Read data directly from Dataset into a Numpy array
    """

    @pytest.mark.parametrize(
        'source_shape,dest_shape,source_sel,dest_sel',
        [
            ((100,), (100,), np.s_[0:10], np.s_[50:60]),
            ((70,), (100,), np.s_[50:60], np.s_[90:]),
            ((30, 10), (20, 20), np.s_[:20, :], np.s_[:, :10]),
            ((5, 7, 9), (6,), np.s_[2, :6, 3], np.s_[:]),
        ])
    def test_read_direct(self, writable_file, source_shape, dest_shape, source_sel, dest_sel):
        source_values = np.arange(product(source_shape), dtype="int64").reshape(source_shape)
        dset = writable_file.create_dataset(make_name(), source_shape, data=source_values)
        arr = np.full(dest_shape, -1, dtype="int64")
        expected = arr.copy()
        expected[dest_sel] = source_values[source_sel]

        dset.read_direct(arr, source_sel, dest_sel)
        np.testing.assert_array_equal(arr, expected)

    def test_no_sel(self, writable_file):
        dset = writable_file.create_dataset(make_name(), (10,), data=np.arange(10, dtype="int64"))
        arr = np.ones((10,), dtype="int64")
        dset.read_direct(arr)
        np.testing.assert_array_equal(arr, np.arange(10, dtype="int64"))

    def test_empty(self, writable_file):
        empty_dset = writable_file.create_dataset(make_name(), dtype='int64')
        arr = np.ones((100,), 'int64')
        with pytest.raises(TypeError):
            empty_dset.read_direct(arr, np.s_[0:10], np.s_[50:60])

    def test_wrong_shape(self, writable_file):
        dset = writable_file.create_dataset(make_name(), (100,), dtype='int64')
        arr = np.ones((200,))
        with pytest.raises(TypeError):
            dset.read_direct(arr)

    def test_not_c_contiguous(self, writable_file):
        dset = writable_file.create_dataset(make_name(), (10, 10), dtype='int64')
        arr = np.ones((10, 10), order='F')
        with pytest.raises(TypeError):
            dset.read_direct(arr)

    def test_zero_length(self, writable_file):
        shape = (0, 20)
        dset = writable_file.create_dataset(make_name(), shape, dtype=np.int64)
        arr = np.zeros(shape, dtype=np.int64)
        dset.read_direct(arr)

        # We should still get an error if the shape is wrong
        arr2 = np.zeros((0, 25), dtype=np.int64)
        with pytest.raises(TypeError):
            dset.read_direct(arr2)


class TestWriteDirectly:

    """
        Feature: Write Numpy array directly into Dataset
    """

    @pytest.mark.parametrize(
        'source_shape,dest_shape,source_sel,dest_sel',
        [
            ((100,), (100,), np.s_[0:10], np.s_[50:60]),
            ((70,), (100,), np.s_[50:60], np.s_[90:]),
            ((30, 10), (20, 20), np.s_[:20, :], np.s_[:, :10]),
            ((5, 7, 9), (6,), np.s_[2, :6, 3], np.s_[:]),
        ])
    def test_write_direct(self, writable_file, source_shape, dest_shape, source_sel, dest_sel):
        dset = writable_file.create_dataset(make_name(), dest_shape, dtype='int32', fillvalue=-1)
        arr = np.arange(product(source_shape)).reshape(source_shape)
        expected = np.full(dest_shape, -1, dtype='int32')
        expected[dest_sel] = arr[source_sel]
        dset.write_direct(arr, source_sel, dest_sel)
        np.testing.assert_array_equal(dset[:], expected)

    def test_empty(self, writable_file):
        empty_dset = writable_file.create_dataset(make_name(), dtype='int64')
        with pytest.raises(TypeError):
            empty_dset.write_direct(np.ones((100,)), np.s_[0:10], np.s_[50:60])

    def test_wrong_shape(self, writable_file):
        dset = writable_file.create_dataset(make_name(), (100,), dtype='int64')
        arr = np.ones((200,))
        with pytest.raises(TypeError):
            dset.write_direct(arr)

    def test_not_c_contiguous(self, writable_file):
        dset = writable_file.create_dataset(make_name(), (10, 10), dtype='int64')
        arr = np.ones((10, 10), order='F')
        with pytest.raises(TypeError):
            dset.write_direct(arr)


class TestCreateRequire(BaseDataset):

    """
        Feature: Datasets can be created only if they don't exist in the file
    """

    def test_create(self):
        """ Create new dataset with no conflicts """
        dset = self.f.require_dataset(make_name(), (10, 3), 'f')
        self.assertIsInstance(dset, Dataset)
        self.assertEqual(dset.shape, (10, 3))

    def test_create_existing(self):
        """ require_dataset yields existing dataset """
        name = make_name()
        dset = self.f.require_dataset(name, (10, 3), 'f')
        dset[0, 0] = 123
        dset2 = self.f.require_dataset(name, (10, 3), 'f')
        self.assertEqual(dset, dset2)

    def test_create_1D_integer(self):
        """ require_dataset with integer shape yields existing dataset"""
        name = make_name()
        dset = self.f.require_dataset(name, 10, 'f')
        dset[0] = 123
        dset2 = self.f.require_dataset(name, 10, 'f')
        self.assertEqual(dset, dset2)

    def test_create_1D_tuple(self):
        name = make_name()
        dset = self.f.require_dataset(name, (10,), 'f')
        dset[0] = 123
        dset2 = self.f.require_dataset(name, 10, 'f')
        self.assertEqual(dset, dset2)

    def test_create_1D_binary(self):
        name = make_name()
        dset = self.f.require_dataset(name, 10, 'f')
        dset[0] = 123
        dset2 = self.f.require_dataset(name.encode('utf-8'), (10,), 'f')
        self.assertEqual(dset, dset2)

    def test_shape_conflict(self):
        """ require_dataset with shape conflict yields TypeError """
        name = make_name()
        self.f.create_dataset(name, (10, 3), 'f')
        with self.assertRaises(TypeError):
            self.f.require_dataset(name, (10, 4), 'f')

    def test_type_conflict(self):
        """ require_dataset with object type conflict yields TypeError """
        name = make_name()
        self.f.create_group(name)
        with self.assertRaises(TypeError):
            self.f.require_dataset(name, (10, 3), 'f')

    def test_dtype_conflict(self):
        """ require_dataset with dtype conflict (strict mode) yields TypeError
        """
        name = make_name()
        dset = self.f.create_dataset(name, (10, 3), 'f')
        with self.assertRaises(TypeError):
            self.f.require_dataset(name, (10, 3), 'S10')

    def test_dtype_exact(self):
        """ require_dataset with exactly dtype match """
        name = make_name()
        dset = self.f.create_dataset(name, (10, 3), 'f')
        dset[0, 0] = 123
        dset2 = self.f.require_dataset(name, (10, 3), 'f', exact=True)
        self.assertEqual(dset, dset2)

    def test_dtype_close(self):
        """ require_dataset with convertible type succeeds (non-strict mode)
        """
        name = make_name()
        dset = self.f.create_dataset(name, (10, 3), 'i4')
        # Set a value too large for i2 to test for spurious intermediate conversions
        dset[0, 0] = 98765
        dset2 = self.f.require_dataset(name, (10, 3), 'i2', exact=False)
        self.assertEqual(dset, dset2)
        self.assertEqual(dset2.dtype, np.dtype('i4'))


class TestCreateChunked(BaseDataset):

    """
        Feature: Datasets can be created by manually specifying chunks
    """

    def test_create_chunks(self):
        """ Create via chunks tuple """
        dset = self.f.create_dataset(make_name(), shape=(100,), chunks=(10,), dtype='f4')
        self.assertEqual(dset.chunks, (10,))

    def test_create_chunks_integer(self):
        """ Create via chunks integer """
        dset = self.f.create_dataset(make_name(), shape=(100,), chunks=10, dtype='f4')
        self.assertEqual(dset.chunks, (10,))

    def test_chunks_mismatch(self):
        """ Illegal chunk size raises ValueError """
        with self.assertRaises(ValueError):
            self.f.create_dataset(make_name(), shape=(100,), chunks=(200,), dtype='f4')

    def test_chunks_false(self):
        """ Chunked format required for given storage options """
        with self.assertRaises(ValueError):
            self.f.create_dataset(make_name(), shape=(10,), maxshape=100, chunks=False, dtype='f4')

    def test_chunks_scalar(self):
        """ Attempting to create chunked scalar dataset raises TypeError """
        with self.assertRaises(TypeError):
            self.f.create_dataset(make_name(), shape=(), chunks=(50,), dtype='f4')

    def test_auto_chunks(self):
        """ Auto-chunking of datasets """
        dset = self.f.create_dataset(make_name(), shape=(20, 100), chunks=True, dtype='f4')
        self.assertIsInstance(dset.chunks, tuple)
        self.assertEqual(len(dset.chunks), 2)

    def test_auto_chunks_abuse(self):
        """ Auto-chunking with pathologically large element sizes """
        dset = self.f.create_dataset(make_name(), shape=(3,), dtype='S100000000', chunks=True)
        self.assertEqual(dset.chunks, (1,))

    def test_scalar_assignment(self):
        """ Test scalar assignment of chunked dataset """
        dset = self.f.create_dataset(make_name(), shape=(3, 50, 50),
                                     dtype=np.int32, chunks=(1, 50, 50))
        # test assignment of selection smaller than chunk size
        dset[1, :, 40] = 10
        self.assertTrue(np.all(dset[1, :, 40] == 10))

        # test assignment of selection equal to chunk size
        dset[1] = 11
        self.assertTrue(np.all(dset[1] == 11))

        # test assignment of selection bigger than chunk size
        dset[0:2] = 12
        self.assertTrue(np.all(dset[0:2] == 12))

    def test_auto_chunks_no_shape(self):
        """ Auto-chunking of empty datasets not allowed"""
        name = make_name()
        with pytest.raises(TypeError, match='Empty') as err:
            self.f.create_dataset(name, dtype='S100', chunks=True)

        with pytest.raises(TypeError, match='Empty') as err:
            self.f.create_dataset(name, dtype='S100', maxshape=20)


class TestCreateFillvalue(BaseDataset):

    """
        Feature: Datasets can be created with fill value
    """

    def test_create_fillval(self):
        """ Fill value is reflected in dataset contents """
        dset = self.f.create_dataset(make_name(), (10,), fillvalue=4.0, dtype='f4')
        self.assertEqual(dset[0], 4.0)
        self.assertEqual(dset[7], 4.0)

    def test_property(self):
        """ Fill value is recoverable via property """
        dset = self.f.create_dataset(make_name(), (10,), fillvalue=3.0, dtype='f4')
        self.assertEqual(dset.fillvalue, 3.0)
        self.assertNotIsInstance(dset.fillvalue, np.ndarray)

    def test_property_none(self):
        """ .fillvalue property works correctly if not set """
        dset = self.f.create_dataset(make_name(), (10,), dtype='f4')
        self.assertEqual(dset.fillvalue, 0)

    def test_compound(self):
        """ Fill value works with compound types """
        dt = np.dtype([('a', 'f4'), ('b', 'i8')])
        v = np.ones((1,), dtype=dt)[0]
        dset = self.f.create_dataset(make_name(), (10,), dtype=dt, fillvalue=v)
        self.assertEqual(dset.fillvalue, v)
        self.assertAlmostEqual(dset[4], v)

    def test_exc(self):
        """ Bogus fill value raises ValueError """
        with self.assertRaises(ValueError):
            dset = self.f.create_dataset(make_name(), (10,),
                    dtype=[('a', 'i'), ('b', 'f')], fillvalue=42)


class TestFillTime(BaseDataset):

    """
        Feature: Datasets created with specified fill time property
    """

    def test_fill_time_default(self):
        """ Fill time default to IFSET """
        dset = self.f.create_dataset(make_name(), (10,), 'f4', fillvalue=4.0)
        plist = dset.id.get_create_plist()
        self.assertEqual(plist.get_fill_time(), h5py.h5d.FILL_TIME_IFSET)
        self.assertEqual(dset[0], 4.0)
        self.assertEqual(dset[7], 4.0)

    @ut.skipIf('gzip' not in h5py.filters.encode, "DEFLATE is not installed")
    def test_compressed_default(self):
        """ Fill time is IFSET for compressed dataset (chunked) """
        dset = self.f.create_dataset(make_name(), (10,), "f4", compression='gzip',
                                     fillvalue=4.0)
        plist = dset.id.get_create_plist()
        self.assertEqual(plist.get_fill_time(), h5py.h5d.FILL_TIME_IFSET)
        self.assertEqual(dset[0], 4.0)
        self.assertEqual(dset[7], 4.0)

    def test_fill_time_never(self):
        """ Fill time set to NEVER """
        dset = self.f.create_dataset(make_name(), (10,), "f4", fillvalue=4.0,
                                     fill_time='never')
        plist = dset.id.get_create_plist()
        self.assertEqual(plist.get_fill_time(), h5py.h5d.FILL_TIME_NEVER)
        # should not be equal to the explicitly set fillvalue
        self.assertNotEqual(dset[0], 4.0)
        self.assertNotEqual(dset[7], 4.0)

    def test_fill_time_alloc(self):
        """ Fill time explicitly set to ALLOC """
        dset = self.f.create_dataset(make_name(), (10,), "f4",  fillvalue=4.0,
                                     fill_time='alloc')
        plist = dset.id.get_create_plist()
        self.assertEqual(plist.get_fill_time(), h5py.h5d.FILL_TIME_ALLOC)

    def test_fill_time_ifset(self):
        """ Fill time explicitly set to IFSET """
        dset = self.f.create_dataset(make_name(), (10,), 'f4', chunks=(2,), fillvalue=4.0,
                                     fill_time='ifset')
        plist = dset.id.get_create_plist()
        self.assertEqual(plist.get_fill_time(), h5py.h5d.FILL_TIME_IFSET)

    def test_invalid_fill_time(self):
        """ Choice of fill_time is 'alloc', 'never', 'ifset' """
        with self.assertRaises(ValueError):
            dset = self.f.create_dataset(make_name(), (10,), 'f4', fill_time='fill_bad')

    def test_non_str_fill_time(self):
        """ fill_time must be a string """
        with self.assertRaises(ValueError):
            dset = self.f.create_dataset(make_name(), (10,), 'f4', fill_time=2)

    def test_resize_chunk_fill_time_default(self):
        """ The resize dataset will be filled (by default fill value 0) """
        dset = self.f.create_dataset(make_name(), (50, ), 'f4', maxshape=(100, ),
                                     chunks=(5, ))
        plist = dset.id.get_create_plist()
        self.assertEqual(plist.get_fill_time(), h5py.h5d.FILL_TIME_IFSET)

        assert np.isclose(dset[:], 0.0).all()

        dset.resize((100, ))
        assert np.isclose(dset[:], 0.0).all()

    def test_resize_chunk_fill_time_never(self):
        """ The resize dataset won't be filled """
        dset = self.f.create_dataset(make_name(), (50, ), 'f4', maxshape=(100, ),
                                     fillvalue=4.0, fill_time='never',
                                     chunks=(5, ))
        plist = dset.id.get_create_plist()
        self.assertEqual(plist.get_fill_time(), h5py.h5d.FILL_TIME_NEVER)

        assert not np.isclose(dset[:], 4.0).any()

        dset.resize((100, ))
        assert not np.isclose(dset[:], 4.0).any()


@pytest.mark.parametrize('dt,expected', [
    (int, 0),
    (np.int32, 0),
    (np.int64, 0),
    (float, 0.0),
    (np.float32, 0.0),
    (np.float64, 0.0),
    (h5py.string_dtype(encoding='utf-8', length=5), b''),
    (h5py.string_dtype(encoding='ascii', length=5), b''),
    (h5py.string_dtype(encoding='utf-8'), b''),
    (h5py.string_dtype(encoding='ascii'), b''),
    (h5py.string_dtype(), b''),

])
def test_get_unset_fill_value(dt, expected, writable_file):
    dset = writable_file.create_dataset(make_name(), (10,), dtype=dt)
    assert dset.fillvalue == expected


@pytest.mark.skipif(sys.platform == 'win32', reason="resource is POSIX-only")
@pytest.mark.thread_unsafe(reason="measures process-wide maxRSS")
def test_vlen_fillvalue_not_leaked(writable_file):
    """ Reading a vlen string fillvalue must not leak the buffer HDF5 hands us
    """
    import resource

    # ru_maxrss is in bytes on macOS, kilobytes elsewhere
    scale = 1 if sys.platform == 'darwin' else 1024

    def maxrss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale

    fill_value = b'x' * 65536
    dset = writable_file.create_dataset(
        make_name(), (4,), dtype=h5py.string_dtype(), fillvalue=fill_value)

    # Warm up, so the high-water mark reflects a settled allocator
    for _ in range(100):
        assert dset.fillvalue == fill_value

    n = 4000
    before = maxrss()
    for _ in range(n):
        dset.fillvalue
    growth = maxrss() - before

    # Leaking grows the high-water mark by n * len(fill_value) (256 MiB here).
    # The margin is deliberately wide; this only has to catch the leak.
    assert growth < n * len(fill_value) // 8


# Run in a child process: before the guards existed, two of these cases killed
# the interpreter outright (SIGABRT), which would take the whole pytest run down
# with them rather than failing a single test.
_FILLVALUE_PROBE = """\
import sys

import numpy as np
import h5py

case, path = sys.argv[1], sys.argv[2]

if case == "set_vlen_seq":
    fill = np.array([1, 2, 3], dtype="i4")
    with h5py.File(path, "w") as f:
        d = f.create_dataset("x", (2,), dtype=h5py.vlen_dtype(np.int32),
                             fillvalue=fill)
        assert np.array_equal(d.fillvalue, fill), d.fillvalue
        assert np.array_equal(d[1], fill), d[1]

elif case == "set_compound_vlen":
    dt = np.dtype([("a", "i4"), ("b", h5py.string_dtype())])
    with h5py.File(path, "w") as f:
        d = f.create_dataset("x", (2,), dtype=dt, fillvalue=(7, b"xy"))
        assert d.fillvalue["a"] == 7 and d.fillvalue["b"] == b"xy", d.fillvalue
    # the file must be readable afterwards -- this used to be corrupt
    with h5py.File(path, "r") as f:
        assert f["x"][1]["b"] == b"xy"

elif case == "get_vlen_seq":
    # A vlen sequence fill value written by the HDF5 C API
    with h5py.File(path, "r") as f:
        got = f["vlen_int32"].fillvalue
        assert np.array_equal(got, [10, 20, 30]), got

else:
    raise AssertionError("unknown case " + case)

print("OK")
"""


@pytest.mark.parametrize('case', [
    'set_vlen_seq',
    'set_compound_vlen',
    'get_vlen_seq',
])
def test_vlen_fillvalue_roundtrip(case, tmp_path):
    """ Fill values work for variable-length datatypes

    Run in a child process: before this worked, `get_vlen_seq` aborted the
    interpreter, which would kill the whole test run rather than fail one test.
    """
    script = tmp_path / 'probe.py'
    script.write_text(_FILLVALUE_PROBE)

    if case == 'get_vlen_seq':
        target = pathlib.Path(get_data_file_path('vlen_seq_fillvalue.h5'))
    else:
        target = tmp_path / 'out.h5'

    # The child must import the h5py under test, whatever the working directory
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        entry for entry in (str(pathlib.Path(h5py.__file__).parents[1]),
                            env.get('PYTHONPATH', '')) if entry
    )
    proc = subprocess.run([sys.executable, script, case, target],
                          capture_output=True, text=True, env=env, timeout=120)

    assert proc.returncode >= 0, (
        f'child process was killed by signal {-proc.returncode}'
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert 'OK' in proc.stdout


VLEN_FILLVALUES = [
    (h5py.vlen_dtype(np.int32), np.array([10, 20, 30], dtype='i4')),
    (h5py.vlen_dtype(np.float64), np.array([1.5, 2.5], dtype='f8')),
    (h5py.vlen_dtype(np.int8), np.array([1, 2], dtype='i1')),
    (h5py.vlen_dtype(np.bool_), np.array([True, False])),
    (h5py.string_dtype(), b'hello'),
]


@pytest.mark.parametrize('dt,fill', VLEN_FILLVALUES)
def test_vlen_fillvalue(dt, fill, writable_file):
    """ A variable-length fill value round-trips and fills unwritten elements
    """
    dset = writable_file.create_dataset(make_name(), (3,), dtype=dt,
                                        fillvalue=fill)

    np.testing.assert_array_equal(dset.fillvalue, fill)
    np.testing.assert_array_equal(dset[1], fill)


@pytest.mark.parametrize('dt,fill', [
    (np.dtype([('a', 'i4'), ('b', h5py.string_dtype())]), (7, b'xy')),
    (np.dtype([('a', 'i4'), ('b', h5py.vlen_dtype(np.int32))]),
     (7, np.array([1, 2, 3], dtype='i4'))),
])
def test_compound_vlen_member_fillvalue(dt, fill, tmp_path):
    """ A compound with a vlen member keeps its fill value, and the file reads

    This previously wrote a file that no HDF5 tool could open, reporting no
    error at the time it was written.
    """
    path = tmp_path / 'compound_vlen.h5'
    with File(path, 'w') as f:
        f.create_dataset('x', (3,), dtype=dt, fillvalue=fill)

    with File(path, 'r') as f:
        dset = f['x']
        assert dset.fillvalue['a'] == fill[0]
        np.testing.assert_array_equal(dset.fillvalue['b'], fill[1])
        np.testing.assert_array_equal(dset[1]['b'], fill[1])


@pytest.mark.thread_unsafe(reason="sometimes fails with >= 8 threads")
def test_vlen_fillvalue_from_created_file():
    """ A vlen fill value written by another tool reads back

    h5py could not write such a file before, and reading one aborted the
    process.
    """
    with File(get_data_file_path('vlen_seq_fillvalue.h5'), 'r') as f:
        np.testing.assert_array_equal(f['vlen_int32'].fillvalue, [10, 20, 30])
        np.testing.assert_array_equal(f['vlen_int32'][0], [10, 20, 30])


def test_vlen_fillvalue_hvl_t_is_wider_than_an_object_slot():
    """ Why the fill value cannot be read straight into the caller's buffer

    A variable-length sequence is an hvl_t, twice the width of the PyObject*
    that NumPy stores, so the value is converted through a buffer sized for
    the file datatype.  A variable-length string is a bare char*, which is why
    that one case happened to work before.
    """
    object_slot = np.zeros((1,), dtype=object).nbytes
    seq_size = h5t.py_create(h5py.vlen_dtype(np.int32), logical=1).get_size()
    str_size = h5t.py_create(h5py.string_dtype(), logical=1).get_size()

    assert seq_size == 2 * object_slot
    assert str_size == object_slot


@pytest.mark.parametrize('dt', [
    h5py.vlen_dtype(np.int32),
    h5py.string_dtype(),
    np.dtype([('a', 'i4'), ('b', h5py.string_dtype())]),
    np.dtype([('a', 'i4'), ('b', h5py.vlen_dtype(np.int32))]),
])
def test_vlen_unset_fillvalue_still_readable(dt, writable_file):
    """ Datasets with no fill value report the HDF5 default, an empty value """
    dset = writable_file.create_dataset(make_name(), (2,), dtype=dt)
    fill = dset.fillvalue

    assert dset._dcpl.fill_value_defined() != h5py.h5d.FILL_VALUE_USER_DEFINED
    # for a compound, the default is empty in the variable-length member
    assert len(fill['b'] if dt.names else fill) == 0


# Ways a datatype can carry a reference, from a bare reference to a reference
# nested three deep. H5Tconvert recurses, so the same conversion covers all of
# them. The point of testing the whole spectrum is that nothing here is coded
# for individually.
REFERENCE_CONTAINERS = [
    pytest.param(lambda base: base,
                 lambda ref: ref,
                 id='plain'),
    pytest.param(lambda base: np.dtype([('a', 'i4'), ('b', base)]),
                 lambda ref: (7, ref),
                 id='compound-member'),
    pytest.param(lambda base: np.dtype((base, (2,))),
                 lambda ref: [ref, ref],
                 id='array'),
    pytest.param(lambda base: h5py.vlen_dtype(base),
                 lambda ref: np.array([ref, ref], dtype=object),
                 id='vlen'),
    pytest.param(lambda base: np.dtype((h5py.vlen_dtype(base), (2,))),
                 lambda ref: [np.array([ref], dtype=object)] * 2,
                 id='array-of-vlen'),
    pytest.param(lambda base: np.dtype([('a', 'i4'),
                                        ('b', h5py.vlen_dtype(base))]),
                 lambda ref: (7, np.array([ref], dtype=object)),
                 id='compound-of-vlen'),
    pytest.param(lambda base: np.dtype([('a', 'i4'), ('b', base, (2,))]),
                 lambda ref: (7, [ref, ref]),
                 id='compound-of-array'),
]

def _unwrap_reference(value):
    """Pull the first reference out of whatever container holds it """
    for _ in range(4):
        if isinstance(value, np.void):
            value = value['b']
        elif isinstance(value, np.ndarray) and value.shape:
            value = value[0]
        else:
            break
    return value


@pytest.mark.parametrize('ref_kind', ['object', 'region'])
@pytest.mark.parametrize('make_dtype,make_fill', REFERENCE_CONTAINERS)
def test_reference_fillvalue(make_dtype, make_fill, ref_kind, tmp_path):
    """ Fill values carrying references round-trip and still dereference

    Asserting the reference resolves to the right object matters: a corrupted
    reference still reads back as an <HDF5 object reference> and would pass a
    round-trip check.
    """
    base = h5py.ref_dtype if ref_kind == 'object' else h5py.regionref_dtype
    path = tmp_path / 'refs.h5'

    with File(path, 'w') as f:
        target = f.create_dataset('target', (3,), dtype='i4')
        ref = target.ref if ref_kind == 'object' else target.regionref[0:2]
        f.create_dataset('x', (2,), dtype=make_dtype(base),
                         fillvalue=make_fill(ref))

    with File(path, 'r') as f:
        for value in (f['x'].fillvalue, f['x'][1]):
            assert f[_unwrap_reference(value)].name == '/target'


ARRAY_DTYPE_FILLVALUES = [
    (np.dtype(('f4', (3,))), [1.5, 2.5, 3.5]),
    (np.dtype(('f4', (3,))), 7),                       # broadcast a scalar
    (np.dtype(('i2', (2, 2))), [[1, 2], [3, 4]]),
    (np.dtype(('>f8', (2,))), [1.25, -2.5]),           # non-native byte order
    (np.dtype(('i4', (4,))), np.array([9, 8, 7, 6])),
    (np.dtype(('S5', (3,))), [b'aa', b'bb', b'cc']),   # fixed-length strings
    (np.dtype(('S4', (3,))), b'pad'),                  # broadcast one string
    (np.dtype(('c8', (2,))), [1 + 2j, 3 - 4j]),        # stored as compound
    (np.dtype(('?', (3,))), [True, False, True]),      # HDF5 enum
    (np.dtype(([('a', 'i4'), ('b', 'f8')], (2,))),     # compound base
     [(1, 2.0), (3, 4.0)]),
]


@pytest.mark.parametrize('dt,fillvalue', ARRAY_DTYPE_FILLVALUES)
def test_array_dtype_fillvalue(dt, fillvalue, writable_file):
    """ Datasets with an array datatype accept and report a fill value """
    expected = np.zeros((1,), dtype=dt)
    expected[0] = fillvalue

    dset = writable_file.create_dataset(make_name(), (2,), dtype=dt,
                                        fillvalue=fillvalue)

    assert dset.fillvalue.dtype == dt.base
    np.testing.assert_array_equal(dset.fillvalue, expected[0])
    np.testing.assert_array_equal(dset[0], expected[0])
    np.testing.assert_array_equal(dset[1], expected[0])


@pytest.mark.parametrize('dt,fillvalue', ARRAY_DTYPE_FILLVALUES)
def test_array_dtype_fillvalue_reopen(dt, fillvalue, tmp_path):
    """ An array datatype fill value survives a round trip through a file """
    expected = np.zeros((1,), dtype=dt)
    expected[0] = fillvalue

    path = tmp_path / 'array_fillvalue.h5'
    with File(path, 'w') as f:
        f.create_dataset('x', (2,), dtype=dt, fillvalue=fillvalue)

    with File(path, 'r') as f:
        np.testing.assert_array_equal(f['x'].fillvalue, expected[0])
        np.testing.assert_array_equal(f['x'][1], expected[0])


@pytest.mark.parametrize('base,fill', [
    (h5py.vlen_dtype(np.int32),
     [np.array([1, 2], dtype='i4'), np.array([3], dtype='i4')]),
    (h5py.string_dtype(), [b'ab', b'cde']),
])
def test_array_of_vlen_fillvalue(base, fill, tmp_path):
    """ An array datatype over a variable-length base takes a fill value

    This needs both halves of this change: naming the array datatype, which
    NumPy cannot express on an array, and converting the variable-length
    members through the registered converters.
    """
    dt = np.dtype((base, (2,)))
    path = tmp_path / 'array_vlen.h5'
    with File(path, 'w') as f:
        f.create_dataset('x', (2,), dtype=dt, fillvalue=fill)

    with File(path, 'r') as f:
        got = f['x'].fillvalue
        assert len(got) == 2
        for actual, want in zip(got, fill):
            np.testing.assert_array_equal(actual, want)
        np.testing.assert_array_equal(f['x'][1][0], fill[0])


def test_array_dtype_fillvalue_defined(writable_file):
    """ An array datatype fill value is recorded as user-defined """
    dt = np.dtype(('f4', (3,)))
    dset = writable_file.create_dataset(make_name(), (2,), dtype=dt,
                                        fillvalue=[1, 2, 3])
    assert dset._dcpl.fill_value_defined() == h5py.h5d.FILL_VALUE_USER_DEFINED


def test_array_dtype_unset_fillvalue(writable_file):
    """ An array datatype without a fill value reports zeros """
    dt = np.dtype(('f4', (3,)))
    dset = writable_file.create_dataset(make_name(), (2,), dtype=dt)
    np.testing.assert_array_equal(dset.fillvalue, np.zeros(3, dtype='f4'))


@pytest.mark.skipif(h5py.version.hdf5_version_tuple < (2, 0, 0),
                    reason="Requires HDF5 >= 2.0")
@pytest.mark.skipif(not h5py.get_config().has_native_complex,
                    reason="Native HDF5 complex number datatypes not available")
def test_array_dtype_native_complex_fillvalue(tmp_path):
    """ An array of native H5T_COMPLEX accepts a fill value """
    fillvalue = [1 + 2j, 3 - 4j]
    expected = np.array(fillvalue, dtype='c8')
    path = tmp_path / 'native_complex.h5'

    with File(path, 'w') as f:
        tid = h5t.array_create(h5t.NATIVE_FLOAT_COMPLEX, (2,))
        dset = f.create_dataset('x', (2,), dtype=tid, fillvalue=fillvalue)

        assert dset.id.get_type().get_super().get_class() == h5t.COMPLEX
        np.testing.assert_array_equal(dset.fillvalue, expected)
        np.testing.assert_array_equal(dset[1], expected)

    with File(path, 'r') as f:
        dset = f['x']
        assert dset.id.get_type().get_super().get_class() == h5t.COMPLEX
        np.testing.assert_array_equal(dset.fillvalue, expected)


def test_array_dtype_fixed_utf8_fillvalue(writable_file):
    """ An array of fixed-length UTF-8 strings keeps its character set """
    dt = np.dtype((h5py.string_dtype(encoding='utf-8', length=6), (2,)))
    fillvalue = ['b\u00e1r'.encode('utf-8'), b'ok']

    dset = writable_file.create_dataset(make_name(), (2,), dtype=dt,
                                        fillvalue=fillvalue)

    assert dset.id.get_type().get_super().get_cset() == h5t.CSET_UTF8
    np.testing.assert_array_equal(dset.fillvalue,
                                  np.array(fillvalue, dtype='S6'))


@pytest.mark.parametrize('method', ['set_fill_value', 'get_fill_value'])
def test_fill_value_buffer_too_small(method):
    """ Naming a datatype must not let it overrun the supplied buffer """
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dt = np.dtype(('f4', (3,)))
    with pytest.raises(ValueError, match='too small|needs'):
        getattr(dcpl, method)(np.zeros(1, dtype='f4'), dt)


class TestCreateNamedType(BaseDataset):

    """
        Feature: Datasets created from an existing named type
    """

    def test_named(self):
        """ Named type object works and links the dataset to type """
        name = make_name("type")
        self.f[name] = np.dtype('f8')
        dt = self.f[name]
        dset = self.f.create_dataset(make_name("x"), (100,), dtype=dt)
        self.assertEqual(dset.dtype, np.dtype('f8'))
        self.assertEqual(dset.id.get_type(), dt.id)
        self.assertTrue(dset.id.get_type().committed())


@ut.skipIf('gzip' not in h5py.filters.encode, "DEFLATE is not installed")
class TestCreateGzip(BaseDataset):

    """
        Feature: Datasets created with gzip compression
    """

    def test_gzip(self):
        """ Create with explicit gzip options """
        dset = self.f.create_dataset(make_name(), (20, 30), 'f4', compression='gzip',
                                     compression_opts=9)
        self.assertEqual(dset.compression, 'gzip')
        self.assertEqual(dset.compression_opts, 9)

    def test_gzip_implicit(self):
        """ Create with implicit gzip level (level 4) """
        dset = self.f.create_dataset(make_name(), (20, 30), 'f4', compression='gzip')
        self.assertEqual(dset.compression, 'gzip')
        self.assertEqual(dset.compression_opts, 4)

    @pytest.mark.thread_unsafe(reason="monkey-patch")
    def test_gzip_number(self):
        """ Create with gzip level by specifying integer """
        name = make_name()
        dset = self.f.create_dataset(name, (20, 30), 'f4', compression=7)
        self.assertEqual(dset.compression, 'gzip')
        self.assertEqual(dset.compression_opts, 7)

        original_compression_vals = h5py._hl.dataset._LEGACY_GZIP_COMPRESSION_VALS
        try:
            h5py._hl.dataset._LEGACY_GZIP_COMPRESSION_VALS = tuple()
            with self.assertRaises(ValueError):
                dset = self.f.create_dataset(name, (20, 30), 'f4', compression=7)
        finally:
            h5py._hl.dataset._LEGACY_GZIP_COMPRESSION_VALS = original_compression_vals

    def test_gzip_exc(self):
        """ Illegal gzip level (explicit or implicit) raises ValueError """
        name = make_name()
        with self.assertRaises((ValueError, RuntimeError)):
            self.f.create_dataset(name, (20, 30), 'f4', compression=14)
        with self.assertRaises(ValueError):
            self.f.create_dataset(name, (20, 30), 'f4', compression=-4)
        with self.assertRaises(ValueError):
            self.f.create_dataset(name, (20, 30), 'f4', compression='gzip',
                                  compression_opts=14)


@ut.skipIf('gzip' not in h5py.filters.encode, "DEFLATE is not installed")
class TestCreateCompressionNumber(BaseDataset):

    """
        Feature: Datasets created with a compression code
    """
    @pytest.mark.thread_unsafe(reason="monkey-patch")
    def test_compression_number(self):
        """ Create with compression number of gzip (h5py.h5z.FILTER_DEFLATE) and a compression level of 7"""
        original_compression_vals = h5py._hl.dataset._LEGACY_GZIP_COMPRESSION_VALS
        try:
            h5py._hl.dataset._LEGACY_GZIP_COMPRESSION_VALS = tuple()
            dset = self.f.create_dataset('foo', (20, 30), compression=h5py.h5z.FILTER_DEFLATE, compression_opts=(7,), dtype='f4')
        finally:
            h5py._hl.dataset._LEGACY_GZIP_COMPRESSION_VALS = original_compression_vals

        self.assertEqual(dset.compression, 'gzip')
        self.assertEqual(dset.compression_opts, 7)

    @pytest.mark.thread_unsafe(reason="monkey-patch")
    def test_compression_number_invalid(self):
        """ Create with invalid compression numbers  """
        with self.assertRaises(ValueError) as e:
            self.f.create_dataset('foo', (20, 30), compression=-999, dtype='f4')
        self.assertIn("Invalid filter", str(e.exception))

        with self.assertRaises(ValueError) as e:
            self.f.create_dataset('foo', (20, 30), compression=100, dtype='f4')
        self.assertIn("Unknown compression", str(e.exception))

        original_compression_vals = h5py._hl.dataset._LEGACY_GZIP_COMPRESSION_VALS
        try:
            h5py._hl.dataset._LEGACY_GZIP_COMPRESSION_VALS = tuple()

            # Using gzip compression requires a compression level specified in compression_opts
            with self.assertRaises(IndexError):
                self.f.create_dataset('foo', (20, 30), compression=h5py.h5z.FILTER_DEFLATE, dtype='f4')
        finally:
            h5py._hl.dataset._LEGACY_GZIP_COMPRESSION_VALS = original_compression_vals


@ut.skipIf('lzf' not in h5py.filters.encode, "LZF is not installed")
class TestCreateLZF(BaseDataset):

    """
        Feature: Datasets created with LZF compression
    """

    def test_lzf_sparse(self):
        """ Create with explicit lzf (empty chunks)"""
        dset = self.f.create_dataset(make_name(), (20, 30), compression='lzf', dtype='f4')
        self.assertEqual(dset.compression, 'lzf')
        self.assertEqual(dset.compression_opts, None)

    def test_lzf_dense(self):
        """ Create with explicit lzf (populated)"""
        name = make_name()
        testdata = np.arange(100)
        dset = self.f.create_dataset(name, data=testdata, compression='lzf')
        self.assertEqual(dset.compression, 'lzf')
        self.assertEqual(dset.compression_opts, None)

        self.f.flush()  # Actually write to file

        readdata = self.f[name][()]
        self.assertArrayEqual(readdata, testdata)

    def test_lzf_exc(self):
        """ Giving lzf options raises ValueError """
        with self.assertRaises(ValueError):
            self.f.create_dataset(make_name(), (20, 30), 'f4', compression='lzf',
                                  compression_opts=4)


@ut.skipIf('szip' not in h5py.filters.encode, "SZIP is not installed")
class TestCreateSZIP(BaseDataset):

    """
        Feature: Datasets created with LZF compression
    """

    def test_szip(self):
        """ Create with explicit szip """
        dset = self.f.create_dataset(make_name(), (20, 30), 'f4', compression='szip',
                                     compression_opts=('ec', 16))


@ut.skipIf('shuffle' not in h5py.filters.encode, "SHUFFLE is not installed")
class TestCreateShuffle(BaseDataset):

    """
        Feature: Datasets can use shuffling filter
    """

    def test_shuffle(self):
        """ Enable shuffle filter """
        dset = self.f.create_dataset(make_name(), (20, 30), shuffle=True, dtype='f4')
        self.assertTrue(dset.shuffle)


@ut.skipIf('fletcher32' not in h5py.filters.encode, "FLETCHER32 is not installed")
class TestCreateFletcher32(BaseDataset):
    """
        Feature: Datasets can use the fletcher32 filter
    """

    def test_fletcher32(self):
        """ Enable fletcher32 filter """
        dset = self.f.create_dataset(make_name(), (20, 30), fletcher32=True, dtype='f4')
        self.assertTrue(dset.fletcher32)


@ut.skipIf('scaleoffset' not in h5py.filters.encode, "SCALEOFFSET is not installed")
class TestCreateScaleOffset(BaseDataset):
    """
        Feature: Datasets can use the scale/offset filter

    Note: loss of precision caused by scaleoffset only becomes visible
    when closing and reopening the File.
    Can't close/reopen the shared self.f in pytest-run-parallel.
    """
    def test_float_fails_without_options(self):
        """ Ensure that a scale factor is required for scaleoffset compression of floating point data """

        with self.assertRaises(ValueError):
            dset = self.f.create_dataset(make_name(), (20, 30), dtype=float, scaleoffset=True)

    def test_non_integer(self):
        """ Check when scaleoffset is negetive"""

        with self.assertRaises(ValueError):
            dset = self.f.create_dataset(make_name(), (20, 30), dtype=float, scaleoffset=-0.1)

    def test_unsupport_dtype(self):
        """ Check when dtype is unsupported type"""

        with self.assertRaises(TypeError):
            dset = self.f.create_dataset(make_name(), (20, 30), dtype=bool, scaleoffset=True)

    def test_float(self):
        """ Scaleoffset filter works for floating point data """

        scalefac = 4
        shape = (100, 300)
        range = 20 * 10 ** scalefac
        testdata = (np.random.rand(*shape) - 0.5) * range
        fname = self.mktemp()

        with h5py.File(fname, 'w') as f:
            dset = f.create_dataset(
                'foo', shape, dtype=np.float64, scaleoffset=scalefac
            )
            # Dataset reports that scaleoffset is in use
            assert dset.scaleoffset is not None
            # Dataset round-trips
            dset[...] = testdata

        with h5py.File(fname, 'r') as f:
            readdata = f['foo'][...]

        # Test that data round-trips to requested precision
        self.assertArrayEqual(readdata, testdata, precision=10 ** (-scalefac))
        # Test that the filter is actually active (i.e. compression is lossy)
        assert not (readdata == testdata).all()

    def test_int(self):
        """ Scaleoffset filter works for integer data with default precision """

        nbits = 12
        shape = (100, 300)
        testdata = np.random.randint(0, 2 ** nbits - 1, size=shape, dtype=np.int64)
        fname = self.mktemp()

        with h5py.File(fname, 'w') as f:
            # Create dataset; note omission of nbits (for library-determined precision)
            dset = f.create_dataset('foo', shape, dtype=np.int64, scaleoffset=True)
            # Dataset reports scaleoffset enabled
            assert dset.scaleoffset is not None
            # Data round-trips correctly and identically
            dset[...] = testdata

        with h5py.File(fname, 'r') as f:
            readdata = f['foo'][...]

        self.assertArrayEqual(readdata, testdata)

    def test_int_with_minbits(self):
        """ Scaleoffset filter works for integer data with specified precision """

        nbits = 12
        shape = (100, 300)
        testdata = np.random.randint(0, 2 ** nbits, size=shape, dtype=np.int64)
        fname = self.mktemp()

        with h5py.File(fname, 'w') as f:
            dset = f.create_dataset('foo', shape, dtype=np.int64, scaleoffset=nbits)
            # Dataset reports scaleoffset enabled with correct precision
            self.assertTrue(dset.scaleoffset == 12)
            # Data round-trips correctly
            dset[...] = testdata

        with h5py.File(fname, 'r') as f:
            readdata = f['foo'][...]

        self.assertArrayEqual(readdata, testdata)

    def test_int_with_minbits_lossy(self):
        """ Scaleoffset filter works for integer data with specified precision """

        nbits = 12
        shape = (100, 300)
        testdata = np.random.randint(0, 2 ** (nbits + 1) - 1, size=shape, dtype=np.int64)
        fname = self.mktemp()

        with h5py.File(fname, 'w') as f:
            dset = f.create_dataset('foo', shape, dtype=np.int64, scaleoffset=nbits)
            # Dataset reports scaleoffset enabled with correct precision
            self.assertTrue(dset.scaleoffset == 12)
            # Data can be written and read
            dset[...] = testdata

        with h5py.File(fname, 'r') as f:
            readdata = f['foo'][...]

        # Compression is lossy
        assert not (readdata == testdata).all()


class TestExternal(BaseDataset):
    """
        Feature: Datasets with the external storage property
    """
    def test_contents(self):
        """ Create and access an external dataset """

        shape = (6, 100)
        testdata = np.random.random(shape)

        # create a dataset in an external file and set it
        ext_file = self.mktemp()
        external = [(ext_file, 0, h5f.UNLIMITED)]
        # ${ORIGIN} should be replaced by the parent dir of the HDF5 file
        dset = self.f.create_dataset(make_name(), shape, dtype=testdata.dtype, external=external, efile_prefix="${ORIGIN}")
        dset[...] = testdata

        assert dset.external is not None

        # verify file's existence, size, and contents
        with open(ext_file, 'rb') as fid:
            contents = fid.read()
        assert contents == testdata.tobytes()

        efile_prefix = pathlib.Path(dset.id.get_access_plist().get_efile_prefix().decode()).as_posix()
        parent = pathlib.Path(self.f.filename).parent.as_posix()
        assert efile_prefix == parent

    def test_contents_efile_prefix(self):
        """ Create and access an external dataset using an efile_prefix"""
        name = make_name()
        shape = (6, 100)
        testdata = np.random.random(shape)

        # create a dataset in an external file and set it
        ext_file = self.mktemp()
        # set only the basename, let the efile_prefix do the rest
        external = [(os.path.basename(ext_file), 0, h5f.UNLIMITED)]
        dset = self.f.create_dataset(name, shape, dtype=testdata.dtype, external=external, efile_prefix=os.path.dirname(ext_file))
        dset[...] = testdata

        assert dset.external is not None

        # verify file's existence, size, and contents
        with open(ext_file, 'rb') as fid:
            contents = fid.read()
        assert contents == testdata.tobytes()

        # check efile_prefix
        efile_prefix = pathlib.Path(dset.id.get_access_plist().get_efile_prefix().decode()).as_posix()
        parent = pathlib.Path(ext_file).parent.as_posix()
        assert efile_prefix == parent

        dset2 = self.f.require_dataset(name, shape, testdata.dtype, efile_prefix=os.path.dirname(ext_file))
        assert dset2.external is not None
        dset2[()] == testdata

    def test_name_str(self):
        """ External argument may be a file name str only """

        self.f.create_dataset(make_name(), (6, 100), external=self.mktemp(), dtype='f4')

    def test_name_path(self):
        """ External argument may be a file name path only """

        self.f.create_dataset(make_name(), (6, 100), 'f4',
                              external=pathlib.Path(self.mktemp()))

    def test_iter_multi(self):
        """ External argument may be an iterable of multiple tuples """

        ext_file = self.mktemp()
        N = 100
        external = iter((ext_file, x * 1000, 1000) for x in range(N))
        dset = self.f.create_dataset(make_name(), (6, 100), external=external, dtype='f4')
        assert len(dset.external) == N

    def test_invalid(self):
        """ Test with invalid external lists """

        shape = (6, 100)
        ext_file = self.mktemp()

        for exc_type, external in [
            (TypeError, [ext_file]),
            (TypeError, [ext_file, 0]),
            (TypeError, [ext_file, 0, h5f.UNLIMITED]),
            (ValueError, [(ext_file,)]),
            (ValueError, [(ext_file, 0)]),
            (ValueError, [(ext_file, 0, h5f.UNLIMITED, 0)]),
            (TypeError, [(ext_file, 0, "h5f.UNLIMITED")]),
        ]:
            with self.assertRaises(exc_type):
                self.f.create_dataset(make_name(), shape, external=external, dtype='f4')

    def test_create_expandable(self):
        """ Create expandable external dataset """

        ext_file = self.mktemp()
        shape = (128, 64)
        maxshape = (None, 64)
        exp_dset = self.f.create_dataset(
            make_name(), shape, 'f4', maxshape=maxshape, external=ext_file
        )
        assert exp_dset.chunks is None
        assert exp_dset.shape == shape
        assert exp_dset.maxshape == maxshape


class TestAutoCreate(BaseDataset):

    """
        Feature: Datasets auto-created from data produce the correct types
    """
    def assert_string_type(self, ds, cset, variable=True):
        tid = ds.id.get_type()
        self.assertEqual(type(tid), h5py.h5t.TypeStringID)
        self.assertEqual(tid.get_cset(), cset)
        if variable:
            assert tid.is_variable_str()

    def test_vlen_bytes(self):
        """Assigning byte strings produces a vlen string ASCII dataset """
        x = make_name("x")
        y = make_name("y")
        z = make_name("z")

        self.f[x] = b"Hello there"
        self.assert_string_type(self.f[x], h5py.h5t.CSET_ASCII)

        self.f[y] = [b"a", b"bc"]
        self.assert_string_type(self.f[y], h5py.h5t.CSET_ASCII)

        self.f[z] = np.array([b"a", b"bc"], dtype=np.object_)
        self.assert_string_type(self.f[z], h5py.h5t.CSET_ASCII)

    def test_vlen_unicode(self):
        """Assigning unicode strings produces a vlen string UTF-8 dataset """
        x = make_name("x")
        y = make_name("y")
        z = make_name("z")

        self.f[x] = "Hello there" + chr(0x2034)
        self.assert_string_type(self.f[x], h5py.h5t.CSET_UTF8)

        self.f[y] = ["a", "bc"]
        self.assert_string_type(self.f[y], h5py.h5t.CSET_UTF8)

        # 2D array; this only works with an array, not nested lists
        self.f[z] = np.array([["a", "bc"]], dtype=np.object_)
        self.assert_string_type(self.f[z], h5py.h5t.CSET_UTF8)

    def test_string_fixed(self):
        """ Assignment of fixed-length byte string produces a fixed-length
        ascii dataset """
        name = make_name()
        self.f[name] = np.bytes_("Hello there")
        ds = self.f[name]
        self.assert_string_type(ds, h5py.h5t.CSET_ASCII, variable=False)
        self.assertEqual(ds.id.get_type().get_size(), 11)


class TestCreateLike(BaseDataset):
    def test_no_chunks(self):
        x = make_name("x")
        y = make_name("y")

        self.f[x] = np.arange(25).reshape(5, 5)
        self.f.create_dataset_like(y, self.f[x])
        dslike = self.f[y]
        self.assertEqual(dslike.shape, (5, 5))
        self.assertIs(dslike.chunks, None)

    def test_track_times(self):
        x = make_name("x")
        y = make_name("y")
        z = make_name("z")
        w = make_name("w")

        orig = self.f.create_dataset(x, data=np.arange(12),
                                     track_times=True)
        self.assertNotEqual(0, h5py.h5g.get_objinfo(orig._id).mtime)
        similar = self.f.create_dataset_like(y, orig)
        self.assertNotEqual(0, h5py.h5g.get_objinfo(similar._id).mtime)

        orig = self.f.create_dataset(z, data=np.arange(12),
                                     track_times=False)
        self.assertEqual(0, h5py.h5g.get_objinfo(orig._id).mtime)
        similar = self.f.create_dataset_like(w, orig)
        self.assertEqual(0, h5py.h5g.get_objinfo(similar._id).mtime)

    def test_maxshape(self):
        """ Test when other.maxshape != other.shape """

        other = self.f.create_dataset(make_name("x"), (10,), maxshape=20, dtype='f4')
        similar = self.f.create_dataset_like(make_name("y"), other)
        self.assertEqual(similar.shape, (10,))
        self.assertEqual(similar.maxshape, (20,))

class TestChunkIterator(BaseDataset):
    def test_no_chunks(self):
        dset = self.f.create_dataset(make_name(), (), dtype='f4')
        with self.assertRaises(TypeError):
            dset.iter_chunks()

    def test_rank_mismatch(self):
        dset = self.f.create_dataset(make_name(), shape=(100,), chunks=(32,), dtype='f4')
        with self.assertRaises(ValueError):
            dset.iter_chunks((slice(19,67), 9))

    def test_1d(self):
        dset = self.f.create_dataset(make_name(), (100,), chunks=(32,), dtype='f4')
        expected = ((slice(0,32,1),), (slice(32,64,1),), (slice(64,96,1),),
            (slice(96,100,1),))
        self.assertEqual(list(dset.iter_chunks()), list(expected))
        expected = ((slice(50,64,1),), (slice(64,96,1),), (slice(96,97,1),))
        self.assertEqual(list(dset.iter_chunks(np.s_[50:97])), list(expected))
        expected = ((slice(0,32,1),), (slice(32,50,1),))
        self.assertEqual(list(dset.iter_chunks(np.s_[:50])), list(expected))
        expected = ((slice(96,97,1),),)
        self.assertEqual(list(dset.iter_chunks(np.s_[96])), list(expected))

    def test_2d(self):
        dset = self.f.create_dataset(make_name(), (100,100), chunks=(32,64), dtype='f4')
        expected = (
            (slice(0, 32, 1), slice(0, 64, 1)),
            (slice(0, 32, 1), slice(64, 100, 1)),
            (slice(32, 64, 1), slice(0, 64, 1)),
            (slice(32, 64, 1), slice(64, 100, 1)),
            (slice(64, 96, 1), slice(0, 64, 1)),
            (slice(64, 96, 1), slice(64, 100, 1)),
            (slice(96, 100, 1), slice(0, 64, 1)),
            (slice(96, 100, 1), slice(64, 100, 1)),
        )
        self.assertEqual(list(dset.iter_chunks()), list(expected))
        expected = ((slice(48, 52, 1), slice(40, 50, 1)),)
        self.assertEqual(list(dset.iter_chunks(np.s_[48:52,40:50])), list(expected))
        expected = (
            (slice(0, 32, 1), slice(40, 64, 1)),
            (slice(0, 32, 1), slice(64, 100, 1)),
            (slice(32, 52, 1), slice(40, 64, 1)),
            (slice(32, 52, 1), slice(64, 100, 1)),
        )
        self.assertEqual(list(dset.iter_chunks(np.s_[:52,40:])), list(expected))
        expected = (
            (slice(96, 97, 1), slice(19, 64, 1)),
            (slice(96, 97, 1), slice(64, 67, 1)),
        )
        self.assertEqual(list(dset.iter_chunks(np.s_[96,19:67])), list(expected))

    def test_2d_partial_slice(self):
        dset = self.f.create_dataset(make_name(), (5,5), chunks=(2,2), dtype='f4')
        expected = ((slice(3, 4, 1), slice(3, 4, 1)),
                   (slice(3, 4, 1), slice(4, 5, 1)),
                   (slice(4, 5, 1), slice(3, 4, 1)),
                   (slice(4, 5, 1), slice(4, 5, 1)))
        sel = slice(3,5)
        self.assertEqual(list(dset.iter_chunks((sel, sel))), list(expected))



class TestResize(BaseDataset):

    """
        Feature: Datasets created with "maxshape" may be resized
    """

    def test_create(self):
        """ Create dataset with "maxshape" """
        dset = self.f.create_dataset(make_name(), (20, 30), maxshape=(20, 60), dtype='f4')
        self.assertIsNot(dset.chunks, None)
        self.assertEqual(dset.maxshape, (20, 60))

    def test_create_1D_integer_maxshape_tuple(self):
        """ Create dataset with "maxshape" using tuple shape and integer maxshape"""
        dset = self.f.create_dataset(make_name(), (20,), maxshape=20, dtype='f4')
        self.assertIsNot(dset.chunks, None)
        self.assertEqual(dset.maxshape, (20,))

    def test_create_1D_integer_maxshape_integer(self):
        """ Create dataset with "maxshape" using integer shape and integer maxshape"""
        dset = self.f.create_dataset(make_name(), 20, maxshape=20, dtype='f4')
        self.assertEqual(dset.maxshape, (20,))

    def test_resize(self):
        """ Datasets may be resized up to maxshape """
        dset = self.f.create_dataset(make_name(), (20, 30), maxshape=(20, 60), dtype='f4')
        self.assertEqual(dset.shape, (20, 30))
        dset.resize((20, 50))
        self.assertEqual(dset.shape, (20, 50))
        dset.resize((20, 60))
        self.assertEqual(dset.shape, (20, 60))

    def test_resize_1D(self):
        """ Datasets may be resized up to maxshape using integer maxshape"""
        dset = self.f.create_dataset(make_name(), 20, maxshape=40, dtype='f4')
        self.assertEqual(dset.shape, (20,))
        dset.resize((30,))
        self.assertEqual(dset.shape, (30,))

    def test_resize_over(self):
        """ Resizing past maxshape triggers an exception """
        dset = self.f.create_dataset(make_name(), (20, 30), maxshape=(20, 60), dtype='f4')
        with self.assertRaises(Exception):
            dset.resize((20, 70))

    def test_resize_nonchunked(self):
        """ Resizing non-chunked dataset raises TypeError """
        dset = self.f.create_dataset(make_name(), (20, 30), dtype='f4')
        with self.assertRaises(TypeError):
            dset.resize((20, 60))

    def test_resize_axis(self):
        """ Resize specified axis """
        dset = self.f.create_dataset(make_name(), (20, 30), maxshape=(20, 60), dtype='f4')
        dset.resize(50, axis=1)
        self.assertEqual(dset.shape, (20, 50))

    def test_axis_exc(self):
        """ Illegal axis raises ValueError """
        dset = self.f.create_dataset(make_name(), (20, 30), maxshape=(20, 60), dtype='f4')
        with self.assertRaises(ValueError):
            dset.resize(50, axis=2)

    def test_zero_dim(self):
        """ Allow zero-length initial dims for unlimited axes (issue 111) """
        dset = self.f.create_dataset(make_name(), (15, 0), maxshape=(15, None), dtype='f4')
        self.assertEqual(dset.shape, (15, 0))
        self.assertEqual(dset.maxshape, (15, None))


class TestDtype(BaseDataset):

    """
        Feature: Dataset dtype is available as .dtype property
    """

    def test_dtype(self):
        """ Retrieve dtype from dataset """
        dset = self.f.create_dataset(make_name(), (5,), '|S10')
        self.assertEqual(dset.dtype, np.dtype('|S10'))

    def test_dtype_complex32(self):
        """ Retrieve dtype from complex float16 dataset (gh-2156) """
        # No native support in numpy as of v1.23.3, so expect compound type.
        complex32 = np.dtype([('r', np.float16), ('i', np.float16)])
        dset = self.f.create_dataset(make_name(), (5,), complex32)
        self.assertEqual(dset.dtype, complex32)


class TestLen(BaseDataset):

    """
        Feature: Size of first axis is available via Python's len
    """

    def test_len(self):
        """ Python len() (under 32 bits) """
        dset = self.f.create_dataset(make_name(), (312, 15), dtype='f4')
        self.assertEqual(len(dset), 312)

    def test_len_big(self):
        """ Python len() vs Dataset.len() """
        dset = self.f.create_dataset(make_name(), (2 ** 33, 15), dtype='f4')
        self.assertEqual(dset.shape, (2 ** 33, 15))
        if sys.maxsize == 2 ** 31 - 1:
            with self.assertRaises(OverflowError):
                len(dset)
        else:
            self.assertEqual(len(dset), 2 ** 33)
        self.assertEqual(dset.len(), 2 ** 33)


class TestIter(BaseDataset):

    """
        Feature: Iterating over a dataset yields rows
    """

    def test_iter(self):
        """ Iterating over a dataset yields rows """
        data = np.arange(30, dtype='f').reshape((10, 3))
        dset = self.f.create_dataset(make_name(), data=data)
        for x, y in zip(dset, data, strict=True):
            self.assertEqual(len(x), 3)
            self.assertArrayEqual(x, y)

    def test_iter_scalar(self):
        """ Iterating over scalar dataset raises TypeError """
        dset = self.f.create_dataset(make_name(), shape=(), dtype='f4')
        with self.assertRaises(TypeError):
            [x for x in dset]


class TestStrings(BaseDataset):

    """
        Feature: Datasets created with vlen and fixed datatypes correctly
        translate to and from HDF5
    """

    def test_vlen_bytes(self):
        """ Vlen bytes dataset maps to vlen ascii in the file """
        dt = h5py.string_dtype(encoding='ascii')
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt)
        tid = ds.id.get_type()
        self.assertEqual(type(tid), h5py.h5t.TypeStringID)
        self.assertEqual(tid.get_cset(), h5py.h5t.CSET_ASCII)
        string_info = h5py.check_string_dtype(ds.dtype)
        self.assertEqual(string_info.encoding, 'ascii')

    def test_vlen_bytes_fillvalue(self):
        """ Vlen bytes dataset handles fillvalue """
        dt = h5py.string_dtype(encoding='ascii')
        fill_value = b'bar'
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt, fillvalue=fill_value)
        self.assertEqual(ds[0], fill_value)
        self.assertEqual(ds.asstr()[0], fill_value.decode())
        self.assertEqual(ds.fillvalue, fill_value)

    def test_vlen_unicode(self):
        """ Vlen unicode dataset maps to vlen utf-8 in the file """
        dt = h5py.string_dtype()
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt)
        tid = ds.id.get_type()
        self.assertEqual(type(tid), h5py.h5t.TypeStringID)
        self.assertEqual(tid.get_cset(), h5py.h5t.CSET_UTF8)
        string_info = h5py.check_string_dtype(ds.dtype)
        self.assertEqual(string_info.encoding, 'utf-8')

    def test_vlen_unicode_fillvalue(self):
        """ Vlen unicode dataset handles fillvalue """
        dt = h5py.string_dtype()
        fill_value = 'bár'
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt, fillvalue=fill_value)
        self.assertEqual(ds[0], fill_value.encode("utf-8"))
        self.assertEqual(ds.asstr()[0], fill_value)
        self.assertEqual(ds.fillvalue, fill_value.encode("utf-8"))

    def test_fixed_ascii(self):
        """ Fixed-length bytes dataset maps to fixed-length ascii in the file
        """
        dt = np.dtype("|S10")
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt)
        tid = ds.id.get_type()
        self.assertEqual(type(tid), h5py.h5t.TypeStringID)
        self.assertFalse(tid.is_variable_str())
        self.assertEqual(tid.get_size(), 10)
        self.assertEqual(tid.get_cset(), h5py.h5t.CSET_ASCII)
        string_info = h5py.check_string_dtype(ds.dtype)
        self.assertEqual(string_info.encoding, 'ascii')
        self.assertEqual(string_info.length, 10)

    def test_fixed_bytes_fillvalue(self):
        """ Vlen bytes dataset handles fillvalue """
        dt = h5py.string_dtype(encoding='ascii', length=10)
        fill_value = b'bar'
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt, fillvalue=fill_value)
        self.assertEqual(ds[0], fill_value)
        self.assertEqual(ds.asstr()[0], fill_value.decode())
        self.assertEqual(ds.fillvalue, fill_value)

    def test_fixed_utf8(self):
        dt = h5py.string_dtype(encoding='utf-8', length=5)
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt)
        tid = ds.id.get_type()
        self.assertEqual(tid.get_cset(), h5py.h5t.CSET_UTF8)
        s = 'cù'
        ds[0] = s.encode('utf-8')
        ds[1] = s
        ds[2:4] = [s, s]
        ds[4:6] = np.array([s, s], dtype=object)
        ds[6:8] = np.array([s.encode('utf-8')] * 2, dtype=dt)
        with self.assertRaises(TypeError):
            ds[8:10] = np.array([s, s], dtype='U')

        np.testing.assert_array_equal(ds[:8], np.array([s.encode('utf-8')] * 8, dtype='S'))

    def test_fixed_utf_8_fillvalue(self):
        """ Vlen unicode dataset handles fillvalue """
        dt = h5py.string_dtype(encoding='utf-8', length=10)
        fill_value = 'bár'.encode("utf-8")
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt, fillvalue=fill_value)
        self.assertEqual(ds[0], fill_value)
        self.assertEqual(ds.asstr()[0], fill_value.decode("utf-8"))
        self.assertEqual(ds.fillvalue, fill_value)

    def test_fixed_unicode(self):
        """ Fixed-length unicode datasets are unsupported (raise TypeError) """
        dt = np.dtype("|U10")
        with self.assertRaises(TypeError):
            ds = self.f.create_dataset(make_name(), (100,), dtype=dt)

    def test_roundtrip_vlen_bytes(self):
        """ writing and reading to vlen bytes dataset preserves type and content
        """
        dt = h5py.string_dtype(encoding='ascii')
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt)
        data = b"Hello\xef"
        ds[0] = data
        out = ds[0]
        self.assertEqual(type(out), bytes)
        self.assertEqual(out, data)

    def test_roundtrip_fixed_bytes(self):
        """ Writing to and reading from fixed-length bytes dataset preserves
        type and content """
        dt = np.dtype("|S10")
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt)
        data = b"Hello\xef"
        ds[0] = data
        out = ds[0]
        self.assertEqual(type(out), np.bytes_)
        self.assertEqual(out, data)

    def test_retrieve_vlen_unicode(self):
        dt = h5py.string_dtype()
        ds = self.f.create_dataset(make_name(), (10,), dtype=dt)
        data = "fàilte"
        ds[0] = data
        self.assertIsInstance(ds[0], bytes)
        out = ds.asstr()[0]
        self.assertIsInstance(out, str)
        self.assertEqual(out, data)

    def test_asstr(self):
        ds = self.f.create_dataset(make_name(), (10,), dtype=h5py.string_dtype())
        data = "fàilte"
        ds[0] = data

        strwrap1 = ds.asstr('ascii')
        with self.assertRaises(UnicodeDecodeError):
            strwrap1[0]

        # Different errors parameter
        self.assertEqual(ds.asstr('ascii', 'ignore')[0], 'filte')

        # latin-1 will decode it but give the wrong text
        self.assertNotEqual(ds.asstr('latin-1')[0], data)

        # len of ds
        self.assertEqual(10, len(ds.asstr()))

        # Array output
        np.testing.assert_array_equal(
            ds.asstr()[:1], np.array([data], dtype=object)
        )

        np.testing.assert_array_equal(
            np.asarray(ds.asstr())[:1], np.array([data], dtype=object)
        )

    def test_asstr_fixed(self):
        dt = h5py.string_dtype(length=5)
        ds = self.f.create_dataset(make_name(), (10,), dtype=dt)
        data = 'cù'
        ds[0] = np.array(data.encode('utf-8'), dtype=dt)

        self.assertIsInstance(ds[0], np.bytes_)
        out = ds.asstr()[0]
        self.assertIsInstance(out, str)
        self.assertEqual(out, data)

        # Different errors parameter
        self.assertEqual(ds.asstr('ascii', 'ignore')[0], 'c')

        # latin-1 will decode it but give the wrong text
        self.assertNotEqual(ds.asstr('latin-1')[0], data)

        # Array output
        np.testing.assert_array_equal(
            ds.asstr()[:1], np.array([data], dtype=object)
        )

    def test_unicode_write_error(self):
        """Encoding error when writing a non-ASCII string to an ASCII vlen dataset"""
        dt = h5py.string_dtype('ascii')
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt)
        data = "fàilte"
        with self.assertRaises(UnicodeEncodeError):
            ds[0] = data

    def test_unicode_write_bytes(self):
        """ Writing valid utf-8 byte strings to a unicode vlen dataset is OK
        """
        dt = h5py.string_dtype()
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt)
        data = (u"Hello there" + chr(0x2034)).encode('utf8')
        ds[0] = data
        out = ds[0]
        self.assertEqual(type(out), bytes)
        self.assertEqual(out, data)

    def test_vlen_bytes_write_ascii_str(self):
        """ Writing an ascii str to ascii vlen dataset is OK
        """
        dt = h5py.string_dtype('ascii')
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt)
        data = "ASCII string"
        ds[0] = data
        out = ds[0]
        self.assertEqual(type(out), bytes)
        self.assertEqual(out, data.encode('ascii'))


class TestCompound(BaseDataset):

    """
        Feature: Compound types correctly round-trip
    """

    def test_rt(self):
        """ Compound types are read back in correct order (issue 236)"""

        dt = np.dtype([ ('weight', np.float64),
                             ('cputime', np.float64),
                             ('walltime', np.float64),
                             ('parents_offset', np.uint32),
                             ('n_parents', np.uint32),
                             ('status', np.uint8),
                             ('endpoint_type', np.uint8), ])

        testdata = np.ndarray((16,), dtype=dt)
        for key in dt.fields:
            testdata[key] = np.random.random((16,)) * 100

        name = make_name()
        self.f[name] = testdata
        outdata = self.f[name][...]
        self.assertTrue(np.all(outdata == testdata))
        self.assertEqual(outdata.dtype, testdata.dtype)

    def test_assign(self):
        dt = np.dtype([ ('weight', (np.float64, 3)),
                         ('endpoint_type', np.uint8), ])

        testdata = np.ndarray((16,), dtype=dt)
        for key in dt.fields:
            testdata[key] = np.random.random(size=testdata[key].shape) * 100

        name = make_name()
        ds = self.f.create_dataset(name, (16,), dtype=dt)
        for key in dt.fields:
            ds[key] = testdata[key]

        outdata = self.f[name][...]

        self.assertTrue(np.all(outdata == testdata))
        self.assertEqual(outdata.dtype, testdata.dtype)

    def test_assign_vlen_field(self):
        """ A single vlen field can be written on its own (issue 1857)"""
        dt = np.dtype([('a_float', np.float64),
                       ('a_string', h5py.string_dtype(encoding='utf-8')),
                       ('a_seq', h5py.vlen_dtype(np.int32)),
                       # dtype.base drops the (2,), so an array valued field
                       # goes down the same path as a plain vlen one
                       ('a_pair', h5py.string_dtype(encoding='utf-8'), (2,))])

        ds = self.f.create_dataset(make_name(), (3,), dtype=dt)
        ds['a_float'] = [1.0, 2.0, 3.0]
        ds['a_string'] = ['one', 'two', 'three']
        ds['a_seq'] = np.array([np.arange(n, dtype=np.int32) for n in (1, 2, 3)],
                               dtype=object)
        ds['a_pair'] = [['a', 'bb'], ['ccc', 'dddd'], ['e', 'ff']]

        outdata = ds[...]
        self.assertArrayEqual(outdata['a_float'], np.array([1.0, 2.0, 3.0]))
        self.assertArrayEqual(outdata['a_string'],
                              np.array([b'one', b'two', b'three'], dtype=object))
        for got, expected in zip(outdata['a_seq'], (1, 2, 3)):
            self.assertArrayEqual(got, np.arange(expected, dtype=np.int32))
        self.assertArrayEqual(outdata['a_pair'],
                              np.array([[b'a', b'bb'], [b'ccc', b'dddd'],
                                        [b'e', b'ff']], dtype=object))

        # A scalar is broadcast over the field, leaving other fields alone
        ds['a_string'] = 'same'
        outdata = ds[...]
        self.assertArrayEqual(outdata['a_string'],
                              np.array([b'same'] * 3, dtype=object))
        self.assertArrayEqual(outdata['a_float'], np.array([1.0, 2.0, 3.0]))

    def test_fields(self):
        dt = np.dtype([
            ('x', np.float64),
            ('y', np.float64),
            ('z', np.float64),
        ])

        testdata = np.ndarray((16,), dtype=dt)
        for key in dt.fields:
            testdata[key] = np.random.random((16,)) * 100

        name = make_name()
        self.f[name] = testdata
        ds = self.f[name]

        # Extract multiple fields
        np.testing.assert_array_equal(
            ds.fields(['x', 'y'])[:], testdata[['x', 'y']]
        )
        # Extract single field
        np.testing.assert_array_equal(
            ds.fields('x')[:], testdata['x']
        )
        # Check __array__() method of fields wrapper
        np.testing.assert_array_equal(
            np.asarray(ds.fields(['x', 'y'])), testdata[['x', 'y']]
        )
        # Check type conversion of __array__() method
        dt_int = np.dtype([('x', np.int32)])
        np.testing.assert_array_equal(
            np.asarray(ds.fields(['x']), dtype=dt_int),
            testdata[['x']].astype(dt_int)
        )

        # Check len() on fields wrapper
        assert len(ds.fields('x')) == 16

    def test_nested_compound_vlen(self):
        dt_inner = np.dtype([('a', h5py.vlen_dtype(np.int32)),
                            ('b', h5py.vlen_dtype(np.int32))])

        dt = np.dtype([('f1', h5py.vlen_dtype(dt_inner)),
                       ('f2', np.int64)])

        inner1 = (np.array(range(1, 3), dtype=np.int32),
                  np.array(range(6, 9), dtype=np.int32))

        inner2 = (np.array(range(10, 14), dtype=np.int32),
                  np.array(range(16, 21), dtype=np.int32))

        data = np.array([(np.array([inner1, inner2], dtype=dt_inner), 2),
                        (np.array([inner1], dtype=dt_inner), 3)],
                        dtype=dt)

        name = make_name()
        self.f[name] = data
        out = self.f[name]

        # Specifying check_alignment=False because vlen fields have 8 bytes of padding
        # because the vlen datatype in hdf5 occupies 16 bytes
        self.assertArrayEqual(out, data, check_alignment=False)


class TestSubarray(BaseDataset):
    def test_write_list(self):
        ds = self.f.create_dataset(make_name(), (1,), dtype="3int8")
        ds[0] = [1, 2, 3]
        np.testing.assert_array_equal(ds[:], [[1, 2, 3]])

        ds[:] = [[4, 5, 6]]
        np.testing.assert_array_equal(ds[:], [[4, 5, 6]])

    def test_write_array(self):
        ds = self.f.create_dataset(make_name(), (1,), dtype="3int8")
        ds[0] = np.array([1, 2, 3])
        np.testing.assert_array_equal(ds[:], [[1, 2, 3]])

        ds[:] = np.array([[4, 5, 6]])
        np.testing.assert_array_equal(ds[:], [[4, 5, 6]])


class TestEnum(BaseDataset):

    """
        Feature: Enum datatype info is preserved, read/write as integer
    """

    EDICT = {'RED': 0, 'GREEN': 1, 'BLUE': 42}

    def test_create(self):
        """ Enum datasets can be created and type correctly round-trips """
        dt = h5py.enum_dtype(self.EDICT, basetype='i')
        ds = self.f.create_dataset(make_name(), (100, 100), dtype=dt)
        dt2 = ds.dtype
        dict2 = h5py.check_enum_dtype(dt2)
        self.assertEqual(dict2, self.EDICT)

    def test_readwrite(self):
        """ Enum datasets can be read/written as integers """
        dt = h5py.enum_dtype(self.EDICT, basetype='i4')
        ds = self.f.create_dataset(make_name(), (100, 100), dtype=dt)
        ds[35, 37] = 42
        ds[1, :] = 1
        self.assertEqual(ds[35, 37], 42)
        self.assertArrayEqual(ds[1, :], np.array((1,) * 100, dtype='i4'))


class TestFloats(BaseDataset):

    """
        Test support for mini and extended-precision floats
    """

    def _exectest(self, dt):
        dset = self.f.create_dataset(make_name(), (100,), dtype=dt)
        self.assertEqual(dset.dtype, dt)
        data = np.ones((100,), dtype=dt)
        dset[...] = data
        self.assertArrayEqual(dset[...], data)

    @ut.skipUnless(hasattr(np, 'float16'), "NumPy float16 support required")
    def test_mini(self):
        """ Mini-floats round trip """
        self._exectest(np.dtype('float16'))

    # TODO: move these tests to test_h5t
    def test_mini_mapping(self):
        """ Test mapping for float16 """
        if hasattr(np, 'float16'):
            self.assertEqual(h5t.IEEE_F16LE.dtype, np.dtype('<f2'))
        else:
            self.assertEqual(h5t.IEEE_F16LE.dtype, np.dtype('<f4'))


class TestTrackTimes(BaseDataset):

    """
        Feature: track_times
    """

    def test_disable_track_times(self):
        """ check that when track_times=False, the time stamp=0 (Jan 1, 1970) """
        ds = self.f.create_dataset(make_name(), (4,), track_times=False, dtype='f4')
        ds_mtime = h5py.h5g.get_objinfo(ds._id).mtime
        self.assertEqual(0, ds_mtime)

    def test_invalid_track_times(self):
        """ check that when give track_times an invalid value """
        with self.assertRaises(TypeError):
            self.f.create_dataset(make_name(), (4,), track_times='null', dtype='f4')


class TestZeroShape(BaseDataset):

    """
        Features of datasets with (0,)-shape axes
    """

    def test_array_conversion(self):
        """ Empty datasets can be converted to NumPy arrays """
        ds = self.f.create_dataset(make_name("x"), 0, maxshape=None, dtype='f4')
        self.assertEqual(ds.shape, np.array(ds).shape)

        ds = self.f.create_dataset(make_name("y"), (0,), maxshape=(None,), dtype='f4')
        self.assertEqual(ds.shape, np.array(ds).shape)

        ds = self.f.create_dataset(make_name("z"), (0, 0), maxshape=(None, None), dtype='f4')
        self.assertEqual(ds.shape, np.array(ds).shape)

    def test_reading(self):
        """ Slicing into empty datasets works correctly """
        dt = [('a', 'f'), ('b', 'i')]
        ds = self.f.create_dataset(make_name(), (0,), dtype=dt, maxshape=(None,))
        arr = np.empty((0,), dtype=dt)

        self.assertEqual(ds[...].shape, arr.shape)
        self.assertEqual(ds[...].dtype, arr.dtype)
        self.assertEqual(ds[()].shape, arr.shape)
        self.assertEqual(ds[()].dtype, arr.dtype)


class TestRegionRefs(BaseDataset):

    """
        Various features of region references
    """

    def setUp(self):
        BaseDataset.setUp(self)
        self.data = np.arange(100 * 100).reshape((100, 100))
        self.dset = self.f.create_dataset('x', data=self.data)
        self.dset[...] = self.data

    def test_create_ref(self):
        """ Region references can be used as slicing arguments """
        slic = np.s_[25:35, 10:100:5]
        ref = self.dset.regionref[slic]
        self.assertArrayEqual(self.dset[ref], self.data[slic])

    def test_empty_region(self):
        ref = self.dset.regionref[:0]
        out = self.dset[ref]
        assert out.size == 0
        # Ideally we should preserve shape (0, 100), but it seems this is lost.

    def test_scalar_dataset(self):
        ds = self.f.create_dataset(make_name(), data=1.0, dtype='f4')
        sid = h5py.h5s.create(h5py.h5s.SCALAR)

        # Deselected
        sid.select_none()
        ref = h5py.h5r.create(ds.id, b'.', h5py.h5r.DATASET_REGION, sid)
        assert ds[ref] == h5py.Empty(np.dtype('f4'))

        # Selected
        sid.select_all()
        ref = h5py.h5r.create(ds.id, b'.', h5py.h5r.DATASET_REGION, sid)
        assert ds[ref] == ds[()]

    def test_ref_shape(self):
        """ Region reference shape and selection shape """
        slic = np.s_[25:35, 10:100:5]
        ref = self.dset.regionref[slic]
        self.assertEqual(self.dset.regionref.shape(ref), self.dset.shape)
        self.assertEqual(self.dset.regionref.selection(ref), (10, 18))


class TestAstype(BaseDataset):
    """.astype() wrapper & context manager
    """
    def test_astype_wrapper(self):
        dset = self.f.create_dataset(make_name(), (100,), dtype='i2')
        dset[...] = np.arange(100)
        arr = dset.astype('f4')[:]
        self.assertArrayEqual(arr, np.arange(100, dtype='f4'))


    def test_astype_wrapper_len(self):
        dset = self.f.create_dataset(make_name(), (100,), dtype='i2')
        dset[...] = np.arange(100)
        self.assertEqual(100, len(dset.astype('f4')))

    def test_astype_wrapper_asarray(self):
        dset = self.f.create_dataset(make_name(), (100,), dtype='i2')
        dset[...] = np.arange(100)
        arr = np.asarray(dset.astype('f4'), dtype='i2')
        self.assertArrayEqual(arr, np.arange(100, dtype='i2'))


class TestScalarCompound(BaseDataset):

    """
        Retrieval of a single field from a scalar compound dataset should
        strip the field info
    """

    def test_scalar_compound(self):

        dt = np.dtype([('a', 'i')])
        dset = self.f.create_dataset(make_name(), (), dtype=dt)
        self.assertEqual(dset['a'].dtype, np.dtype('i'))


def object_array(items, shape=None):
    arr = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        arr[i] = item
    return arr if shape is None else arr.reshape(shape)


def assert_vlen_equal(actual, expected):
    """Compare (nested) object arrays, including the shape at each level"""
    if isinstance(expected, np.ndarray) and expected.dtype.kind == 'O':
        assert actual.dtype.kind == 'O'
        assert actual.shape == expected.shape
        for a, e in zip(actual.flat, expected.flat, strict=True):
            assert_vlen_equal(a, e)
    else:
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


vlen_bases = pytest.mark.parametrize('base', [
    np.dtype('i4'),
    np.dtype('f8'),  # np.dtype('f8') == None is True
    np.dtype([('x', 'i4'), ('y', 'f8')]),
], ids=['i4', 'f8', 'compound'])


@pytest.mark.parametrize('shape, lengths', [
    ((3,), (2, 2, 2)),
    ((3,), (1, 1, 1)),
    ((1,), (2,)),
    ((2,), (0, 0)),
    ((2, 2), (1, 1, 1, 1)),
    ((2, 2), (2, 1, 3, 2)),
])
@vlen_bases
def test_vlen_write_object_array(shape, lengths, base, writable_file):
    data = object_array(
        [np.full(n, i + 1, dtype=base) for i, n in enumerate(lengths)], shape
    )
    dtype = h5py.vlen_dtype(base)
    ds = writable_file.create_dataset(make_name("source"), shape, dtype=dtype)
    ds[...] = data
    assert_vlen_equal(ds[...], data)

    dst = writable_file.create_dataset(make_name("destination"), shape, dtype=dtype)
    dst[...] = ds[...]
    assert_vlen_equal(dst[...], data)


@pytest.mark.parametrize('index', [slice(None), [0, 2], np.array([True, False, True])])
@pytest.mark.parametrize('row_type', [list, tuple])
def test_vlen_write_object_array_conversion(index, row_type, writable_file):
    ds = writable_file.create_dataset(make_name(), (3,), dtype=h5py.vlen_dtype('i4'))
    n = len(ds[index])
    ds[index] = object_array([row_type([i + 0.5, i + 1.5]) for i in range(n)])
    expected = object_array([np.array([i, i + 1], dtype='i4') for i in range(n)])
    assert_vlen_equal(ds[index], expected)


@pytest.mark.parametrize('lengths', [(2, 1), (1, 1), (0, 0)])
def test_vlen_write_object_array_refs(lengths, writable_file):
    f = writable_file
    ds = f.create_dataset(make_name(), (2,), dtype=h5py.vlen_dtype(h5py.ref_dtype))
    ds[...] = object_array([object_array([ds.ref] * n) for n in lengths])
    assert [[f[ref] for ref in row] for row in ds[...]] == [[ds] * n for n in lengths]

    # An array of references is a single element
    ds[0] = object_array([f.ref, ds.ref])
    ds[1] = ds[0]
    assert [[f[ref] for ref in row] for row in ds[...]] == [[f['/'], ds]] * 2


@pytest.mark.parametrize('value, expected', [
    (np.array([1, 2], dtype=object), [1, 2]),
    (object_array([np.array(1), np.array(2)]), [1, 2]),
    (np.array([], dtype=object), []),
])
def test_vlen_write_object_array_single_element(value, expected, writable_file):
    ds = writable_file.create_dataset(make_name(), (2,), dtype=h5py.vlen_dtype('i4'))
    expected = np.array(expected, dtype='i4')
    ds[0] = value
    assert_vlen_equal(ds[0], expected)
    ds[...] = value  # Broadcast
    assert_vlen_equal(ds[...], object_array([expected, expected]))


def test_vlen_write_object_array_compound_records(writable_file):
    base = np.dtype([('x', 'i4'), ('y', 'f8')])
    ds = writable_file.create_dataset(make_name(), (2,), dtype=h5py.vlen_dtype(base))
    ds[...] = object_array([(1, 2.5), (3, 4.5)])
    expected = np.array([(1, 2.5), (3, 4.5)], dtype=base)
    assert_vlen_equal(ds[...], object_array([expected, expected]))


@pytest.mark.parametrize('lengths', [(2, 1), (1, 1), (1, 0, 2), (4,), (0,), (0, 0)])
@vlen_bases
def test_nested_vlen_write_object_array(lengths, base, writable_file):
    # An array of sequences is one element, not one element per sequence
    dtype = h5py.vlen_dtype(h5py.vlen_dtype(base))
    data = object_array([np.full(n, i + 1, dtype=base) for i, n in enumerate(lengths)])

    ds = writable_file.create_dataset(make_name("x"), (4,), dtype=dtype)
    ds[0] = data
    ds[1:2] = data
    ds[2] = ds[0]
    assert_vlen_equal(ds[...], object_array([data, data, data, np.array([], dtype=object)]))

    scalar = writable_file.create_dataset(make_name("scalar"), (), dtype=dtype)
    scalar[()] = data
    assert_vlen_equal(scalar[()], data)


def test_nested_vlen_write_object_array_refs(writable_file):
    f = writable_file
    dtype = h5py.vlen_dtype(h5py.vlen_dtype(h5py.ref_dtype))
    ds = f.create_dataset(make_name(), (2,), dtype=dtype)
    ds[0] = object_array([object_array([ds.ref] * n) for n in (2, 1, 0)])
    ds[1] = ds[0]
    for element in ds[...]:
        assert [[f[ref] for ref in x] for x in element] == [[ds, ds], [ds], []]


class TestVlen(BaseDataset):
    def test_int(self):
        dt = h5py.vlen_dtype(int)
        ds = self.f.create_dataset(make_name(), (4,), dtype=dt)
        ds[0] = np.arange(3)
        ds[1] = np.arange(0)
        ds[2] = [1, 2, 3]
        ds[3] = np.arange(1)
        self.assertArrayEqual(ds[0], np.arange(3))
        self.assertArrayEqual(ds[1], np.arange(0))
        self.assertArrayEqual(ds[2], np.array([1, 2, 3]))
        self.assertArrayEqual(ds[1], np.arange(0))
        ds[0:2] = np.array([np.arange(5), np.arange(4)], dtype=object)
        self.assertArrayEqual(ds[0], np.arange(5))
        self.assertArrayEqual(ds[1], np.arange(4))
        ds[0:2] = np.array([np.arange(3), np.arange(3)])
        self.assertArrayEqual(ds[0], np.arange(3))
        self.assertArrayEqual(ds[1], np.arange(3))

    def test_reuse_from_other(self):
        dt = h5py.vlen_dtype(int)
        ds = self.f.create_dataset(make_name("x"), (1,), dtype=dt)
        self.f.create_dataset(make_name("y"), (1,), ds[()].dtype)

    def test_reuse_struct_from_other(self):
        dt = [('a', int), ('b', h5py.vlen_dtype(int))]

        fname = self.mktemp()
        with h5py.File(fname, 'w') as f:
            f.create_dataset("x", (1,), dtype=dt)

        with h5py.File(fname, 'a') as f:
            f.create_dataset("y", (1,), f["x"]['b'][()].dtype)

    def test_convert(self):
        dt = h5py.vlen_dtype(int)
        ds = self.f.create_dataset(make_name(), (3,), dtype=dt)
        ds[0] = np.array([1.4, 1.2])
        ds[1] = np.array([1.2])
        ds[2] = [1.2, 2, 3]
        self.assertArrayEqual(ds[0], np.array([1, 1]))
        self.assertArrayEqual(ds[1], np.array([1]))
        self.assertArrayEqual(ds[2], np.array([1, 2, 3]))
        ds[0:2] = np.array([[0.1, 1.1, 2.1, 3.1, 4], np.arange(4)], dtype=object)
        self.assertArrayEqual(ds[0], np.arange(5))
        self.assertArrayEqual(ds[1], np.arange(4))
        ds[0:2] = np.array([np.array([0.1, 1.2, 2.2]),
                            np.array([0.2, 1.2, 2.2])])
        self.assertArrayEqual(ds[0], np.arange(3))
        self.assertArrayEqual(ds[1], np.arange(3))

    def test_multidim(self):
        dt = h5py.vlen_dtype(int)
        ds = self.f.create_dataset(make_name(), (2, 2), dtype=dt)
        ds[0, 0] = np.arange(1)
        ds[:, :] = np.array([[np.arange(3), np.arange(2)],
                            [np.arange(1), np.arange(2)]], dtype=object)
        ds[:, :] = np.array([[np.arange(2), np.arange(2)],
                             [np.arange(2), np.arange(2)]])

    def test_reject_mismatched_elements(self):
        # Elements that don't match the 1D array the converter allocates for
        # used to be copied past the end of that buffer.
        dt = h5py.vlen_dtype('int8')
        ds = self.f.create_dataset(make_name(), (2,), dtype=dt)
        data = np.empty(2, dtype=object)
        data[0] = np.zeros(2, dtype='int8')

        data[1] = np.ones((3, 4096), dtype='int8')
        with self.assertRaisesRegex(TypeError, "dtype int8, got 2D int8"):
            ds[:] = data

        cases = [
            (np.ones(4096, dtype='float64'), "dtype int8, got 1D float64"),
            (np.array(5, dtype='int8'), "dtype int8, got 0D int8"),
            ([1, 2, 3], "dtype int8, got list"),
            # What np.empty(n, dtype=object) holds before assignment
            (None, "dtype int8, got NoneType"),
        ]
        for elem, msg in cases:
            data[1] = elem
            with self.assertRaisesRegex(TypeError, msg):
                ds.id.write(h5py.h5s.ALL, h5py.h5s.ALL, data)

    def _help_float_testing(self, np_dt):
        """
        Helper for testing various vlen numpy data types.
        :param np_dt: Numpy datatype to test
        """
        dt = h5py.vlen_dtype(np_dt)
        ds = self.f.create_dataset(make_name(), (5,), dtype=dt)

        # Create some arrays, and assign them to the dataset
        array_0 = np.array([1., 2., 30.], dtype=np_dt)
        array_1 = np.array([100.3, 200.4, 98.1, -10.5, -300.0], dtype=np_dt)

        # Test that a numpy array of different type gets cast correctly
        array_2 = np.array([1, 2, 8], dtype=np.dtype('int32'))
        casted_array_2 = array_2.astype(np_dt)

        # Test that we can set a list of floats.
        list_3 = [1., 2., 900., 0., -0.5]
        list_array_3 = np.array(list_3, dtype=np_dt)

        # Test that a list of integers gets casted correctly
        list_4 = [-1, -100, 0, 1, 9999, 70]
        list_array_4 = np.array(list_4, dtype=np_dt)

        ds[0] = array_0
        ds[1] = array_1
        ds[2] = array_2
        ds[3] = list_3
        ds[4] = list_4

        self.assertArrayEqual(array_0, ds[0])
        self.assertArrayEqual(array_1, ds[1])
        self.assertArrayEqual(casted_array_2, ds[2])
        self.assertArrayEqual(list_array_3, ds[3])
        self.assertArrayEqual(list_array_4, ds[4])

        # Test that we can reassign arrays in the dataset
        list_array_3 = np.array([0.3, 2.2], dtype=np_dt)

        ds[0] = list_array_3[:]

        self.assertArrayEqual(list_array_3, ds[0])

        # Make sure we can close the file.
        self.f.flush()
        if is_main_thread():
            self.f.close()

    def test_numpy_float16(self):
        np_dt = np.dtype('float16')
        self._help_float_testing(np_dt)

    def test_numpy_float32(self):
        np_dt = np.dtype('float32')
        self._help_float_testing(np_dt)

    def test_numpy_float64_from_dtype(self):
        np_dt = np.dtype('float64')
        self._help_float_testing(np_dt)

    def test_numpy_float64_2(self):
        np_dt = np.float64
        self._help_float_testing(np_dt)

    def test_non_contiguous_arrays_bool(self):
        """Test that non-contiguous arrays are stored correctly"""
        name = make_name()
        self.f.create_dataset(name, (10,), dtype=h5py.vlen_dtype('bool'))
        ds = self.f[name]
        x = np.array([True, False, True, True, False, False, False])
        ds[0] = x[::2]

        assert all(ds[0] == x[::2]), f"{ds[0]} != {x[::2]}"

    def test_non_contiguous_arrays_int(self):
        name = make_name()
        self.f.create_dataset(name, (10,), dtype=h5py.vlen_dtype('int8'))
        ds = self.f[name]
        y = np.array([2, 4, 1, 5, -1, 3, 7])
        ds[0] = y[::2]

        assert all(ds[0] == y[::2]), f"{ds[0]} != {y[::2]}"

    def test_asstr_array_dtype(self):
        dt = h5py.string_dtype(encoding='ascii')
        fill_value = b'bar'
        ds = self.f.create_dataset(make_name(), (100,), dtype=dt, fillvalue=fill_value)
        with pytest.raises(ValueError):
            np.array(ds.asstr(), dtype=int)


class TestLowOpen(BaseDataset):

    def test_get_access_list(self):
        """ Test H5Dget_access_plist """
        ds = self.f.create_dataset(make_name(), (4,), dtype='f4')
        p_list = ds.id.get_access_plist()

    def test_dapl(self):
        """ Test the dapl keyword to h5d.open """
        name = make_name()
        dapl = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
        dset = self.f.create_dataset(name, (100,), dtype='f4')
        del dset
        dsid = h5py.h5d.open(self.f.id, name.encode('utf-8'), dapl)
        self.assertIsInstance(dsid, h5py.h5d.DatasetID)


def test_get_chunk_details():
    from io import BytesIO
    buf = BytesIO()
    name = make_name()
    with h5py.File(buf, 'w') as fout:
        fout.create_dataset(name, shape=(100, 100), chunks=(10, 10), dtype='i4')
        fout[name][:] = 1

    buf.seek(0)
    with h5py.File(buf, 'r') as fin:
        ds = fin[name].id

        assert ds.get_num_chunks() == 100
        for j in range(100):
            offset = tuple(np.array(np.unravel_index(j, (10, 10))) * 10)

            si = ds.get_chunk_info(j)
            assert si.chunk_offset == offset
            assert si.filter_mask == 0
            assert si.byte_offset is not None
            assert si.size > 0

        si = ds.get_chunk_info_by_coord((0, 0))
        assert si.chunk_offset == (0, 0)
        assert si.filter_mask == 0
        assert si.byte_offset is not None
        assert si.size > 0


@ut.skipUnless(h5py.version.hdf5_version_tuple >= (1, 12, 3) or
               (h5py.version.hdf5_version_tuple >= (1, 10, 10) and h5py.version.hdf5_version_tuple < (1, 10, 99)),
               "chunk iteration requires  HDF5 1.10.10 and later 1.10, or 1.12.3 and later")
def test_chunk_iter():
    """H5Dchunk_iter() for chunk information"""
    from io import BytesIO
    buf = BytesIO()
    name = make_name()
    with h5py.File(buf, 'w') as f:
        f.create_dataset(name, shape=(100, 100), chunks=(10, 10), dtype='i4')
        f[name][:] = 1

    buf.seek(0)
    with h5py.File(buf, 'r') as f:
        dsid = f[name].id

        num_chunks = dsid.get_num_chunks()
        assert num_chunks == 100
        ci = {}
        for j in range(num_chunks):
            si = dsid.get_chunk_info(j)
            ci[si.chunk_offset] = si

        def callback(chunk_info):
            known = ci[chunk_info.chunk_offset]
            assert chunk_info.chunk_offset == known.chunk_offset
            assert chunk_info.filter_mask == known.filter_mask
            assert chunk_info.byte_offset == known.byte_offset
            assert chunk_info.size == known.size

        dsid.chunk_iter(callback)


def test_empty_shape(writable_file):
    ds = writable_file.create_dataset(make_name(), dtype='int32')
    assert ds.shape is None
    assert ds.maxshape is None


def test_zero_storage_size():
    # https://github.com/h5py/h5py/issues/1475
    from io import BytesIO
    buf = BytesIO()
    with h5py.File(buf, 'w') as fout:
        fout.create_dataset('empty', dtype='uint8')

    buf.seek(0)
    with h5py.File(buf, 'r') as fin:
        assert fin['empty'].chunks is None
        assert fin['empty'].id.get_offset() is None
        assert fin['empty'].id.get_storage_size() == 0


def test_python_int_uint64(writable_file):
    # https://github.com/h5py/h5py/issues/1547
    data = [np.iinfo(np.int64).max, np.iinfo(np.int64).max + 1]

    # Check creating a new dataset
    ds = writable_file.create_dataset(make_name(), data=data, dtype=np.uint64)
    assert ds.dtype == np.dtype(np.uint64)
    np.testing.assert_array_equal(ds[:], np.array(data, dtype=np.uint64))

    # Check writing to an existing dataset
    ds[:] = data
    np.testing.assert_array_equal(ds[:], np.array(data, dtype=np.uint64))


def test_setitem_fancy_indexing(writable_file):
    # https://github.com/h5py/h5py/issues/1593
    arr = writable_file.create_dataset(make_name(), (5, 1000, 2), dtype=np.uint8)
    block = np.random.randint(255, size=(5, 3, 2))
    arr[:, [0, 2, 4], ...] = block


def test_vlen_spacepad():
    with File(get_data_file_path("vlen_string_dset.h5")) as f:
        assert f["DS1"][0] == b"Parting"


def test_vlen_nullterm():
    with File(get_data_file_path("vlen_string_dset_utc.h5")) as f:
        assert f["ds1"][0] == b"2009-12-20T10:16:18.662409Z"


def test_allow_unknown_filter(writable_file):
    # apparently 256-511 are reserved for testing purposes
    fake_filter_id = 256
    ds = writable_file.create_dataset(
        make_name(), shape=(10, 10), dtype=np.uint8, compression=fake_filter_id,
        allow_unknown_filter=True
    )
    assert str(fake_filter_id) in ds._filters
    assert ds.compression == 'unknown'


def test_dset_chunk_cache():
    """Chunk cache configuration for individual datasets."""
    from io import BytesIO
    buf = BytesIO()
    name = make_name()

    with h5py.File(buf, 'w') as fout:
        ds = fout.create_dataset(
            name, shape=(10, 20), chunks=(5, 4), dtype='i4',
            rdcc_nbytes=2 * 1024 * 1024, rdcc_w0=0.2, rdcc_nslots=997)
        ds_chunk_cache = ds.id.get_access_plist().get_chunk_cache()
        assert fout.id.get_access_plist().get_cache()[1:] != ds_chunk_cache
        assert ds_chunk_cache == (997, 2 * 1024 * 1024, 0.2)

    buf.seek(0)
    with h5py.File(buf, 'r') as fin:
        ds = fin.require_dataset(
            name, shape=(10, 20), dtype='i4',
            rdcc_nbytes=3 * 1024 * 1024, rdcc_w0=0.67, rdcc_nslots=709)
        ds_chunk_cache = ds.id.get_access_plist().get_chunk_cache()
        assert fin.id.get_access_plist().get_cache()[1:] != ds_chunk_cache
        assert ds_chunk_cache == (709, 3 * 1024 * 1024, 0.67)


@pytest.mark.parametrize('method', ['create', 'require_new', 'require_existing'])
@pytest.mark.parametrize('cache_options', [
    pytest.param({'rdcc_w0': 0}, id='zero_preemption'),
    pytest.param({'rdcc_nbytes': 0}, id='zero_bytes'),
    pytest.param({'rdcc_nslots': 0}, id='zero_slots'),
    pytest.param({'rdcc_w0': 0.25}, id='positive_preemption'),
    pytest.param({'rdcc_nbytes': 2048, 'rdcc_w0': 0}, id='mixed_values'),
    pytest.param({'rdcc_nbytes': None, 'rdcc_nslots': None,
                  'rdcc_w0': None}, id='explicit_none'),
    pytest.param({}, id='defaults'),
])
def test_dset_chunk_cache_zero_values(tmp_path, method, cache_options, request):
    path = tmp_path / 'cache.h5'
    shape = (10, 20)
    if method == 'require_existing':
        with h5py.File(path, 'w') as f:
            f.create_dataset('data', shape=shape, chunks=(5, 4), dtype='i4')

    with h5py.File(path, 'a', rdcc_nbytes=1048576,
                   rdcc_nslots=521, rdcc_w0=0.75) as f:
        if method == 'create':
            ds = f.create_dataset('data', shape=shape, chunks=(5, 4),
                                  dtype='i4', **cache_options)
        else:
            ds = f.require_dataset('data', shape=shape, chunks=(5, 4),
                                   dtype='i4', **cache_options)

        cache = ds.id.get_access_plist().get_chunk_cache()
        supplied_options = {k: v for k, v in cache_options.items() if v is not None}
        if not supplied_options:
            assert cache == f.id.get_access_plist().get_cache()[1:]
        for index, option in enumerate(('rdcc_nslots', 'rdcc_nbytes', 'rdcc_w0')):
            if option in supplied_options:
                assert cache[index] == supplied_options[option]

        data = np.arange(200, dtype='i4').reshape(shape)
        ds[:] = data
        np.testing.assert_array_equal(ds[:], data)

        # HDF5 normalizes both sizes to zero when the cache is disabled.
        if (cache_options.get('rdcc_nbytes') == 0
                or cache_options.get('rdcc_nslots') == 0):
            return

        # Keep the explicit-option and data checks above outside this xfail.
        # https://github.com/h5py/h5py/pull/2986#issuecomment-6351674253
        file_cache = f.id.get_access_plist().get_cache()[1:]
        library_cache = h5py.h5p.create(h5py.h5p.DATASET_ACCESS).get_chunk_cache()
        if supplied_options and any(
            option not in supplied_options
            and file_cache[index] != library_cache[index]
            for index, option in enumerate(('rdcc_nslots', 'rdcc_nbytes', 'rdcc_w0'))
        ):
            request.applymarker(pytest.mark.xfail(
                reason='Unspecified chunk cache options use HDF5 defaults',
                strict=True,
                raises=AssertionError,
            ))
        for index, option in enumerate(('rdcc_nslots', 'rdcc_nbytes', 'rdcc_w0')):
            if option in supplied_options:
                assert cache[index] == supplied_options[option]
            else:
                assert cache[index] == file_cache[index]


@pytest.mark.parametrize('method', ['create', 'require_new', 'require_existing'])
@pytest.mark.parametrize('prefix_name', ['efile_prefix', 'virtual_prefix'])
@pytest.mark.parametrize('prefix', ['', b'', None])
def test_dset_empty_prefix(tmp_path, method, prefix_name, prefix):
    path = tmp_path / 'prefix.h5'
    if method == 'require_existing':
        with h5py.File(path, 'w') as f:
            f.create_dataset('data', shape=(4,), dtype='i4')

    with h5py.File(path, 'a') as f:
        options = {prefix_name: prefix}
        if method == 'create':
            ds = f.create_dataset('data', shape=(4,), dtype='i4', **options)
        else:
            ds = f.require_dataset('data', shape=(4,), dtype='i4', **options)

        dapl = ds.id.get_access_plist()
        assert getattr(dapl, 'get_' + prefix_name)() == b''
        data = np.arange(4, dtype='i4')
        ds[:] = data
        np.testing.assert_array_equal(ds[:], data)


class TestCommutative(BaseDataset):
    """
    Test the symmetry of operators, at least with the numpy types.
    Issue: https://github.com/h5py/h5py/issues/1947
    """
    def test_numpy_commutative(self,):
        """
        Create a h5py dataset, extract one element convert to numpy
        Check that it returns symmetric response to == and !=
        """
        shape = (100,1)
        dset = self.f.create_dataset(make_name(), shape, dtype=float,
                                     data=np.random.rand(*shape))

        # grab a value from the elements, ie dset[0, 0]
        # check that mask arrays are commutative wrt ==, !=
        val = np.float64(dset[0, 0])

        assert np.all((val == dset) == (dset == val))
        assert np.all((val != dset) == (dset != val))

        # generate sample not in the dset, ie max(dset)+delta
        # check that mask arrays are commutative wrt ==, !=
        delta = 0.001
        nval = np.nanmax(dset)+delta

        assert np.all((nval == dset) == (dset == nval))
        assert np.all((nval != dset) == (dset != nval))

    def test_basetype_commutative(self,):
        """
        Create a h5py dataset and check basetype compatibility.
        Check that operation is symmetric, even if it is potentially
        not meaningful.
        """
        shape = (100,1)
        dset = self.f.create_dataset(make_name(), shape, dtype=float,
                                     data=np.random.rand(*shape))

        # generate float type, sample float(0.)
        # check that operation is symmetric (but potentially meaningless)
        val = float(0.)
        assert (val == dset) == (dset == val)
        assert (val != dset) == (dset != val)

class TestVirtualPrefix(BaseDataset):
    """
    Test setting virtual prefix
    """
    def test_virtual_prefix_create(self):
        shape = (100,1)
        virtual_prefix = "/path/to/virtual"
        dset = self.f.create_dataset(make_name(), shape, dtype=float,
                                     data=np.random.rand(*shape),
                                     virtual_prefix = virtual_prefix)

        virtual_prefix_readback = pathlib.Path(dset.id.get_access_plist().get_virtual_prefix().decode()).as_posix()
        assert virtual_prefix_readback == virtual_prefix

    def test_virtual_prefix_require(self):
        virtual_prefix = "/path/to/virtual"
        dset = self.f.require_dataset(make_name(), (10, 3), 'f', virtual_prefix = virtual_prefix)
        virtual_prefix_readback = pathlib.Path(dset.id.get_access_plist().get_virtual_prefix().decode()).as_posix()
        self.assertEqual(virtual_prefix, virtual_prefix_readback)
        self.assertIsInstance(dset, Dataset)
        self.assertEqual(dset.shape, (10, 3))


def ds_str(file, shape=(10, )):
    dt = h5py.string_dtype(encoding='ascii')
    fill_value = b'fill'
    return file.create_dataset(make_name(), shape, dtype=dt, fillvalue=fill_value)


def ds_fields(file, shape=(10, )):
    dt = np.dtype([
        ('foo', h5py.string_dtype(encoding='ascii')),
        ('bar', np.float64),
    ])
    fill_value = np.asarray(('fill', 0.0), dtype=dt)
    name = make_name()
    file[name] = np.broadcast_to(fill_value, shape)
    return file[name]


view_getters = pytest.mark.parametrize(
    "view_getter,make_ds",
    [
        (lambda ds: ds, ds_str),
        (lambda ds: ds.astype(dtype=object), ds_str),
        (lambda ds: ds.asstr(), ds_str),
        (lambda ds: ds.fields("foo"), ds_fields),
    ],
    ids=["ds", "astype", "asstr", "fields"],
)


COPY_IF_NEEDED = False if NUMPY_RELEASE_VERSION < (2, 0) else None

@pytest.mark.parametrize("copy", [True, COPY_IF_NEEDED])
@view_getters
def test_array_copy(view_getter, make_ds, copy, writable_file):
    ds = make_ds(writable_file)
    view = view_getter(ds)
    np.array(view, copy=copy)


@pytest.mark.skipif(
    NUMPY_RELEASE_VERSION < (2, 0),
    reason="forbidding copies requires numpy 2",
)
@view_getters
def test_array_copy_false(view_getter, make_ds, writable_file):
    ds = make_ds(writable_file)
    view = view_getter(ds)
    with pytest.raises(ValueError, match="memory allocation cannot be avoided"):
        np.array(view, copy=False)


@view_getters
def test_array_dtype(view_getter, make_ds, writable_file):
    ds = make_ds(writable_file)
    view = view_getter(ds)
    assert np.array(view, dtype='|S10').dtype == np.dtype('|S10')


@view_getters
def test_array_scalar(view_getter, make_ds, writable_file):
    ds = make_ds(writable_file, shape=())
    view = view_getter(ds)
    assert isinstance(view[()], (bytes, str))
    assert np.array(view).shape == ()


@view_getters
def test_array_nd(view_getter, make_ds, writable_file):
    ds = make_ds(writable_file, shape=(5, 6))
    view = view_getter(ds)
    assert np.array(view).shape == (5, 6)


@view_getters
def test_view_properties(view_getter, make_ds, writable_file):
    ds = make_ds(writable_file, shape=(5, 6))
    view = view_getter(ds)
    assert view.dtype == np.dtype(object)
    assert view.ndim == 2
    assert view.shape == (5, 6)
    assert view.size == 30
    assert len(view) == 5


@pytest.mark.thread_unsafe(reason="spawns thread pool itself")
def test_concurrent_dataset_creation(writable_file):
    N_THREADS = 25
    N_DATASETS_PER_THREAD = 5
    # Defines a thread barrier that will be spawned before parallel execution
    # this increases the probability of concurrent access clashes.
    barrier = threading.Barrier(N_THREADS)

    def closure(ithread):
        # Ensure that all threads reach this point before concurrent execution.
        barrier.wait()
        for j in range(N_DATASETS_PER_THREAD):
            writable_file.create_dataset(f'concurrent_{ithread:02d}_{j:02d}', (1000,), dtype='i4')

    with ThreadPoolExecutor(max_workers=N_THREADS) as executor:
        futures = [executor.submit(closure, ithread) for ithread in range(N_THREADS)]

    [f.result() for f in futures]
    expected = set(f'concurrent_{i:02d}_{j:02d}' for i in range(N_THREADS) for j in range(N_DATASETS_PER_THREAD))
    assert set(writable_file) == expected


def test_filter_properties(writable_file):
    name = make_name()
    ds = writable_file.create_dataset(
        name, shape=1000, dtype=np.float32,
        fletcher32=True, shuffle=True, compression='lzf'
    )
    assert ds.filter_ids == (
        h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_LZF, h5py.h5z.FILTER_FLETCHER32
    )
    assert ds.filter_names == ('shuffle', 'lzf', 'fletcher32')


def test_store_refs(writable_file):
    ds1 = writable_file.create_dataset(make_name("foo"), data=np.arange(12))
    refs_ds = writable_file.create_dataset(make_name("refs"), data=[writable_file.ref, ds1.ref])
    assert isinstance(refs_ds[0], h5py.Reference)
    assert writable_file[refs_ds[0]] == writable_file
    assert isinstance(refs_ds[1], h5py.Reference)
    assert writable_file[refs_ds[1]] == ds1

    # Single reference
    ref_scalar_ds = writable_file.create_dataset(make_name("ref_scalar"), data=ds1.ref)
    assert isinstance(ref_scalar_ds[()], h5py.h5r.Reference)
    assert writable_file[ref_scalar_ds[()]] == ds1


def test_store_regionrefs(writable_file):
    ds1 = writable_file.create_dataset(make_name("foo"), data=np.arange(12))
    regionrefs_ds = writable_file.create_dataset(make_name("regrefs"), data=[
        ds1.regionref[:-1], ds1.regionref[1:]
    ])
    assert isinstance(regionrefs_ds[0], h5py.RegionReference)
    np.testing.assert_array_equal(ds1[regionrefs_ds[0]], np.arange(11))
    np.testing.assert_array_equal(ds1[regionrefs_ds[1]], np.arange(1, 12))

    refs_ds = writable_file.create_dataset(make_name("refs"), shape=(1,), dtype=h5py.ref_dtype)
    with pytest.raises(TypeError, match="convert"):
        refs_ds[0] = ds1.regionref[:6]


@pytest.mark.parametrize('ref_dtype,make_ref', [
    (h5py.ref_dtype, lambda ds: ds.ref),
    (h5py.regionref_dtype, lambda ds: ds.regionref[:6]),
], ids=['object', 'region'])
def test_store_vlen_refs(ref_dtype, make_ref, writable_file):
    """ A variable-length sequence of references round-trips

    Converting region references needs a background buffer, and that buffer
    used to be allocated without being zeroed.  Reading one back released
    whatever pointer happened to be in it, which segfaulted on every platform
    whose allocator does not hand back zeroed memory.
    """
    ds1 = writable_file.create_dataset(make_name("foo"), data=np.arange(12))
    ref = make_ref(ds1)

    vlen_ds = writable_file.create_dataset(make_name("vlen_refs"), (2,),
                                           dtype=h5py.vlen_dtype(ref_dtype))
    vlen_ds[0] = np.array([ref, ref], dtype=object)

    stored = vlen_ds[0]
    assert len(stored) == 2
    for r in stored:
        assert writable_file[r] == ds1


@pytest.mark.parametrize("alloc_time,alloc_const", [
    # Default -> late for contiguous datasets
    ("default", h5d.ALLOC_TIME_LATE),
    ("early", h5d.ALLOC_TIME_EARLY),
    ("incr", h5d.ALLOC_TIME_INCR),
    ("late", h5d.ALLOC_TIME_LATE),
])
def test_alloc_time(writable_file, alloc_time, alloc_const):
    ds = writable_file.create_dataset(
        make_name(), shape=(5,), dtype='i4', alloc_time=alloc_time
    )
    dcpl = ds.id.get_create_plist()
    assert dcpl.get_alloc_time() == alloc_const
