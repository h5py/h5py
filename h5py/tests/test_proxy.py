from contextlib import closing
import ctypes

import h5py
import numpy as np
import pytest


def _datatype_id_counter():
    """Return a function counting open HDF5 datatype identifiers."""
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            paths = [line.split()[-1] for line in maps if "libhdf5" in line]
        func = ctypes.CDLL(
            next(p for p in paths if ".so" in p and "_hl" not in p)
        ).H5I_nmembers
    except (OSError, AttributeError, StopIteration):
        pytest.skip("HDF5 H5I_nmembers symbol is not available")
    func.argtypes = [ctypes.c_int]
    func.restype = ctypes.c_int64
    return lambda: func(h5py.h5i.DATATYPE)


def test_make_reduced_type_disjoint_fields_closes_handles(tmp_path):
    """A failed H5Tcreate in make_reduced_type must not leak rawdstype (issue 2916)."""
    path = tmp_path / "disjoint_fields.h5"
    with h5py.File(path, "w") as h5file:
        dset = h5file.create_dataset(
            "data", data=np.zeros(2, dtype=[("field_a", "<i4")])
        )
        data = np.zeros(2, dtype=[("field_b", "<i4")])
        count_ids = _datatype_id_counter()
        with (
            closing(h5py.h5t.py_create(data.dtype)) as mtype,
            closing(h5py.h5s.create_simple(data.shape)) as mspace,
            closing(dset.id.get_space()) as fspace,
        ):
            before = count_ids()
            with pytest.raises((ValueError, OSError)):
                dset.id.write(mspace, fspace, data, mtype=mtype)
            assert count_ids() == before


def test_make_reduced_type_insert_failure_closes_handles(tmp_path):
    """A failed H5Tinsert must not leak datatype identifiers (issue 2916)."""
    first, second = b"duplicate_member_one", b"duplicate_member_two"
    dtype = np.dtype([(first.decode(), "<i4"), (second.decode(), "<i4")])
    path = tmp_path / "duplicate_members.h5"
    with h5py.File(path, "w") as h5file:
        h5file.create_dataset("data", data=np.zeros(2, dtype=dtype))
    raw = path.read_bytes()
    assert raw.count(first) == raw.count(second) == 1
    path.write_bytes(raw.replace(second, first))

    data = np.zeros(2, dtype=[(first.decode(), "<i4")])
    count_ids = _datatype_id_counter()
    with h5py.File(path, "r") as h5file:
        try:
            dset = h5file["data"]
        except KeyError as exc:
            if "duplicated compound field name" in str(exc):
                pytest.skip("HDF5 rejects duplicate compound field names on open")
            raise
        with closing(dset.id.get_type()) as disk_type:
            names = [
                disk_type.get_member_name(i) for i in range(disk_type.get_nmembers())
            ]
        assert names == [first, first]
        with (
            closing(h5py.h5t.py_create(data.dtype)) as mtype,
            closing(h5py.h5s.create_simple(data.shape)) as mspace,
            closing(dset.id.get_space()) as fspace,
        ):
            before = count_ids()
            with pytest.raises((ValueError, OSError)):
                dset.id.write(mspace, fspace, data, mtype=mtype)
            assert count_ids() == before
