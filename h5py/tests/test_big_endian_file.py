
import numpy as np
import pytest
from h5py import File, enum_dtype, vlen_dtype
from .common import TestCase, make_name
from .data_files import get_data_file_path


def test_vlen_big_endian():
    with File(get_data_file_path("vlen_string_s390x.h5")) as f:
        assert f.attrs["created_on_s390x"] == 1

        dset = f["DSvariable"]
        assert dset[0] == b"Parting"
        assert dset[1] == b"is such"
        assert dset[2] == b"sweet"
        assert dset[3] == b"sorrow..."

        dset = f["DSLEfloat"]
        assert dset[0] == 3.14
        assert dset[1] == 1.61
        assert dset[2] == 2.71
        assert dset[3] == 2.41
        assert dset[4] == 1.2
        assert dset.dtype == "<f8"

        # Same float values with big endianness
        assert f["DSBEfloat"][0] == 3.14
        assert f["DSBEfloat"].dtype == ">f8"

        assert f["DSLEint"][0] == 1
        assert f["DSLEint"].dtype == "<u8"

        # Same int values with big endianness
        assert f["DSBEint"][0] == 1
        assert f["DSBEint"].dtype == ">i8"


@pytest.mark.parametrize("byteorder", ["<", ">"])
@pytest.mark.parametrize("kind", ["i2", "u4", "i8", "f2", "f4", "f8", "c8"])
def test_vlen_numeric_byteorder(byteorder, kind, writable_file):
    """ Elements of vlen data keep the byte order they are stored with """
    dt = np.dtype(byteorder + kind)
    data = [np.array([1, 2, 3], dtype=dt), np.array([], dtype=dt),
            np.array([4, 5], dtype=dt)]

    dset = writable_file.create_dataset(make_name(), (3,), dtype=vlen_dtype(dt))
    for i, arr in enumerate(data):
        dset[i] = arr

    for got, expected in zip(dset[:], data):
        assert got.dtype == dt
        np.testing.assert_array_equal(got, expected)
        # The array must own its data, not be a view with OWNDATA forced on
        assert got.base is None
        assert got.flags.owndata and got.flags.writeable

    # Copy to a dataset with the opposite byte order
    copy = writable_file.create_dataset(
        make_name("copy"), (3,), dtype=vlen_dtype(dt.newbyteorder()))
    copy[:] = dset[:]
    for got, expected in zip(copy[:], data):
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("byteorder", ["<", ">"])
def test_vlen_byteorder_other_reads(byteorder, writable_file):
    """ Attributes, fill values, compound fields, enums and nested vlens """
    dt = np.dtype(byteorder + "i4")
    vlen = vlen_dtype(dt)
    data = np.array([1, 2, 3], dtype=dt)

    inner = np.empty(1, dtype=vlen)
    inner[0] = data

    writable_file.attrs[make_name("attr")] = inner
    np.testing.assert_array_equal(writable_file.attrs[make_name("attr")][0], data)

    dset = writable_file.create_dataset(
        make_name("fill"), (1,), dtype=vlen, fillvalue=data)
    np.testing.assert_array_equal(dset.fillvalue, data)
    np.testing.assert_array_equal(dset[0], data)

    dset = writable_file.create_dataset(
        make_name("compound"), (1,), dtype=[("x", "i4"), ("v", vlen)])
    dset[0] = (7, data)
    np.testing.assert_array_equal(dset["v"][0], data)
    np.testing.assert_array_equal(dset[0]["v"], data)

    dset = writable_file.create_dataset(
        make_name("enum"), (1,), dtype=vlen_dtype(enum_dtype({"A": 1}, dt)))
    dset[0] = data
    np.testing.assert_array_equal(dset[0], data)

    dset = writable_file.create_dataset(
        make_name("nested"), (1,), dtype=vlen_dtype(vlen))
    dset[0] = inner
    np.testing.assert_array_equal(dset[0][0], data)


class TestEndianess(TestCase):
    def test_simple_int_be(self):
        name = make_name()
        fname = self.mktemp()

        arr = np.ndarray(shape=(1,), dtype=">i4", buffer=bytearray([0, 1, 3, 2]))
        be_number = 0 * 256 ** 3 + 1 * 256 ** 2 + 3 * 256 ** 1 + 2 * 256 ** 0

        with File(fname, mode="w") as f:
            f.create_dataset(name, data=arr)

        with File(fname, mode="r") as f:
            assert f[name][()][0] == be_number
