# This file is part of h5py, a Python interface to the HDF5 library.
#
# http://www.h5py.org
#
# Copyright 2008-2013 Andrew Collette and contributors
#
# License:  Standard 3-clause BSD; see "license.txt" for full license terms
#           and contributor agreement.

"""
    Tests the h5py.File object.
"""

import gc
import threading

import pytest

import h5py
from .common import make_name


def _access_not_existing_object(filename):
    """Create a file and access not existing key"""
    with h5py.File(filename, 'w') as newfile:
        try:
            doesnt_exist = newfile['doesnt_exist'].value
        except KeyError:
            pass


@pytest.mark.thread_unsafe(reason="Changes global state")
def test_unsilence_errors(tmp_path, capfd):
    """Check that HDF5 errors can be muted/unmuted from h5py"""
    filename = tmp_path / 'test.h5'

    # Unmute HDF5 errors
    try:
        h5py._errors.unsilence_errors()

        _access_not_existing_object(filename)
        captured = capfd.readouterr()
        assert captured.err != ''
        assert captured.out == ''

    # Mute HDF5 errors
    finally:
        h5py._errors.silence_errors()

    _access_not_existing_object(filename)
    captured = capfd.readouterr()
    assert captured.err == ''
    assert captured.out == ''


def test_thread_hdf5_silence_error_membership(tmp_path, capfd):
    """Verify the error printing is squashed in all threads.

    No console messages should be shown from membership tests
    """
    th = threading.Thread(target=_access_not_existing_object,
                          args=(tmp_path / make_name("{}.h5"),))
    th.start()
    th.join()

    captured = capfd.readouterr()
    assert captured.err == ''
    assert captured.out == ''


def test_thread_hdf5_silence_error_attr(tmp_path, capfd):
    """Verify the error printing is squashed in all threads.

    No console messages should be shown for non-existing attributes
    """
    def test():
        with h5py.File(tmp_path/make_name("{}.h5"), 'w') as newfile:
            newfile['newdata'] = [1, 2, 3]
            try:
                nonexistent_attr = newfile['newdata'].attrs['nonexistent_attr']
            except KeyError:
                pass

    th = threading.Thread(target=test)
    th.start()
    th.join()

    captured = capfd.readouterr()
    assert captured.err == ''
    assert captured.out == ''


@pytest.mark.thread_unsafe(reason="Modifies GC thresholds")
def test_set_exception_with_gc(tmp_path):
    """Verify set_exception handles GC running during error translation."""
    path = tmp_path / 'f.h5'
    missing_path = tmp_path / 'nonexistent.h5'
    with h5py.File(path, 'w'):
        pass

    old_thresholds = gc.get_threshold()
    was_enabled = gc.isenabled()

    def _run_with_gc_cycles(fn):
        for n in range(20):
            gc.disable()
            for _ in range(4):
                cycle = [h5py.File(path, 'r')]
                cycle.append(cycle)
            del cycle
            gc.set_threshold(gc.get_count()[0] + n, 1000, 1000)
            gc.enable()
            fn()
            gc.collect()

    try:
        with h5py.File(path, 'r') as f:
            def _check_missing_key():
                with pytest.raises(
                    KeyError, match=r'Unable to (synchronously )?open object.*missing'
                ):
                    f['missing']

            _run_with_gc_cycles(_check_missing_key)

        def _check_missing_file():
            with pytest.raises(FileNotFoundError):
                h5py.File(missing_path, 'r')

        _run_with_gc_cycles(_check_missing_file)
    finally:
        gc.collect()
        gc.set_threshold(*old_thresholds)
        if was_enabled:
            gc.enable()
        else:
            gc.disable()
