import copy
import os
import sys
import types
from unittest.mock import patch

import pytest

import setup_configure
from setup_configure import BuildConfig


def config(mpi=True):
    with patch.dict(os.environ, {'HDF5_MPI': 'ON' if mpi else 'OFF'}):
        return BuildConfig.from_env()


@pytest.fixture(autouse=True)
def clean_mpi_env(monkeypatch):
    for name in ('H5PY_IMPI', 'H5PY_MSMPI', 'I_MPI_ROOT', 'MSMPI_INC',
                 'MSMPI_LIB64', 'MSMPI_LIB32'):
        monkeypatch.delenv(name, raising=False)
    # Supply the HDF5 features explicitly so these build-setting tests do not
    # depend on a locally installed HDF5 library.
    monkeypatch.setenv('HDF5_VERSION', '1.14.0')
    monkeypatch.setenv('H5PY_ROS3', '0')
    monkeypatch.setenv('H5PY_DIRECT_VFD', '0')
    monkeypatch.setenv('H5PY_INTERNAL_THREADS', '0')
    monkeypatch.setattr(BuildConfig, '_find_hdf5_compiler_settings', lambda mpi: ([], [], []))
    monkeypatch.setattr(setup_configure, 'HDF5LibWrapper', lambda dirs: object())


def test_impi_search_paths_and_change_tracking(monkeypatch):
    monkeypatch.setattr(setup_configure.sys, 'platform', 'win32')
    recorded = {}
    monkeypatch.setattr(setup_configure, 'stash_config', lambda value: recorded.update(value))
    monkeypatch.setattr(setup_configure, 'load_stashed_config', lambda: recorded)
    base = config()
    base.record_built()
    assert not base.changed()
    monkeypatch.setenv('H5PY_IMPI', 'ON')
    monkeypatch.setenv('I_MPI_ROOT', 'mpi-root')
    selected = config()
    assert selected.impi_inc_dirs == [os.path.join('mpi-root', 'include')]
    assert selected.impi_lib_dirs == [os.path.join('mpi-root', 'lib')]
    assert selected.changed()
    selected.record_built()
    assert not selected.changed()
    monkeypatch.delenv('I_MPI_ROOT')
    assert config().impi_inc_dirs == []
    assert config().impi_lib_dirs == []
    assert config().changed()


@pytest.mark.parametrize('variable', ['H5PY_IMPI', 'H5PY_MSMPI'])
def test_invalid_windows_mpi_selections(monkeypatch, variable):
    monkeypatch.setenv(variable, 'ON')
    monkeypatch.setattr(setup_configure.sys, 'platform', 'win32')
    with pytest.raises(ValueError, match=f'{variable}=ON requires HDF5_MPI=ON'):
        config(mpi=False)
    monkeypatch.setattr(setup_configure.sys, 'platform', 'linux')
    with pytest.raises(ValueError, match=f'{variable} is only supported on Windows'):
        config()


def test_conflicting_windows_mpi_selections(monkeypatch):
    monkeypatch.setattr(setup_configure.sys, 'platform', 'win32')
    monkeypatch.setenv('H5PY_IMPI', 'ON')
    monkeypatch.setenv('H5PY_MSMPI', 'ON')
    with pytest.raises(ValueError, match='cannot both'):
        config()


def test_msmpi_settings(monkeypatch):
    monkeypatch.setattr(setup_configure.sys, 'platform', 'win32')
    monkeypatch.setenv('H5PY_MSMPI', 'ON')
    monkeypatch.setenv('MSMPI_INC', 'include1;include2')
    monkeypatch.setenv('MSMPI_LIB64', 'lib64')
    monkeypatch.setenv('MSMPI_LIB32', 'lib32')
    selected = config()
    assert selected.msmpi
    assert selected.msmpi_inc_dirs == ['include1', 'include2']
    assert selected.msmpi_lib_dirs == [
        'lib64' if setup_configure.platform.architecture()[0] == '64bit' else 'lib32'
    ]
    assert not selected.impi


def test_extension_settings_do_not_leak(monkeypatch):
    pytest.importorskip('Cython')
    import setup_build

    monkeypatch.setattr(setup_configure.sys, 'platform', 'win32')
    monkeypatch.setenv('H5PY_IMPI', 'ON')
    monkeypatch.setenv('I_MPI_ROOT', 'mpi-root')
    monkeypatch.setitem(sys.modules, 'mpi4py', types.SimpleNamespace(get_include=lambda: 'mpi4py'))
    monkeypatch.setattr(setup_build, 'ALL_MODULES', [])
    monkeypatch.setattr(setup_build, 'MODULES', ['h5'])
    monkeypatch.setattr(setup_build, 'MODULES_NUMPY2_ONLY', [])
    original = copy.deepcopy(setup_build.COMPILER_SETTINGS)
    ext = setup_build.h5py_build_ext._make_extensions(config(), {})[0]
    assert 'impi' in ext.libraries
    assert os.path.join('mpi-root', 'include') in ext.include_dirs
    assert os.path.join('mpi-root', 'lib') in ext.library_dirs
    monkeypatch.delenv('H5PY_IMPI')
    ext = setup_build.h5py_build_ext._make_extensions(config(), {})[0]
    assert 'impi' not in ext.libraries
    assert setup_build.COMPILER_SETTINGS == original
