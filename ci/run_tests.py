"""Run pytest on the installed h5py package without importing it before coverage starts."""
import sys
from importlib.util import find_spec

import pytest


if __name__ == '__main__':
    spec = find_spec('h5py')
    if spec is None or not spec.submodule_search_locations:
        sys.exit('Could not locate the installed h5py package')
    package_dir = spec.submodule_search_locations[0]
    sys.exit(pytest.main(['--pyargs', package_dir, *sys.argv[1:]]))
