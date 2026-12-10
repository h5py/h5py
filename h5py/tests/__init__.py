# This file is part of h5py, a Python interface to the HDF5 library.
#
# http://www.h5py.org
#
# Copyright 2008-2013 Andrew Collette and contributors
#
# License:  Standard 3-clause BSD; see "license.txt" for full license terms
#           and contributor agreement.
import sys
import shlex
from importlib.util import find_spec
from pathlib import Path
from subprocess import call

def run_tests(args=''):
    if find_spec("pytest") is None:
        print("Tests require pytest, pytest not installed")
        return 1

    tests_dir = Path(__file__).parent
    # Keep pytest's default cache in the caller's working directory.
    cli = [sys.executable, "-m", "pytest", "--rootdir=."]
    if tests_dir.resolve() in Path.cwd().resolve().parents:
        # Keep the installed conftest visible from a test subdirectory.
        cli.extend(["--confcutdir", str(tests_dir)])
    # Give pytest a directory so it loads our conftest before parsing options.
    cli.extend(["--pyargs", str(tests_dir.parent)])
    cli.extend(shlex.split(args))
    return call(cli)
