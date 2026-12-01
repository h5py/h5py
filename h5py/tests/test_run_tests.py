import subprocess
import sys

import pytest


@pytest.mark.mpi_skip
def test_run_tests_no_network(tmp_path):
    # --markers exercises option parsing without running the suite recursively.
    code = "import h5py\nraise SystemExit(h5py.run_tests('--no-network --markers'))"
    subprocess.run([sys.executable, '-c', code], cwd=tmp_path, check=True)
