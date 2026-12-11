import os
import subprocess
import sys

import pytest


@pytest.mark.mpi_skip
def test_run_tests_no_network(tmp_path):
    # --cache-show exercises option parsing without running the suite recursively.
    code = "import h5py\nraise SystemExit(h5py.run_tests('--no-network --cache-show'))"
    # Exercise pytest's default cache location, independent of the test runner.
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    env.pop('TOX_ENV_DIR', None)
    env.pop('PYTEST_ADDOPTS', None)
    result = subprocess.run(
        [sys.executable, '-c', code],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        encoding='utf-8',
    )
    assert f'cachedir: {tmp_path.resolve() / ".pytest_cache"}' in result.stdout.splitlines()
