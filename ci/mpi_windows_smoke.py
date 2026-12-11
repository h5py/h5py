"""Run with two ranks to exercise the Windows MPI-IO build."""
import os
import tempfile

# Python's Windows DLL search does not use PATH for extension dependencies.
mpi_dll_dir = os.add_dll_directory(os.path.join(os.environ['I_MPI_ROOT'], 'bin'))

import h5py
from mpi4py import MPI


comm = MPI.COMM_WORLD
assert comm.size == 2
assert h5py.get_config().mpi
assert 'Intel(R) MPI' in MPI.Get_library_version()
path = None
if comm.rank == 0:
    fd, path = tempfile.mkstemp(suffix='.h5')
    os.close(fd)
path = comm.bcast(path, root=0)

with h5py.File(path, 'w', driver='mpio', comm=comm) as f:
    dataset = f.create_dataset('ranks', (comm.size,), dtype='i')
    dataset[comm.rank] = comm.rank

with h5py.File(path, 'r', driver='mpio', comm=comm) as f:
    assert f['ranks'][:].tolist() == list(range(comm.size))

comm.Barrier()
if comm.rank == 0:
    os.remove(path)
    print('Two-rank MPI-IO test passed:', MPI.Get_library_version().strip())
