Bug fixes
---------

* New :meth:`.File.get_file_image` method, returning the file contents as
  bytes suitable to be passed back to :meth:`.File.in_memory`. On HDF5
  versions before 2.0.0, ``File.in_memory(libver=...)`` combined with
  ``f.id.get_file_image()`` produced an unreadable image when ``libver``
  selected a version 2 or newer superblock, because ``H5Fget_file_image()``
  did not recompute the superblock checksum after clearing the file-status
  flags (`HDFGroup/hdf5#1915
  <https://github.com/HDFGroup/hdf5/issues/1915>`_, fixed in HDF5 2.0.0);
  :meth:`.File.get_file_image` recomputes it so the round-trip works on
  every HDF5 version h5py supports (:issue:`2558`).
