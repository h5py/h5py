Bug fixes
---------

* Fixed a segmentation fault after ``File.close()`` or dataset close fails
  while flushing dirty chunks (for example when the disk is full or
  ``RLIMIT_FSIZE`` is exceeded). The final reference to a dataset ID is now
  closed with ``H5Dclose`` instead of ``H5Idec_ref``, ensuring the HDF5 ID is
  removed even when flushing fails instead of being freed and closed again on
  garbage collection.
