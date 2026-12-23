Bug fixes
---------

* The pre-built wheels for Windows no longer search a directory of the machine
  which built them (``D:\a\h5py\...``) for HDF5 plugins. They still search
  ``%ALLUSERSPROFILE%\hdf5\lib\plugin``, or the directories in the
  ``HDF5_PLUGIN_PATH`` environment variable if it is set.
