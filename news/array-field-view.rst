Bug fixes
---------

* ``np.asarray(ds)`` now works for datasets with an HDF5 array datatype.
  Converting a single array-valued field with ``np.asarray(ds.fields('xy'))``
  also gives the same shape as ``ds.fields('xy')[()]``, instead of appending
  the field dimensions twice.
