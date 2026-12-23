Bug fixes
---------

* Reading or writing a dataset with an array of 16 or more evenly spaced
  integer indices now uses one HDF5 hyperslab, as an equivalent slice does.
  Selections with unevenly spaced indices are unchanged.
