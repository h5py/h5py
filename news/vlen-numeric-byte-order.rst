Bug fixes
---------

* Fixed reading variable-length numeric data stored in non-native byte order
  (e.g. ``h5py.vlen_dtype('>i4')`` on a little-endian machine). The bytes were
  interpreted as native, silently giving wrong values. The arrays returned now
  have the byte order of the stored data, like those from other datasets.
