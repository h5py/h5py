Bug fixes
---------

* ``h5a.AttrID.read()`` and ``AttrID.write()`` now raise ``ValueError`` if the
  Numpy array is smaller than the attribute, rather than transferring data past
  the end of it. The element count comes from the attribute's dataspace in the
  file, while ``check_numpy_read()``/``check_numpy_write()`` only look at the
  array flags, so reading a 4000 element attribute into a one element array
  wrote about 32 kB of heap past that array, and writing the attribute from that
  array copied the same amount of adjacent heap memory into the file.
