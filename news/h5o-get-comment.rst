Bug fixes
---------

* ``h5py.h5o.get_comment`` now returns the comment itself. Previously the bytes
  object was built from the buffer after it had been freed, so a long comment
  could come back empty or corrupted. :issue:`3086`
