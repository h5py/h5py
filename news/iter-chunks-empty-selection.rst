Bug fixes
---------

* :meth:`.Dataset.iter_chunks` no longer iterates over chunks outside an empty
  selection: a slice with an explicit stop of ``0``, such as ``np.s_[0:0]``,
  selected the whole axis, and a slice whose stop is before its start selected
  the rest of the axis. It now yields no chunks for an empty selection or a
  dataset with a zero-length axis, which used to raise ``ValueError``, and it
  accepts negative indices, which count from the end as in NumPy.
