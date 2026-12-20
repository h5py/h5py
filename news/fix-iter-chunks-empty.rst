Bug fixes
---------

* :meth:`.Dataset.iter_chunks` no longer raises ``ValueError`` on a chunked
  dataset with a zero-length dimension, such as a resizable dataset created
  empty; it now yields nothing.
