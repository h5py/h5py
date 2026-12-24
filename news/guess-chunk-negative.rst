Bug fixes
---------

* Auto-chunking (``chunks=True``) with a negative dimension in the dataset
  shape now raises ``ValueError`` instead of looping forever in
  ``guess_chunk``.
