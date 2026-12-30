Bug fixes
---------

* A structured array can now be written to a single field of a compound dataset
  when that field is itself compound, e.g. ``ds['pos'] = ds['pos']``. Previously,
  this raised ``ValueError: Size must be positive``.
