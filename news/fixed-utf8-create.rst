Bug fixes
---------

* ``str`` data containing non-ASCII characters can now be stored as fixed-length
  UTF-8 strings when creating a dataset or attribute, modifying an attribute, or
  writing to compound or array datatypes. Previously this only worked when
  writing to an existing dataset of strings. NumPy object arrays of ``str`` are
  also accepted in these cases.
