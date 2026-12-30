Bug fixes
---------

* Fixed a bug where cyclic garbage collection running during HDF5 error
  translation in ``set_exception`` could clear the HDF5 error stack before
  reading error descriptions, resulting in garbled messages or
  ``UnicodeDecodeError``. Fixes :issue:`3070`.
