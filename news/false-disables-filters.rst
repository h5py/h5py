Bug fixes
---------

* Passing ``scaleoffset=False`` or ``compression=False`` when creating a
  dataset now disables the filter, as ``shuffle=False`` and
  ``fletcher32=False`` already did. Previously ``False`` was treated as
  ``0``, enabling scaleoffset with 0 decimal places (rounding floats to
  integers) or gzip compression at level 0.
