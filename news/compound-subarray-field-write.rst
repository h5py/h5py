Bug fixes
---------

* Writing to a multi-dimensional subarray field of a compound dataset (e.g.
  ``ds['mat'] = arr`` or ``ds[i, 'mat'] = subarr`` for a field with shape
  ``(M, N)``) now reshapes the trailing subarray axes before viewing as a
  single-field compound dtype and validates trailing dimensions, fixing
  ``ValueError`` on ``ndim >= 2`` subarray fields (:issue:`645`).
