Bug fixes
---------

* Indexing a dataset with an unsigned integer array which is not in increasing
  order now raises ``TypeError``, as it does for other integer types. Previously,
  the data was silently read or written in sorted order.
