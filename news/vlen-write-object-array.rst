Bug fixes
---------

* Fix writing object arrays of equal-length variable-length sequences to an
  existing dataset. Previously, this could raise a broadcasting error or
  combine length-one sequences into a single sequence broadcast to every element.
