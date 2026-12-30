Bug fixes
---------

* ``dset.dims[i]`` accepts negative indices, which count from the last
  dimension as for a sequence. Before, ``dims[-1]`` returned an object that
  raised ``OverflowError: can't convert negative value to unsigned int`` when
  used, and ``dims[-4]`` on a 3D dataset did not raise ``IndexError``. A
  non-integer index such as ``1.0`` now raises ``TypeError``.
