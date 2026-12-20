Bug fixes
---------

* The bundled LZF compressor no longer reads past the end of its input.
  ``lzf_compress`` seeded its hash from the first two bytes of the chunk
  before checking that the chunk had two, so compressing a one byte chunk
  (``chunks=(1,)`` with ``compression='lzf'``, or a single byte left over
  by an earlier filter in the pipeline) read one byte beyond the buffer
  HDF5 allocated for it. ``lzf_decompress`` dereferenced the first input
  byte the same way before testing the length. Compressed output for
  every other input is unchanged.
