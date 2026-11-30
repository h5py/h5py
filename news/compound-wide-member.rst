Bug fixes
---------

* Fixed a heap buffer overflow reading a compound type with a member that has
  no NumPy equivalent of the same size, such as a 16-bit float with an 8-bit
  exponent. The dtype h5py reported for the compound kept the HDF5 itemsize, so
  it was smaller than the memory type h5py builds from that dtype and HDF5 wrote
  past the end of the array. Such members are now given the room they need, which
  also puts the following fields where HDF5 writes them, and makes compounds
  containing an array of one of these members readable at all.
