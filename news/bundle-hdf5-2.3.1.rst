Bug fixes
---------

* Fixed a segfault when reading a compound dataset with a variable-length
  member after another handle to the same file was closed. Threads which each
  opened the file for themselves could hit this (:issue:`2920`,
  :issue:`2987`). The bug was in HDF5, so the fix needs HDF5 2.3.0 or later.

Building h5py
-------------

* The pre-built wheels now bundle HDF5 2.3.1, previously 2.0.0 (:pr:`2947`).
  This picks up the fixes for several CVEs affecting 2.0.0 — CVE-2025-44904,
  CVE-2025-2308, CVE-2025-2309, CVE-2026-26197 and CVE-2026-26199 (fixed
  upstream in HDF5 2.1.0), CVE-2026-17572, CVE-2026-17573, CVE-2026-17574
  and CVE-2025-9274 (fixed in HDF5 2.2.0), and those listed in the HDF5 2.3.0
  and 2.3.1 changelogs — and relaxes a chunk validation check that made 2.0.0
  reject spec-conforming files written by some third-party libraries
  (:issue:`2930`).
