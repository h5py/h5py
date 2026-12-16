# Fuzz targets

These [Atheris](https://github.com/google/atheris) targets are run by
[OSS-Fuzz](https://github.com/google/oss-fuzz/tree/master/projects/h5py), whose
build compiles every `fuzz_*.py` file in the h5py checkout.

| Target | What it exercises |
| --- | --- |
| `fuzz_dataset.py` | Builds groups, datasets and attributes (numeric, string, variable-length, enum, compound and opaque types; chunked, resizable and filtered) in an in-memory file, applies selections, writes, resizes and copies while keeping a NumPy model of every dataset, then reopens the file image and compares |
| `fuzz_file_image.py` | Opens raw or damaged file images and visits every object: groups, attributes, small dataset slices, dtypes and dimension scales |

`_fuzz_build.py` holds the file builder shared by both targets.

To run one locally:

```
pip install atheris
pip install .
cd fuzz
python fuzz_dataset.py -max_total_time=60
```
