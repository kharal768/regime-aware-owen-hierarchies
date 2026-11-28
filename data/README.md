# Data

The raw data are not included in this repository. Both datasets are public.

## Tennessee Eastman Process (TEP)

The Braatz release of the TEP benchmark (Chiang, Russell and Braatz, 2000). The files
are distributed, unchanged, in the GitHub repository
https://github.com/camaramm/tennessee-eastman-profBraatz (master branch).

Place these 18 files directly in `data/`:

- `d00.dat`: normal training run, stored transposed (52 x 500); `src/tep_data.py` transposes it.
- `d01.dat`, `d02.dat`, `d04.dat`, `d06.dat`, `d08.dat`, `d11.dat`, `d13.dat`, `d14.dat`: fault training runs (480 x 52).
- `d00_te.dat` and the matching `dXX_te.dat` files: test runs (960 x 52); faults start after sample 160.

## SECOM

The SECOM semiconductor manufacturing data set from the UCI Machine Learning Repository
(https://doi.org/10.24432/C54305). Place `secom.data` and `secom_labels.data` in `data/secom/`.

## Integrity check

From inside `data/`:

    sha256sum -c SHA256SUMS.txt
