# MolScribe regression check

Checks that a change of Python / dependencies / code leaves the predictions unchanged, image by image.

```bash
# 1. reference: run in the old environment (or from a checkout of the old commit, via PYTHONPATH=<checkout>)
python regression/regression_benchmark.py --parquet MG-GlobalPat.parquet \
    --model models/omnichem/swin_base_char_aux_1m680k.pth --out regression/results/ref.parquet
# 2. candidate: same command in the new environment, another --out
# 3. compare (exit code 1 if any SMILES changed)
python regression/regression_compare.py regression/results/ref.parquet regression/results/new.parquet
```

The parquet needs the columns `image_name`, `SMILES`, `image.bytes`. Each run also writes `<out>.summary.json`
(package versions, accuracy by InChIKey with and without stereo, seconds per image). CPU runs are deterministic: two
runs in the same environment give byte-identical output, so any difference comes from the change under test.

## Result of the Python 3.13 upgrade (MG-GlobalPat, 1361 images, CPU, Apple M4 Max)

| environment | python | torch | timm | albumentations | numpy | opencv | identical to reference | InChIKey acc. | no-stereo acc. | s/img |
|---|---|---|---|---|---|---|---|---|---|---|
| omnichem_3.11 (reference) | 3.11.15 | 2.7.1 | 0.5.4 | 1.1.0 | 1.26.4 | 4.11.0 | — | 0.3196 | 0.9177 | 0.28 |
| omnichem_3.13 | 3.13.18 | 2.7.1 | 1.0.31 | 2.0.8 | 2.5.5 | 4.11.0 | 1361/1361 | 0.3196 | 0.9177 | 0.28 |
| venv (latest torch) | 3.13.18 | 2.15.0 | 1.0.31 | 2.0.8 | 2.5.5 | 4.11.0 | 1361/1361 same SMILES, molfiles, coordinates (confidence differs by <= 2e-5) | 0.3196 | 0.9177 | 0.22 |
| venv (latest torch + OpenCV 5) | 3.13.18 | 2.15.0 | 1.0.31 | 2.0.8 | 2.5.5 | 5.1.0 | 1361/1361 same SMILES; 12 molfiles differ (atom moved by 1-11 coordinate bins) | 0.3196 | 0.9177 | 0.24 |

Reference runs twice: byte-identical. Verdict: the code port (timm 1.x, albumentations 2.x, vendored OpenNMT modules,
numpy 2, Python 3.13) changes nothing; torch 2.15 only adds float noise in the confidences and is ~20% faster on CPU;
OpenCV 5 changes the preprocessing slightly, hence `opencv-python<5` in requirements.txt.
