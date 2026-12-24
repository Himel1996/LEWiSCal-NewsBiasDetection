# DeBERTa-base BABE Fine-Tune (`deberta-base-babe-ft`)

- **Base model:** `microsoft/deberta-base` (MIT License)
- **Training recipe:** `scripts/finetune_deberta_babe.py` (lr = `2e-5`, batch size = `16`, `3` epochs, weight decay = `0.01`, warmup ratio = `0.1`, max length = `256`, seed = `42`, best epoch = `2` by validation macro-F1 on stratified 90/10 split of BABE train: 2,808 train / 313 val).
- **BABE test performance:** macro-F1 `0.835`, positive-class F1 `0.836`, AUPRC `0.948`, AUROC `0.928`.
- **License:** AGPL-3.0 (`LICENSE`), matching the upstream BABE GitHub repository.

## Large Weight File (`model.safetensors`, ~531 MiB)

`model.safetensors` exceeds GitHub's 100 MB standard-object limit and is excluded from regular git history so that this repository clones cleanly and works with `anonymous.4open.science`.

- **Expected SHA-256:** `03a7899c11310e35586dc1d2046e74ad34dbb6084a2a07a7fe840f9bd8df00c7`
- **Distribution:** Distributed via the submission's OpenReview supplementary archive (or Git LFS if enabled on a mirror — see root `README.md`).
- **Exact reproduction:** Run `python scripts/finetune_deberta_babe.py` with `microsoft/deberta-base` and `mediabiasgroup/BABE` @ `749f72c1`.
