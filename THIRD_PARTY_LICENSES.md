# Third-Party Licenses and Redistribution Notes

Original research scripts in this repository are released under the **MIT License** (`LICENSE`).
Newly collected de-identified human annotations and rewrite stimuli are released under **CC-BY-4.0** (`LICENSE_ANNOTATIONS_CC_BY_4.0.txt`).
Our BABE-fine-tuned `DeBERTa-base` checkpoint is released under **AGPL-3.0** (`models/deberta-base-babe-ft/LICENSE`), matching the upstream BABE GitHub repository license.

These licenses do **not** relicense third-party datasets or models.

| Artifact | Source | Version / Pin | License | Included in repo? | Notes |
|---|---|---|---|---|---|
| `bias-detector` (BD) | Hugging Face Hub (Ghosh et al., 2025) | `ff09404d60f2` | Apache-2.0 | No (download from Hub) | Public checkpoint evaluated as-is |
| `DA-RoBERTa-BABE-FT` (DR) | `mediabiasgroup/DA-RoBERTa-BABE-FT` (Krieger et al., 2022) | `a1e1b9e2ac97` | CC-BY-NC-4.0 | No (download from Hub) | Non-commercial weights |
| `microsoft/deberta-base` | Hugging Face / Microsoft | — | MIT | No (base model) | Base only; not the fine-tuned checkpoint |
| `DeBERTa-base` BABE FT (Deb) | This study (`scripts/finetune_deberta_babe.py`) | Weight SHA-256 `03a7899c...` | AGPL-3.0 | Config/tokenizer yes; 531 MiB weights via LFS / supplementary archive | Matches BABE GitHub AGPL-3.0 license |
| BABE dataset | `mediabiasgroup/BABE` | `749f72c1` | GitHub repo AGPL-3.0; HF card states no separate license | Derived labels/stats only | Test split: 1,000 sentences (559 biased / 441 non-biased) |
| BASIL dataset | `launchnlp/BASIL` | `4fdbc4f` | No explicit upstream license stated | Derived sentence/span CSVs | Evaluated for non-commercial research |
| SHAP / LIME | PyPI (`shap`, `lime`) | SHAP 0.51.0, LIME 0.2.0.1 | MIT / BSD | No (`pip install`) | — |
| Human annotations (`annA`, `annB`) | This study | 120 items + rewrite validation | CC-BY-4.0 | Yes (de-identified) | No personal data included |
