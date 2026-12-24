# Lexical Evidence, Wording Sensitivity, and Calibration in News Bias Detection

Code, de-identified human annotations, prompt templates, evaluation outputs, figures, and manuscript source accompanying our submission *"Lexical Evidence, Wording Sensitivity, and Calibration in News Bias Detection"*.

> **Anonymity & peer review:** This repository is prepared for double-blind review. For anonymous browsing, use the `anonymous.4open.science` link provided in the submission (with author/checkpoint handle terms anonymized).

---

## Repository Structure

```text
.
├── README.md
├── LICENSE                              # MIT License (original scripts)
├── LICENSE_ANNOTATIONS_CC_BY_4.0.txt    # CC-BY-4.0 (human annotations & rewrite stimuli)
├── THIRD_PARTY_LICENSES.md              # Upstream dataset & model licenses
├── requirements.txt                     # Core reproduction dependencies
├── environment-repro.txt                # Source-preserving SHAP / perturbation runtime
├── environment-historical-envB.txt      # Default-masker pool runtime notes
├── annotation_instructions/             # Full human guides, rubrics & LLM prompts
│   ├── evidence_annotation_guide.md
│   ├── evidence_task_instructions.md
│   ├── rewrite_rubric.txt
│   ├── PROMPT_GEMINI_screening.txt
│   ├── ANNOTATION_RUBRIC_reporting_voice.txt
│   └── REVIEW_RUBRIC_stage2.txt
├── configs/                             # Model manifest, YAML config, random seeds
├── data/
│   ├── basil_sentences.csv              # Derived BASIL sentence table (7,984 rows)
│   ├── annotations/                     # De-identified human ratings (annA, annB)
│   └── manifests/                       # Blind sample manifest
├── models/
│   └── deberta-base-babe-ft/            # Config, tokenizer, AGPL-3.0 notice & SHA-256
├── outputs/
│   ├── arr_jan2027/                     # Final Jan 2027 outputs
│   │   ├── fresh_gold_all1623/          # Source-preserving SHAP on all 1,623 positives
│   │   ├── fresh_shap/                  # Source-preserving SHAP on rewrite/control items
│   │   ├── gold_removal_449/            # Full 449-sentence (478-span) gold-span removal
│   │   ├── deberta_multiseed/           # Multi-seed DeBERTa-base (seeds 123, 2027)
│   │   ├── analyses_2_and_3_results.json# Paired subtype AUROC CIs & matched-FPR FPs
│   │   └── ...                          # Stage 1–4, Track 1–2, Option A JSON summaries
│   ├── arr_m1/basil_spans/              # Gold BASIL span table (1,723 spans)
│   ├── arr_m6_reporting_voice_full/     # Adjudicated rewrite-study predictions & results
│   ├── arr_m9_compare/                  # 200-input + 100-TN perturbation curves/tables
│   ├── arr_m10_verdict/                 # AUROC, cross-fit calibration & multiword results
│   └── basil/                           # Saved full-BASIL probabilities (BD, DR, Deb)
├── scripts/
│   ├── arr_jan2027/                     # Final Jan 2027 analysis & figure scripts
│   └── ...                              # Supporting alignment, masker & analysis modules
├── figures/                             # Final publication PDFs (Figs. 1–4, I.1–I.2, J.1)
├── manuscript/
│   ├── manuscript.pdf                   # Compiled manuscript PDF (8-page main text)
│   └── overleaf_latex/                  # Anonymous LaTeX source & bibliography
└── expected_results/                    # Parity & reproduction reference tables
```

---

## Models & Datasets

### Evaluated Classifiers
| Short name | Model | Revision / SHA | License | Source |
|---|---|---|---|---|
| **BD** | `bias-detector` (RoBERTa-base, 124.6M) | `ff09404d60f2` | Apache-2.0 | Public Hugging Face Hub checkpoint (see Ghosh et al., 2025 in manuscript bibliography; `[bias-detector](https://huggingface.co/himel7/bias-detector)`) |
| **DR** | `DA-RoBERTa-BABE-FT` (RoBERTa-base, 124.6M) | `a1e1b9e2ac97` | CC-BY-NC-4.0 | `https://huggingface.co/mediabiasgroup/DA-RoBERTa-BABE-FT` (Krieger et al., 2022) |
| **Deb** | `DeBERTa-base` BABE fine-tune (139.2M) | Weight SHA-256: `03a7899c...` | AGPL-3.0 | Trained via `scripts/finetune_deberta_babe.py` (see `models/deberta-base-babe-ft/README.md`) |

> **Note on the 531 MiB DeBERTa checkpoint (`model.safetensors`):** Because GitHub enforces a 100 MB per-file limit for standard git objects and anonymous review proxies (`anonymous.4open.science`) do not reliably resolve Git LFS binaries, the `config.json`, `tokenizer.json`, `tokenizer_config.json`, `LICENSE`, and `SHA256SUMS.txt` are included directly under `models/deberta-base-babe-ft/`, while the 531 MiB `model.safetensors` file is distributed separately (OpenReview supplementary archive / Git LFS). You can also reproduce it from `microsoft/deberta-base` with `scripts/finetune_deberta_babe.py` (~15 minutes on Apple Silicon / single GPU).

### Datasets
- **BABE** (Spinde et al., 2021): `https://huggingface.co/datasets/mediabiasgroup/BABE` @ `749f72c1` (3,121 train / 1,000 test; GitHub repo AGPL-3.0).
- **BASIL** (Fan et al., 2019): `https://github.com/launchnlp/BASIL` @ `4fdbc4f` (300 articles, 100 events, 7,984 sentences, 1,723 gold spans). Derived sentence/span tables are provided under `data/basil_sentences.csv` and `outputs/arr_m1/basil_spans/gold_spans.csv`.

---

## Quick Reproduction

Install dependencies:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Zero-inference analyses (cached probabilities & SHAP outputs, CPU, a few minutes)
```bash
python scripts/arr_jan2027/analyze_stage1_upgrade.py
python scripts/arr_jan2027/analyze_stage1_part2.py
python scripts/arr_jan2027/analyze_stage2_all1623.py
python scripts/arr_jan2027/analyze_stage4_final.py
python scripts/arr_jan2027/analyze_auroc_and_matched_fpr.py
python scripts/arr_jan2027/analyze_content_word_random_spans.py
```

### Forward-pass / SHAP inference (requires downloaded HF checkpoints + Deb weights)
```bash
python scripts/arr_jan2027/run_gold_span_removal_449.py
python scripts/arr_jan2027/run_fresh_gold_all1623.py
python scripts/arr_jan2027/run_deberta_multiseed.py
```

### Regenerating publication figures
```bash
python scripts/arr_jan2027/build_editorial_figures.py
python scripts/arr_jan2027/build_hero_fig1_unified.py
python scripts/arr_jan2027/rebuild_appendix_i_figs.py
```

---

## Annotation & AI-Assistance Disclosures

- All human judgments in both the 120-sentence evidence study and the reporting-voice rewrite validation rounds were contributed voluntarily by co-authors of the study (two fluent English-speaking annotators and one blind third adjudicator). Adjudication was completed and eligibility hashes were frozen prior to full-study classifier inference.
- De-identified annotations are released as `annA` and `annB`.
- Preliminary reporting-voice screening and candidate rewrite drafting used the Gemini web interface (exact model revision unrecorded, Nov. 2026); no LLM judgments were treated as human ground truth. AI coding and editorial assistants (Claude, Gemini, and ChatGPT) were used during code refactoring and manuscript editing under full author verification.
- See `annotation_instructions/` for the exact human annotation guides, rubrics, and LLM screening prompt.

---

## Licenses

- **Original scripts & code:** MIT License (`LICENSE`).
- **Newly collected human annotations & rewrite stimuli:** CC-BY-4.0 (`LICENSE_ANNOTATIONS_CC_BY_4.0.txt`).
- **Fine-tuned `DeBERTa-base` checkpoint:** AGPL-3.0 (`models/deberta-base-babe-ft/LICENSE`), matching the upstream BABE GitHub repository license.
- **Third-party datasets, models & libraries:** See `THIRD_PARTY_LICENSES.md`.
