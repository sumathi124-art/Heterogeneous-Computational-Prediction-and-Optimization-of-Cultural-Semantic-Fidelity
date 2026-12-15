
# Heterogeneous-Computational-Prediction-and-Optimization-of-Cultural-Semantic-Fidelity
A Heterogeneous Computational Architecture for Uncertainty-Calibrated Prediction and Pareto-Based Optimization of Cultural-Semantic Fidelity in Classical Tamil Poetry Translation
# HG-UCTO: Heterogeneous Graph-Based Uncertainty-Calibrated Translation Optimization for Classical Tamil Poetry (*Kuṟuntokai*)

This repository contains the modular Python implementation of the **HG-UCTO** research framework for translating and evaluating Classical Sangam Tamil poetry (*Kuṟuntokai*).

---

## Project Architecture & Module Breakdown

| File | Pipeline Stage | Description |
| :--- | :--- | :--- |
| `config.py` | Configuration | Centralizes hyperparameters, node types (`poem`, `lexical`, `cultural_concept`, `speaker`, `translation`), CAG-RR loss weights, Conformal Prediction $\alpha$, and EAVL evolutionary parameters. |
| `step1_data_collection.py` | Step 1: Data Collection | Parses all **402 poems** (*Kaṭavuḷ Vāḻttu* + Poems 1–401) from `குறுந்தொகை.docx`, generates ISO-15919 transliterations, extracts *Tiṇai*/*Kūṟṟu*/Cultural Anchors, and structures the 3,618-row comparative dataset across **ChatGPT**, **Claude**, and **DeepSeek** under *Context-Free*, *Context-Enriched*, and *Scholarly-Corrected* conditions. |
| `step2_preprocessing.py` | Step 2: Preprocessing | Performs NFC Unicode normalization, metrical line (*Aṭi*) segmentation, lexical tokenization, and transformer-based contextual representation extraction. |
| `step3_chegt_cagrr_model.py` | Step 3.1 – 3.5: Core Model | Implements **CHEGT (2026)** meta-path-free heterogeneous graph attention integrated with the novel **CAG-RR (Cultural Anchor-Guided Relation Refinement)** layer (Cultural Anchor Alignment, Semantic Conflict Detection, Gated Residual Fusion, and Cultural-Consistency Contrastive Loss). |
| `step4_conformal_prediction.py` | Step 3.6: Uncertainty | Implements **Split Conformal Prediction (2024)** to produce calibrated prediction intervals with finite-sample coverage guarantees across all four evaluation dimensions. |
| `step5_eavl_optimizer.py` | Step 3.7: Optimization | Implements **EAVL (2026)** multi-objective evolutionary Pareto optimization balancing *Semantic Fidelity*, *Cultural Preservation*, *Linguistic Fluency*, and *Pragmatic Consistency*. |
| `step6_realexp_explainability.py` | Step 3.8: Explainability | Implements **RealExp** heterogeneous edge-attribution analysis to trace influential cultural anchors and rank final candidate translations. |
| `train_and_evaluate.py` | End-to-End Runner | Executes the full HG-UCTO training, calibration, Pareto optimization, and explainability pipeline. |
| `requirements.txt` | Dependencies | Python package dependencies (`torch`, `transformers`, `pandas`, `openpyxl`, `python-docx`, `scikit-learn`). |

---

## Installation & Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Place input files in the project root:**
   - `குறுந்தொகை.docx` (Original Tamil text)
   - `Kurunthogai_HG_UCTO_Dataset.xlsx` (pre-built dataset)

3. **Run Data Collection & Dataset Construction:**
   ```bash
   python step1_data_collection.py
   ```

4. **Run Full HG-UCTO Training, Calibration & Optimization:**
   ```bash
   python train_and_evaluate.py
   ```
   Outputs are saved to `results/eavl_pareto_results.csv` and `results/realexp_final_rankings.csv`.
