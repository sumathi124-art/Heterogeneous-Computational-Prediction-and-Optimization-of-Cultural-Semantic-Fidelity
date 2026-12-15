"""
End-to-End Training & Evaluation Pipeline for HG-UCTO
Executes Steps 1 through 3.8 sequentially and exports calibrated evaluation
results, Pareto-optimal rankings, and RealExp explanations.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from config import HGUCTOConfig
from data_collection import parse_kurunthogai_docx, build_comparative_dataset
from step2_preprocessing import ContextualRepresentationExtractor
from step3_chegt_cagrr_model import HGUCTOModel
from step4_conformal_prediction import SplitConformalCalibrator
from step5_eavl_optimizer import EAVLMultiObjectiveOptimizer
from step6_realexp_explainability import RealExpGraphExplainer


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_pipeline():
    cfg = HGUCTOConfig()
    set_seed(cfg.seed)
    os.makedirs(cfg.results_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== Step 1: Loading / Constructing Kurunthogai HG-UCTO Dataset ===")
    if os.path.exists(cfg.dataset_excel_path):
        df_comp = pd.read_excel(cfg.dataset_excel_path, sheet_name="2_HG_UCTO_Comparative_3618")
    else:
        df_poems = parse_kurunthogai_docx(cfg.docx_input_path)
        df_comp = build_comparative_dataset(df_poems, cfg)
    print(f"Loaded {len(df_comp)} comparative records.")

    print("=== Step 2: Extracting Heterogeneous Node Representations ===")
    extractor = ContextualRepresentationExtractor(embedding_dim=cfg.embedding_dim).to(device)
    extractor.eval()

    with torch.no_grad():
        emb_poem = extractor(df_comp["Original_Tamil_Poem"].astype(str).tolist())
        emb_lexical = extractor(df_comp["ISO_15919_Transliteration"].astype(str).tolist())
        emb_anchor = extractor(df_comp["Cultural_Anchors_CAG_RR"].astype(str).tolist())
        emb_speaker = extractor(df_comp["Speaker_Tamil"].astype(str).tolist())
        emb_trans = extractor(df_comp["Generated_Translation"].astype(str).tolist())

    # Shape: [N, 5, D]
    node_tensor = torch.stack([emb_poem, emb_lexical, emb_anchor, emb_speaker, emb_trans], dim=1)

    target_cols = [
        "Semantic_Fidelity_Score",
        "Cultural_Preservation_Score",
        "Linguistic_Fluency_Score",
        "Pragmatic_Consistency_Score"
    ]
    y_targets = torch.tensor(df_comp[target_cols].to_numpy(dtype=np.float32), device=device)

    conflict_map = {
        "None": 0,
        "Cultural Omission": 1,
        "Mythological Substitution": 2,
        "Polysemy Error": 3,
        "Contextual Contradiction": 4
    }
    y_conflicts = torch.tensor(
        [conflict_map.get(str(lbl).split("(")[0].strip(), 1) for lbl in df_comp["CAG_RR_Conflict_Label"]],
        dtype=torch.long,
        device=device
    )

    indices = np.arange(len(df_comp))
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=cfg.seed)
    cal_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=cfg.seed)

    print("=== Step 3.1 – 3.5: Training CHEGT + CAG-RR Model ===")
    model = HGUCTOModel(
        hidden_dim=cfg.embedding_dim,
        num_heads=cfg.num_attention_heads,
        temperature=cfg.contrastive_temperature
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    mse_loss_fn = nn.MSELoss()
    ce_loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = np.random.permutation(train_idx)
        epoch_loss = 0.0

        for start in range(0, len(perm), cfg.batch_size):
            batch_ids = perm[start:start + cfg.batch_size]
            if len(batch_ids) < 2:
                continue
            optimizer.zero_grad()
            out = model(node_tensor[batch_ids])

            loss_reg = mse_loss_fn(out["predicted_scores"], y_targets[batch_ids])
            loss_conf = ce_loss_fn(out["conflict_logits"], y_conflicts[batch_ids])
            loss_cont = model.compute_contrastive_and_cultural_loss(
                out["refined_nodes"],
                out["conflict_severity"],
                lambda_cultural=cfg.lambda_cultural_loss
            )
            total_loss = loss_reg + 0.25 * loss_conf + 0.10 * loss_cont
            total_loss.backward()
            optimizer.step()
            epoch_loss += total_loss.item()

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{cfg.epochs:02d} | Loss: {epoch_loss:.4f}")

    print("=== Step 3.6: Conformal Prediction Uncertainty Calibration ===")
    model.eval()
    with torch.no_grad():
        cal_out = model(node_tensor[cal_idx])
        test_out = model(node_tensor[test_idx])

    calibrator = SplitConformalCalibrator(alpha=cfg.conformal_alpha)
    q_hat = calibrator.calibrate(
        y_targets[cal_idx].cpu().numpy(),
        cal_out["predicted_scores"].cpu().numpy()
    )
    cp_results = calibrator.predict_intervals(
        test_out["predicted_scores"].cpu().numpy(),
        conflict_severity=test_out["conflict_severity"].cpu().numpy()
    )
    coverage = calibrator.evaluate_coverage(
        y_targets[test_idx].cpu().numpy(),
        cp_results["lower_bound"],
        cp_results["upper_bound"]
    )
    print(f"Conformal Quantiles (q_hat): {np.round(q_hat, 4)} | Empirical Coverage: {coverage:.4f}")

    print("=== Step 3.7 & 3.8: EAVL Optimization & RealExp Explainability ===")
    test_df = df_comp.iloc[test_idx].copy().reset_index(drop=True)
    test_df["Conformal_Uncertainty"] = cp_results["mean_uncertainty"]

    eavl = EAVLMultiObjectiveOptimizer(pop_size=cfg.population_size, generations=cfg.num_generations, seed=cfg.seed)
    optimized_groups = [eavl.optimize_poem_candidates(grp) for _, grp in test_df.groupby("Poem_ID")]
    optimized_df = pd.concat(optimized_groups, ignore_index=True)

    explainer = RealExpGraphExplainer()
    adj_matrices = test_out["refined_adj"].cpu().numpy()
    explanations = [
        explainer.explain_instance(test_df.iloc[i], adj_matrices[i], float(cp_results["mean_uncertainty"][i]))
        for i in range(len(test_df))
    ]
    ranked_explanations_df = explainer.rank_final_candidates(explanations)

    optimized_df.to_csv(os.path.join(cfg.results_dir, "eavl_pareto_results.csv"), index=False)
    ranked_explanations_df.to_csv(os.path.join(cfg.results_dir, "realexp_final_rankings.csv"), index=False)
    print(f"Saved final outputs to '{cfg.results_dir}/'.")


if __name__ == "__main__":
    run_pipeline()
