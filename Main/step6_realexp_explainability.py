"""
Step 3.8: Graph-Based Explainability (RealExp) & Final Translation Selection
Identifies influential cultural anchors, lexical expressions, and semantic conflicts
driving translation errors, and ranks final candidates by quality + uncertainty.
"""

from typing import Dict, List
import numpy as np
import pandas as pd


NODE_LABELS = [
    "Source Poem",
    "Lexical Expression",
    "Cultural Anchor (CAG-RR)",
    "Speaker (Kootru)",
    "Candidate Translation"
]


class RealExpGraphExplainer:
    """
    RealExp Explainability Module for HG-UCTO.
    Computes edge-attribution saliency from the refined heterogeneous adjacency
    matrix and pairs explanations with Conformal Uncertainty & EAVL ranks.
    """

    @staticmethod
    def explain_instance(
        record_row: pd.Series,
        refined_adj_matrix: np.ndarray,
        uncertainty_width: float
    ) -> Dict[str, object]:
        """
        Produces a human-interpretable explanation for a single translation candidate.
        Args:
            record_row: Row from comparative dataset
            refined_adj_matrix: [5, 5] attention matrix after CAG-RR refinement
            uncertainty_width: Mean Conformal Prediction interval width
        """
        # Importance of each node type influencing the Candidate Translation (index 4)
        trans_incoming_weights = refined_adj_matrix[4, :]
        influential_relations = {
            NODE_LABELS[i]: round(float(trans_incoming_weights[i]), 4)
            for i in range(len(NODE_LABELS))
        }

        dominant_idx = int(np.argmax(trans_incoming_weights[:4]))
        dominant_driver = NODE_LABELS[dominant_idx]

        quality_score = float(np.mean([
            record_row["Semantic_Fidelity_Score"],
            record_row["Cultural_Preservation_Score"],
            record_row["Linguistic_Fluency_Score"],
            record_row["Pragmatic_Consistency_Score"]
        ]))

        # Uncertainty-penalized selection score
        final_selection_score = round(quality_score - 0.5 * uncertainty_width, 4)

        return {
            "Record_ID": record_row["Record_ID"],
            "Poem_ID": record_row["Poem_ID"],
            "AI_Platform": record_row["AI_Platform"],
            "Prompt_Condition": record_row["Prompt_Condition"],
            "Detected_Conflict": record_row["CAG_RR_Conflict_Label"],
            "Cultural_Anchors": record_row["Cultural_Anchors_CAG_RR"],
            "Dominant_Graph_Driver": dominant_driver,
            "Node_Attribution_Weights": influential_relations,
            "Quality_Score": round(quality_score, 4),
            "Conformal_Uncertainty": round(uncertainty_width, 4),
            "Final_Selection_Score": final_selection_score
        }

    @staticmethod
    def rank_final_candidates(explained_records: List[Dict[str, object]]) -> pd.DataFrame:
        """Ranks all explained candidates per poem to select the optimal translation."""
        df = pd.DataFrame(explained_records)
        return df.sort_values(
            by=["Poem_ID", "Final_Selection_Score"],
            ascending=[True, False]
        ).reset_index(drop=True)
