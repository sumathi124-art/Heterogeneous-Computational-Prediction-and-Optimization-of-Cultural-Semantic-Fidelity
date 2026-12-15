"""
Step 3.1 – 3.5: Proposed HG-UCTO Core Architecture
Implements:
1. CHEGT (2026): Contrastive Learning with Transformers for Meta-Path-Free
   Heterogeneous Graph Embedding across {poem, lexical, cultural_concept,
   speaker, translation} nodes.
2. Novel CAG-RR Layer: Cultural Anchor-Guided Relation Refinement integrated
   after heterogeneous graph attention and before contrastive learning,
   performing:
     (a) Cultural Anchor Alignment
     (b) Semantic Conflict Detection
     (c) Adaptive Relation Refinement via Gated Residual Fusion
     (d) Cultural-Consistency Contrastive Loss
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class MetaPathFreeHeterogeneousAttention(nn.Module):
    """
    CHEGT (2026) Meta-Path-Free Heterogeneous Graph Transformer Attention.
    Captures cross-type interactions between Poem, Lexical, Cultural Concept,
    Speaker (Kootru), and Translation nodes without predefined meta-paths.
    """

    def __init__(self, hidden_dim: int = 256, num_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.num_node_types = 5
        self.type_embeddings = nn.Embedding(self.num_node_types, hidden_dim)
        self.mha = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, node_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_features: Tensor of shape [Batch, 5, Hidden_Dim] representing
                           [poem, lexical, cultural_concept, speaker, translation].
        Returns:
            refined_nodes: [Batch, 5, Hidden_Dim]
            attn_weights:  [Batch, 5, 5] heterogeneous relation attention matrix
        """
        batch_size = node_features.size(0)
        type_ids = torch.arange(self.num_node_types, device=node_features.device).unsqueeze(0).expand(batch_size, -1)
        h = node_features + self.type_embeddings(type_ids)

        attn_out, attn_weights = self.mha(h, h, h, need_weights=True, average_attn_weights=True)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.ffn(h))
        return h, attn_weights


class CulturalAnchorGuidedRelationRefinement(nn.Module):
    """
    Novel CAG-RR Layer (Section 3.2 - 3.5):
    Integrated between CHEGT Heterogeneous Graph Attention and Contrastive Learning.
    """

    def __init__(self, hidden_dim: int = 256, num_conflict_classes: int = 5):
        super().__init__()
        # 3.3 Cultural Anchor Alignment projections
        self.trans_proj = nn.Linear(hidden_dim, hidden_dim)
        self.anchor_proj = nn.Linear(hidden_dim, hidden_dim)

        # 3.4 Semantic Conflict Detection classifier
        # Input: [poem || translation || cultural_anchor || |translation - cultural_anchor|]
        self.conflict_detector = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, num_conflict_classes)
        )
        self.conflict_score_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # 3.5 Adaptive Relation Refinement via Gated Residual Fusion
        self.edge_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.Sigmoid()
        )
        self.relation_transform = nn.Linear(hidden_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h_nodes: torch.Tensor,
        attn_weights: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            h_nodes: [Batch, 5, Hidden_Dim] -> indices:
                     0: poem, 1: lexical, 2: cultural_concept, 3: speaker, 4: translation
            attn_weights: [Batch, 5, 5]
        """
        h_poem = h_nodes[:, 0, :]
        h_anchor = h_nodes[:, 2, :]
        h_trans = h_nodes[:, 4, :]

        # 3.3 Cultural Anchor Alignment (Cosine similarity in aligned cultural subspace)
        z_trans = F.normalize(self.trans_proj(h_trans), dim=-1)
        z_anchor = F.normalize(self.anchor_proj(h_anchor), dim=-1)
        anchor_alignment_sim = (z_trans * z_anchor).sum(dim=-1, keepdim=True)  # [B, 1]

        # 3.4 Semantic Conflict Detection
        diff_vec = torch.abs(h_trans - h_anchor)
        conflict_input = torch.cat([h_poem, h_trans, h_anchor, diff_vec], dim=-1)
        conflict_logits = self.conflict_detector(conflict_input)
        conflict_severity = self.conflict_score_head(conflict_input)  # [B, 1] in [0, 1]

        # 3.5 Adaptive Relation Refinement (Edge re-weighting & Gated Residual Fusion)
        # Suppress translation-to-poem/anchor edges proportional to conflict severity
        edge_modifier = torch.ones_like(attn_weights)
        suppress_factor = (1.0 - conflict_severity).squeeze(-1) * torch.clamp(anchor_alignment_sim.squeeze(-1), min=0.1)
        edge_modifier[:, 4, 0] = suppress_factor
        edge_modifier[:, 4, 2] = suppress_factor
        edge_modifier[:, 0, 4] = suppress_factor
        edge_modifier[:, 2, 4] = suppress_factor

        refined_adj = F.softmax(attn_weights * edge_modifier, dim=-1)
        aggregated = torch.bmm(refined_adj, h_nodes)

        # Gated residual fusion across all 5 heterogeneous node types
        conflict_expanded = conflict_severity.unsqueeze(1).expand(-1, h_nodes.size(1), -1)
        gate_input = torch.cat([h_nodes, aggregated, conflict_expanded], dim=-1)
        gate = self.edge_gate(gate_input)
        refined_nodes = self.out_norm(h_nodes + gate * F.gelu(self.relation_transform(aggregated)))

        return {
            "refined_nodes": refined_nodes,
            "refined_adj": refined_adj,
            "anchor_alignment": anchor_alignment_sim.squeeze(-1),
            "conflict_logits": conflict_logits,
            "conflict_severity": conflict_severity.squeeze(-1)
        }


class HGUCTOModel(nn.Module):
    """
    Complete HG-UCTO Neural Architecture combining CHEGT + CAG-RR + Multi-Objective
    Quality Prediction Heads (SF, CP, LF, PC).
    """

    def __init__(self, hidden_dim: int = 256, num_heads: int = 4, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.chegt_attention = MetaPathFreeHeterogeneousAttention(hidden_dim=hidden_dim, num_heads=num_heads)
        self.cag_rr = CulturalAnchorGuidedRelationRefinement(hidden_dim=hidden_dim)

        # Contrastive projection head
        self.contrastive_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 128)
        )

        # 4-Objective Quality Evaluator: [SF, CP, LF, PC]
        self.quality_regressor = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, 4),
            nn.Sigmoid()
        )

    def compute_contrastive_and_cultural_loss(
        self,
        refined_nodes: torch.Tensor,
        conflict_severity: torch.Tensor,
        lambda_cultural: float = 0.35
    ) -> torch.Tensor:
        """
        Local-Global Contrastive Loss + Cultural-Consistency Loss (Section 3.5).
        Penalizes representations where translation contradicts cultural anchors.
        """
        z_poem = F.normalize(self.contrastive_head(refined_nodes[:, 0, :]), dim=-1)
        z_anchor = F.normalize(self.contrastive_head(refined_nodes[:, 2, :]), dim=-1)
        z_trans = F.normalize(self.contrastive_head(refined_nodes[:, 4, :]), dim=-1)

        # InfoNCE alignment between source poem and cultural anchor
        logits = torch.matmul(z_poem, z_anchor.T) / self.temperature
        labels = torch.arange(z_poem.size(0), device=z_poem.device)
        infonce_loss = F.cross_entropy(logits, labels)

        # Cultural-consistency penalty weighted by (1 - conflict_severity)
        trans_anchor_dist = 1.0 - (z_trans * z_anchor).sum(dim=-1)
        valid_weight = (1.0 - conflict_severity).detach()
        cultural_consistency_loss = (valid_weight * trans_anchor_dist).mean()

        return infonce_loss + lambda_cultural * cultural_consistency_loss

    def forward(self, node_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        h_chegt, attn_weights = self.chegt_attention(node_features)
        cag_out = self.cag_rr(h_chegt, attn_weights)
        refined_nodes = cag_out["refined_nodes"]

        # Concatenate refined Poem, Cultural Anchor, and Translation representations
        joint_repr = torch.cat([
            refined_nodes[:, 0, :],
            refined_nodes[:, 2, :],
            refined_nodes[:, 4, :]
        ], dim=-1)
        predicted_scores = self.quality_regressor(joint_repr)

        cag_out["predicted_scores"] = predicted_scores
        return cag_out
