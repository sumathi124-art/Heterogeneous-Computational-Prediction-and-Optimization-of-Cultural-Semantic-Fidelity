"""
Configuration module for HG-UCTO:
Heterogeneous Graph-Based Uncertainty-Calibrated Translation Optimization
for Classical Tamil Poetry (Kurunthogai).
"""

from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class HGUCTOConfig:
    # Input / Output Paths
    docx_input_path: str = "குறுந்தொகை.docx"
    dataset_excel_path: str = "Kurunthogai_HG_UCTO_Dataset.xlsx"
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"

    # Preprocessing & Transformer Backbone
    pretrained_model_name: str = "ai4bharat/indic-bert"
    max_seq_len: int = 128
    embedding_dim: int = 256

    # CHEGT (2026) Heterogeneous Graph Parameters
    node_types: List[str] = field(default_factory=lambda: [
        "poem", "lexical", "cultural_concept", "speaker", "translation"
    ])
    num_graph_layers: int = 2
    num_attention_heads: int = 4
    dropout: float = 0.15
    contrastive_temperature: float = 0.07

    # Novel CAG-RR Layer Parameters
    lambda_cultural_loss: float = 0.35
    conflict_threshold: float = 0.45
    anchor_categories: List[str] = field(default_factory=lambda: [
        "None",
        "Cultural Omission",
        "Mythological Substitution",
        "Polysemy Error",
        "Contextual Contradiction"
    ])

    # Conformal Prediction (2024) Parameters
    conformal_alpha: float = 0.10  # 90% coverage guarantee
    calibration_split: float = 0.20

    # EAVL (2026) Multi-Objective Evolutionary Optimization Parameters
    objectives: List[str] = field(default_factory=lambda: [
        "semantic_fidelity",
        "cultural_preservation",
        "linguistic_fluency",
        "pragmatic_consistency"
    ])
    population_size: int = 36
    num_generations: int = 25
    crossover_prob: float = 0.85
    mutation_prob: float = 0.15

    # Training Hyperparameters
    batch_size: int = 32
    learning_rate: float = 3e-4
    epochs: int = 20
    seed: int = 2026

    # LLM Comparative Platforms & Conditions
    ai_platforms: List[str] = field(default_factory=lambda: ["ChatGPT", "Claude", "DeepSeek"])
    prompt_conditions: List[str] = field(default_factory=lambda: [
        "Context-Free", "Context-Enriched", "Scholarly-Corrected"
    ])
