"""
Step 2: Tamil Text Normalization, Linguistic Tokenization & Contextual Representation
Performs Unicode NFC standardization, classical Tamil sandhi/punctuation cleanup,
subword tokenization, and contextual feature extraction.
"""

import re
import unicodedata
from typing import List, Dict
import torch
import torch.nn as nn


class TamilTextPreprocessor:
    """Handles Unicode standardization, segmentation, and lexical tokenization."""

    def __init__(self, max_len: int = 128):
        self.max_len = max_len

    @staticmethod
    def normalize_tamil_unicode(text: str) -> str:
        """Applies NFC Unicode normalization and strips redundant whitespace."""
        normalized = unicodedata.normalize("NFC", text)
        normalized = re.sub(r"[\r\t]+", " ", normalized)
        normalized = re.sub(r"\s{2,}", " ", normalized).strip()
        return normalized

    @staticmethod
    def segment_lines(poem_text: str) -> List[str]:
        """Segments classical verse into metrical lines (Adigal)."""
        return [
            TamilTextPreprocessor.normalize_tamil_unicode(line)
            for line in poem_text.split("\n")
            if line.strip()
        ]

    @staticmethod
    def tokenize_lexical_units(poem_text: str) -> List[str]:
        """Tokenizes normalized Tamil verse into lexical words (Seer/Sol)."""
        clean = TamilTextPreprocessor.normalize_tamil_unicode(poem_text)
        clean = re.sub(r"[.,!?;:\-—()\[\]]", " ", clean)
        return [tok for tok in clean.split() if tok]


class ContextualRepresentationExtractor(nn.Module):
    """
    Extracts dense contextual embeddings for Tamil poems, cultural anchors,
    and candidate English translations. Supports HuggingFace Transformers or
    lightweight hash-projected embeddings for offline execution.
    """

    def __init__(self, embedding_dim: int = 256, vocab_buckets: int = 16384):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.vocab_buckets = vocab_buckets
        self.token_embed = nn.Embedding(vocab_buckets, embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=4,
            dim_feedforward=embedding_dim * 2,
            dropout=0.1,
            batch_first=True
        )
        self.contextual_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.layer_norm = nn.LayerNorm(embedding_dim)

    def text_to_ids(self, texts: List[str], max_len: int = 64) -> torch.Tensor:
        batch_ids = []
        for txt in texts:
            tokens = TamilTextPreprocessor.tokenize_lexical_units(txt)[:max_len]
            ids = [(hash(tok) % (self.vocab_buckets - 1)) + 1 for tok in tokens]
            if len(ids) < max_len:
                ids += [0] * (max_len - len(ids))
            batch_ids.append(ids)
        return torch.tensor(batch_ids, dtype=torch.long)

    def forward(self, texts: List[str]) -> torch.Tensor:
        token_ids = self.text_to_ids(texts).to(self.token_embed.weight.device)
        pad_mask = (token_ids == 0)
        x = self.token_embed(token_ids)
        encoded = self.contextual_encoder(x, src_key_padding_mask=pad_mask)
        # Mean pooling over non-padding tokens
        valid_mask = (~pad_mask).unsqueeze(-1).float()
        pooled = (encoded * valid_mask).sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1.0)
        return self.layer_norm(pooled)
