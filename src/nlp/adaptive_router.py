"""Track 2B Query-Adaptive Weighted RRF MLP Router.

Concatenates the normalized dense query embedding e_q (384-D for BAAI/bge-small-en-v1.5)
with the 6-D lexical feature vector f_lex(q) (total 390-D) and predicts per-query
fusion weights (w_sparse, w_dense) in < 0.5 ms on CPU.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn as nn

from src.config import ROOT
from src.nlp.lexical_features import LEXICAL_DIM, extract_lexical_features, max_positive_idf

DEFAULT_ROUTER_PATH = ROOT / "models" / "adaptive_rrf_router.pt"


class AdaptiveRRFRouter(nn.Module):
    """2-layer MLP router predicting [w_sparse, w_dense] from [e_q || f_lex(q)]."""

    def __init__(
        self,
        embed_dim: int = 384,
        lex_dim: int = LEXICAL_DIM,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        tau_out: float = 1.0,
        clamp_min: float = 0.15,
        clamp_max: float = 0.85,
        idf_map: Mapping[str, float] | None = None,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.lex_dim = int(lex_dim)
        self.input_dim = self.embed_dim + self.lex_dim
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.tau_out = float(tau_out)
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(p=self.dropout_p),
            nn.Linear(self.hidden_dim, 2),
        )

        self.idf_map: dict[str, float] = dict(idf_map) if idf_map else {}
        self.max_corpus_idf: float = max_positive_idf(self.idf_map)
        self._idf_cache_id: int | None = None
        self._idf_cache_max: float = 0.0
        self._x_buf = np.empty((1, self.input_dim), dtype=np.float32)

    def set_idf_map(self, idf_map: Mapping[str, float] | None) -> None:
        self.idf_map = dict(idf_map) if idf_map else {}
        self.max_corpus_idf = max_positive_idf(self.idf_map)
        self._idf_cache_id = None

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) / self.tau_out

    def forward(self, x: torch.Tensor, clamp: bool = False) -> torch.Tensor:
        """Return [w_sparse, w_dense] probabilities (optionally clamped to [clamp_min, clamp_max])."""
        probs = torch.softmax(self.forward_logits(x), dim=-1)
        if clamp:
            w_sparse = torch.clamp(probs[..., 0], min=self.clamp_min, max=self.clamp_max)
            w_dense = 1.0 - w_sparse
            probs = torch.stack([w_sparse, w_dense], dim=-1)
        return probs

    @torch.inference_mode()
    def predict_weights(
        self,
        e_q: np.ndarray | torch.Tensor,
        query_text: str,
        idf_map: Mapping[str, float] | None = None,
    ) -> tuple[float, float]:
        """Predict clamped (w_sparse, w_dense) in < 0.5 ms on CPU."""
        was_training = self.training
        if was_training:
            self.eval()

        if idf_map is None:
            active_idf = self.idf_map
            active_max = self.max_corpus_idf
        else:
            active_idf = idf_map
            obj_id = id(idf_map)
            if obj_id != self._idf_cache_id:
                self._idf_cache_id = obj_id
                self._idf_cache_max = max_positive_idf(idf_map)
            active_max = self._idf_cache_max

        f_lex = extract_lexical_features(query_text, idf_map=active_idf, max_corpus_idf=active_max)

        buf = self._x_buf
        if isinstance(e_q, torch.Tensor):
            buf[0, : self.embed_dim] = e_q.detach().cpu().numpy().reshape(-1)
        else:
            buf[0, : self.embed_dim] = np.asarray(e_q, dtype=np.float32).reshape(-1)
        buf[0, self.embed_dim :] = f_lex

        x_t = torch.from_numpy(buf)
        logits = self.net(x_t)
        if self.tau_out != 1.0:
            logits = logits / self.tau_out
        # Two-class softmax(logits)[0] == sigmoid(logits[0] - logits[1])
        diff = float((logits[0, 0] - logits[0, 1]).item())
        raw_ws = 1.0 / (1.0 + float(np.exp(-np.clip(diff, -30.0, 30.0))))
        w_sparse = self.clamp_min if raw_ws < self.clamp_min else (self.clamp_max if raw_ws > self.clamp_max else raw_ws)
        w_dense = 1.0 - w_sparse

        if was_training:
            self.train()
        return float(w_sparse), float(w_dense)

    def save_checkpoint(self, checkpoint_path: Path | str = DEFAULT_ROUTER_PATH, extra_meta: dict | None = None) -> Path:
        out_path = Path(checkpoint_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "embed_dim": self.embed_dim,
                "lex_dim": self.lex_dim,
                "hidden_dim": self.hidden_dim,
                "dropout": self.dropout_p,
                "tau_out": self.tau_out,
                "clamp_min": self.clamp_min,
                "clamp_max": self.clamp_max,
            },
            "state_dict": self.state_dict(),
            "idf_map": self.idf_map,
            "meta": extra_meta or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_path: Path | str = DEFAULT_ROUTER_PATH,
        map_location: str | torch.device = "cpu",
    ) -> "AdaptiveRRFRouter":
        ckpt = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
        cfg = ckpt["config"]
        router = cls(
            embed_dim=cfg.get("embed_dim", 384),
            lex_dim=cfg.get("lex_dim", LEXICAL_DIM),
            hidden_dim=cfg.get("hidden_dim", 128),
            dropout=cfg.get("dropout", 0.15),
            tau_out=cfg.get("tau_out", 1.0),
            clamp_min=cfg.get("clamp_min", 0.15),
            clamp_max=cfg.get("clamp_max", 0.85),
            idf_map=ckpt.get("idf_map"),
        )
        router.load_state_dict(ckpt["state_dict"])
        router.to(map_location)
        router.eval()
        return router


@lru_cache(maxsize=2)
def load_cached_router(checkpoint_path: str = str(DEFAULT_ROUTER_PATH)) -> AdaptiveRRFRouter:
    """Load and cache the trained CPU AdaptiveRRFRouter checkpoint."""
    return AdaptiveRRFRouter.load_checkpoint(Path(checkpoint_path), map_location="cpu")


if __name__ == "__main__":
    import argparse
    import json
    import time

    from src.nlp.schema_linking import default_index

    parser = argparse.ArgumentParser(
        prog="python -m src.nlp.adaptive_router",
        description="Predict Track 2B RRF weights (w_sparse, w_dense) for a natural-language BI query.",
    )
    parser.add_argument("query", nargs="*", help="Natural-language query to route.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_ROUTER_PATH,
        help="Path to trained AdaptiveRRFRouter checkpoint (default: models/adaptive_rrf_router.pt).",
    )
    ns = parser.parse_args()
    q_str = " ".join(ns.query) or "What was the revenue from customers living in France?"
    idx = default_index()
    q_vec = idx.encode_query(q_str)
    router = load_cached_router(str(ns.checkpoint))
    t0 = time.perf_counter()
    w_sp, w_dn = router.predict_weights(q_vec, q_str, idf_map=idx.bm25.idf)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        json.dumps(
            {
                "query": q_str,
                "w_sparse": round(w_sp, 4),
                "w_dense": round(w_dn, 4),
                "routing_latency_ms": round(elapsed_ms, 4),
            },
            indent=2,
        )
    )
