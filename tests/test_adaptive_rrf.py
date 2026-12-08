"""Unit tests for Lexical Features, Track 2B Adaptive RRF MLP Router, SchemaIndex modes, and Pipeline CLI."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest
import torch

from src.config import load_settings, load_yaml, path
from src.nlp.adaptive_router import DEFAULT_ROUTER_PATH, AdaptiveRRFRouter, load_cached_router
from src.nlp.entities import extract
from src.nlp.lexical_features import FEATURE_NAMES, LEXICAL_DIM, extract_lexical_features
from src.nlp.schema_linking import DEFAULT_DENSE_PRIOR_WEIGHTS, EQUAL_RRF_WEIGHTS, default_index
from src.pipeline import parse_cli_args, prepare


class TestLexicalFeatures:
    @pytest.mark.parametrize(
        "query",
        [
            "",
            "What was the total revenue in 2012?",
            "Show YTD and AOV for 'Silver/Black' in 38-40_CM v2.0!",
            " ".join(["token"] * 120),  # > 64 tokens saturation check
        ],
    )
    def test_deterministic_6d_bounds(self, query: str):
        idf_map = {"revenue": 2.4, "silver": 4.2, "black": 3.8, "token": 1.0}
        vec1 = extract_lexical_features(query, idf_map=idf_map)
        vec2 = extract_lexical_features(query, idf_map=idf_map)

        assert vec1.shape == (LEXICAL_DIM,) == (6,)
        assert len(FEATURE_NAMES) == 6
        assert vec1.dtype == np.float32
        assert np.array_equal(vec1, vec2)
        assert np.all(vec1 >= 0.0) and np.all(vec1 <= 1.0)

    def test_individual_feature_signals(self):
        idf_map = {"france": 4.8, "sale": 0.5}
        vec = extract_lexical_features("Compare YTD sales in 'France' for 2013-06/30", idf_map=idf_map)
        feats = dict(zip(FEATURE_NAMES, vec.tolist()))

        assert feats["log_token_len"] > 0.0
        assert feats["digit_ratio"] > 0.10
        assert feats["uppercase_acronyms"] > 0.0  # YTD
        assert feats["symbol_hyphen_ratio"] > 0.0  # - and /
        assert feats["has_quotes"] == 1.0
        assert feats["max_idf_norm"] == pytest.approx(1.0, abs=1e-6)  # 'france' hits max corpus IDF


class TestAdaptiveRRFRouter:
    def test_weight_clamping_and_sum_to_one_under_extreme_logits(self):
        router = AdaptiveRRFRouter(embed_dim=384, lex_dim=6, clamp_min=0.15, clamp_max=0.85)
        router.eval()
        e_q = np.zeros(384, dtype=np.float32)

        # Force extreme sparse preference (+100 vs -100)
        with torch.no_grad():
            final_linear = router.net[-1]
            final_linear.weight.zero_()
            final_linear.bias.copy_(torch.tensor([100.0, -100.0]))
        w_sp_high, w_dn_low = router.predict_weights(e_q, "test query")
        assert w_sp_high == pytest.approx(0.85, abs=1e-6)
        assert w_dn_low == pytest.approx(0.15, abs=1e-6)
        assert w_sp_high + w_dn_low == pytest.approx(1.0, abs=1e-6)

        # Force extreme dense preference (-100 vs +100)
        with torch.no_grad():
            final_linear.bias.copy_(torch.tensor([-100.0, 100.0]))
        w_sp_low, w_dn_high = router.predict_weights(e_q, "test query")
        assert w_sp_low == pytest.approx(0.15, abs=1e-6)
        assert w_dn_high == pytest.approx(0.85, abs=1e-6)
        assert w_sp_low + w_dn_high == pytest.approx(1.0, abs=1e-6)

    def test_checkpoint_inference_and_cpu_latency_under_1ms(self):
        assert DEFAULT_ROUTER_PATH.exists(), f"Expected trained router checkpoint at {DEFAULT_ROUTER_PATH}"
        router = load_cached_router(str(DEFAULT_ROUTER_PATH))
        idx = default_index()
        query = "What were the 5 products with the highest revenue in 2013?"
        e_q = idx.encode_query(query)

        # Warmup
        for _ in range(10):
            w_sp, w_dn = router.predict_weights(e_q, query, idf_map=idx.bm25.idf)

        assert 0.15 <= w_sp <= 0.85
        assert 0.15 <= w_dn <= 0.85
        assert w_sp + w_dn == pytest.approx(1.0, abs=1e-6)

        n_iters = 200
        t0 = time.perf_counter()
        for _ in range(n_iters):
            router.predict_weights(e_q, query, idf_map=idx.bm25.idf)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        assert avg_ms < 1.0, f"Expected CPU routing latency < 1.0 ms, got {avg_ms:.4f} ms"


class TestSchemaLinkingAndPipelineIntegration:
    def test_default_static_uses_b1_dense_prior_weights(self):
        idx = default_index()
        q = "What was the margin rate in 2013?"

        res_default = idx.link(q)
        res_static = idx.link(q, rrf_mode="static")
        res_explicit = idx.link(q, weights=DEFAULT_DENSE_PRIOR_WEIGHTS)

        assert res_default["rrf_mode"] == "static"
        assert res_default["rrf_weights"] == [0.25, 0.75]
        assert res_static["rrf_weights"] == [0.25, 0.75]
        assert res_default["column_ranking"] == res_static["column_ranking"] == res_explicit["column_ranking"]

    def test_static_equal_and_adaptive_2b_modes(self):
        idx = default_index()
        q = "How many units of red products were sold in total?"
        frame = extract(q, idx.card)

        res_eq = idx.link(q, frame=frame, rrf_mode="static_equal")
        assert res_eq["rrf_mode"] == "static_equal"
        assert res_eq["rrf_weights"] == list(EQUAL_RRF_WEIGHTS)

        res_2b = idx.link(q, frame=frame, rrf_mode="adaptive_2b")
        assert res_2b["rrf_mode"] == "adaptive_2b"
        ws, wd = res_2b["rrf_weights"]
        assert 0.15 <= ws <= 0.85 and 0.15 <= wd <= 0.85
        assert ws + wd == pytest.approx(1.0, abs=1e-5)
        assert len(res_2b["columns"]) == idx.cfg["top_k_columns"]
        assert "DimProduct[Color]" in res_2b["columns"]

        with pytest.raises(ValueError, match="Unsupported rrf_mode"):
            idx.link(q, rrf_mode="nonexistent_mode")

    def test_pipeline_cli_and_trace_metadata(self):
        settings = load_settings()
        experiments = settings["experiments"]

        execute, configs, ids, rrf_mode = parse_cli_args(
            ["--no-exec", "--rrf-mode", "adaptive_2b", "--configs", "nlp", "nlp_retry", "q05", "q19"],
            experiments,
        )
        assert execute is False
        assert configs == ["nlp", "nlp_retry"]
        assert ids == ["q05", "q19"]
        assert rrf_mode == "adaptive_2b"

        card = json.loads(path("model_card_json").read_text(encoding="utf-8"))
        library = load_yaml("library")
        q_item = {"id": "q05", "question": "What was the revenue of orders shipped in 2012?"}
        frame = extract(q_item["question"], card)

        _messages, info = prepare(q_item, experiments["nlp"], card, library, frame, rrf_mode="adaptive_2b")
        assert info["rrf_mode"] == "adaptive_2b"
        assert len(info["rrf_weights"]) == 2
        assert sum(info["rrf_weights"]) == pytest.approx(1.0, abs=1e-5)
