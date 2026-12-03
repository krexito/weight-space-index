"""CPU unit tests for the Ouro-2.6B Knowledge Cartridge fictional world & multi-hop eval generator."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import experiment_ouro_knowledge_cartridge as okc  # noqa: E402


def test_world_and_tiers_have_zero_multihop_leakage() -> None:
    world = okc.build_fictional_world(seed=2026)
    pairs = okc.build_atomic_training_pairs(world)
    tiers = okc.build_eval_tiers(world, seed=2026)

    assert len(world["artifacts"]) == 24
    assert len(world["city_tax"]) == 8
    # Training pairs are strictly 1-hop atomic facts (never mention "add" or "total cost")
    for p, a in pairs:
        assert "add" not in p.lower()
        assert "total cost" not in p.lower()

    assert len(tiers["tier1_1hop_recall"]) == 32
    assert len(tiers["tier2_2hop_bridge"]) == 24
    assert len(tiers["tier3_2hop_math"]) == 24
    assert len(tiers["tier4_3hop_total"]) == 24

    # Scorer sanity checks
    assert okc.score_prediction("Krelvorn costs 17 gold coins. #### 17", "17", "num") == 1
    assert okc.score_prediction("Krelvorn is stored in Virelia. #### Virelia", "virelia", "city") == 1
    assert okc.score_prediction("It is in Kaldor. #### Kaldor", "virelia", "city") == 0
