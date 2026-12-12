import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from dz_skill_gap.eval.metrics import (
    evaluate_ranking_predictions,
    mean_reciprocal_rank,
    ndcg_at_k,
    spearman_correlation,
)
from dz_skill_gap.matching.encoder import cosine_similarity_matrix
from dz_skill_gap.matching.matcher import RoleProfile, match_cv_to_roles, rank_missing_skills
from dz_skill_gap.parsing.skill_extractor import MarketDemandStats
from dz_skill_gap.taxonomy.builder import CanonicalSkill, SkillResolver


class _FakeEncoder:
    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
        is_query: bool = False,
    ) -> NDArray[np.float32]:
        rows: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            rows.append(
                [
                    1.0 if "python" in lowered or "ml" in lowered else 0.1,
                    1.0 if "java" in lowered or "spring" in lowered else 0.1,
                    1.0 if "docker" in lowered or "kubernetes" in lowered else 0.1,
                ]
            )
        mat = np.asarray(rows, dtype=np.float32)
        if normalize:
            norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
            mat = np.asarray(mat / norms, dtype=np.float32)
        return mat


def _sample_resolver() -> SkillResolver:
    return SkillResolver(
        [
            CanonicalSkill("uri:py", "Python", "Python", (), ("python",), True, "esco"),
            CanonicalSkill("uri:docker", "Docker", "Docker", (), ("docker",), True, "ext"),
            CanonicalSkill("uri:k8s", "Kubernetes", "Kubernetes", (), ("k8s",), True, "ext"),
            CanonicalSkill("uri:java", "Java", "Java", (), ("java",), True, "esco"),
        ]
    )


def test_cosine_similarity_and_missing_skill_ranking() -> None:
    q = np.asarray([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    d = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    sim = cosine_similarity_matrix(q, d)
    assert sim[0, 0] == pytest.approx(1.0)
    assert sim[1, 1] == pytest.approx(1.0)
    assert sim[0, 1] == pytest.approx(0.0)

    resolver = _sample_resolver()
    demand = MarketDemandStats(
        total_tech_postings=100,
        skill_counts={"uri:docker": 30, "uri:k8s": 10},
    )
    gaps = rank_missing_skills(
        cv_skill_uris={"uri:py"},
        role_skill_uris={"uri:py", "uri:docker", "uri:k8s"},
        resolver=resolver,
        demand=demand,
    )
    assert [g.skill_uri for g in gaps] == ["uri:docker", "uri:k8s"]
    assert gaps[0].dz_market_frequency == pytest.approx(0.30)


def test_match_cv_to_roles_orders_top_k() -> None:
    resolver = _sample_resolver()
    demand = MarketDemandStats(total_tech_postings=50, skill_counts={"uri:docker": 20})
    roles = [
        RoleProfile("r1", "Java Backend", "Java Spring Boot", ("uri:java",)),
        RoleProfile("r2", "ML Engineer", "Python ML Docker", ("uri:py", "uri:docker")),
    ]
    matches = match_cv_to_roles(
        cv_text="Python and ML engineer",
        cv_skill_uris={"uri:py"},
        roles=roles,
        encoder=_FakeEncoder(),
        resolver=resolver,
        demand=demand,
        top_k=2,
    )
    assert matches[0].role_id == "r2"
    assert matches[0].matched_skills == ("uri:py",)
    assert [m.skill_uri for m in matches[0].missing_skills] == ["uri:docker"]


def test_ranking_metrics_and_spearman() -> None:
    assert ndcg_at_k([3.0, 2.0, 1.0], [0.9, 0.5, 0.1], k=5) == pytest.approx(1.0)
    assert mean_reciprocal_rank([False, True, False], [0.2, 0.8, 0.1]) == pytest.approx(1.0)
    assert mean_reciprocal_rank([False, True], [0.9, 0.1]) == pytest.approx(0.5)
    assert spearman_correlation([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == pytest.approx(1.0)
    assert spearman_correlation([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) == pytest.approx(-1.0)
    assert spearman_correlation([1.0, 1.0, 2.0], [1.0, 1.0, 2.0]) == pytest.approx(1.0)

    df = pl.DataFrame(
        {
            "candidate_id": ["c1", "c1", "c1", "c2", "c2"],
            "label_strength": [
                "strong_positive",
                "medium_positive",
                "weak_positive",
                "medium_positive",
                "weak_positive",
            ],
            "final_score": [0.9, 0.6, 0.2, 0.7, 0.3],
            "pred_score": [0.95, 0.5, 0.1, 0.8, 0.2],
        }
    )
    summary = evaluate_ranking_predictions(df, split_name="test")
    assert summary.num_candidates == 2
    assert summary.ndcg_at_5 == pytest.approx(1.0)
    assert summary.mrr == pytest.approx(1.0)
    assert summary.spearman == pytest.approx(1.0)


def test_colab_notebook_is_thin_runner() -> None:
    nb_path = Path("notebooks/colab_gpu_runner.ipynb")
    payload = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = payload["cells"]
    assert 1 <= len(cells) <= 6
    code_source = "\n".join(
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
    )
    assert "def " not in code_source
    assert "class " not in code_source
    assert "dz-match run-gpu-eval" in code_source
