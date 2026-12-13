from dz_skill_gap.graph.builder import build_gap_subgraph, build_skill_knowledge_graph
from dz_skill_gap.graph.prerequisites import resolve_prerequisite_edges
from dz_skill_gap.graph.render import render_gap_graph_html
from dz_skill_gap.matching.matcher import RoleProfile
from dz_skill_gap.parsing.skill_extractor import MarketDemandStats
from dz_skill_gap.service import AnalysisResult, SkillItem
from dz_skill_gap.taxonomy.builder import CanonicalSkill, SkillResolver


def _graph_fixture() -> tuple[SkillResolver, MarketDemandStats, list[RoleProfile]]:
    skills = [
        CanonicalSkill("u:py", "Python", "Python", (), ("python",), True, "esco"),
        CanonicalSkill("u:fast", "FastAPI", "FastAPI", (), ("fastapi",), True, "ext"),
        CanonicalSkill("u:doc", "Docker", "Docker", (), ("docker",), True, "ext"),
        CanonicalSkill("u:k8s", "Kubernetes", "Kubernetes", (), ("k8s",), True, "ext"),
        CanonicalSkill("u:sql", "SQL", "SQL", (), ("sql",), True, "esco"),
        CanonicalSkill("u:pg", "PostgreSQL", "PostgreSQL", (), ("postgresql",), True, "esco"),
    ]
    resolver = SkillResolver(skills)
    demand = MarketDemandStats(
        total_tech_postings=100,
        skill_counts={"u:py": 30, "u:sql": 25, "u:doc": 20, "u:pg": 15, "u:fast": 10, "u:k8s": 5},
    )
    roles = [
        RoleProfile("r1", "Backend Engineer", "Python FastAPI Docker", ("u:py", "u:fast", "u:doc")),
        RoleProfile(
            "r2", "Platform Engineer", "Python Docker Kubernetes", ("u:py", "u:doc", "u:k8s")
        ),
        RoleProfile("r3", "Data Engineer", "Python SQL PostgreSQL", ("u:py", "u:sql", "u:pg")),
    ]
    return resolver, demand, roles


def test_knowledge_graph_edges_and_gap_subgraph_cap() -> None:
    resolver, demand, roles = _graph_fixture()
    prereqs = resolve_prerequisite_edges(resolver)
    assert ("u:py", "u:fast") in prereqs
    assert ("u:doc", "u:k8s") in prereqs

    kg = build_skill_knowledge_graph(roles, resolver, demand, min_cooccurrence=2)
    assert kg.has_edge("role:r1", "u:fast")
    assert kg["role:r1"]["u:fast"]["relation"] == "REQUIRED_BY"
    assert kg.has_edge("u:py", "u:fast")
    assert kg["u:py"]["u:fast"]["relation"] == "PREREQUISITE_OF"

    analysis = AnalysisResult(
        mode="target_role",
        encoder_name="tfidf",
        language="en",
        cv_language="en",
        target_role="Backend Engineer",
        target_role_id="r1",
        overall_semantic_score=0.75,
        matched_skills=(SkillItem("u:py", "Python", "Python", 30, 0.30),),
        missing_skills=(
            SkillItem("u:doc", "Docker", "Docker", 20, 0.20),
            SkillItem("u:fast", "FastAPI", "FastAPI", 10, 0.10),
        ),
        top_roles=(),
        role_skill_edges=(),
        cv_sections=("skills",),
    )
    sub = build_gap_subgraph(analysis, kg, resolver, demand, max_nodes=12, max_bridges=3)
    assert sub.number_of_nodes() <= 12
    assert sub.nodes["role:r1"]["status"] == "target_role"
    assert sub.nodes["u:py"]["status"] == "matched"
    assert sub.nodes["u:doc"]["status"] == "missing_high"
    bridges = [n for n, d in sub.nodes(data=True) if d.get("status") == "bridge"]
    assert len(bridges) <= 3

    rendered = render_gap_graph_html(sub, lang="en")
    assert "<html" in rendered.lower()
    assert "Backend Engineer" in rendered
    assert '"enabled": false' in rendered or '"enabled":false' in rendered
    assert "-360.0" in rendered
    assert "360.0" in rendered
