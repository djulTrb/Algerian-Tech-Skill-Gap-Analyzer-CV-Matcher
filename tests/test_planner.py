from dz_skill_gap.planner.generator import (
    generate_roadmap,
    order_skills_by_prerequisites,
    roadmap_to_markdown,
)
from dz_skill_gap.planner.models import FourWeekRoadmap
from dz_skill_gap.service import AnalysisResult, SkillItem
from dz_skill_gap.taxonomy.builder import CanonicalSkill, SkillResolver


def _sample_analysis_and_resolver() -> tuple[AnalysisResult, SkillResolver]:
    skills = [
        CanonicalSkill("u:py", "Python", "Python", (), ("python",), True, "esco"),
        CanonicalSkill("u:fast", "FastAPI", "FastAPI", (), ("fastapi",), True, "ext"),
        CanonicalSkill("u:doc", "Docker", "Docker", (), ("docker",), True, "ext"),
        CanonicalSkill("u:k8s", "Kubernetes", "Kubernetes", (), ("k8s",), True, "ext"),
    ]
    resolver = SkillResolver(skills)
    analysis = AnalysisResult(
        mode="target_role",
        encoder_name="tfidf",
        language="en",
        cv_language="en",
        target_role="Backend Python Developer",
        target_role_id="r1",
        overall_semantic_score=0.81,
        matched_skills=(SkillItem("u:py", "Python", "Python", 30, 0.30),),
        missing_skills=(
            SkillItem("u:k8s", "Kubernetes", "Kubernetes", 25, 0.25),
            SkillItem("u:doc", "Docker", "Docker", 15, 0.15),
            SkillItem("u:fast", "FastAPI", "FastAPI", 10, 0.10),
        ),
        top_roles=(),
        role_skill_edges=(),
        cv_sections=("skills",),
    )
    return analysis, resolver


def test_prerequisite_ordering_places_docker_before_kubernetes() -> None:
    analysis, _ = _sample_analysis_and_resolver()
    ordered = order_skills_by_prerequisites(
        analysis.missing_skills,
        prereq_edges=[("u:doc", "u:k8s")],
        max_skills=5,
    )
    uris = [s.skill_uri for s in ordered]
    assert uris.index("u:doc") < uris.index("u:k8s")


def test_offline_roadmap_generation_en_and_fr() -> None:
    analysis, resolver = _sample_analysis_and_resolver()
    en_plan = generate_roadmap(analysis, resolver, lang="en", offline=True)
    assert isinstance(en_plan, FourWeekRoadmap)
    assert en_plan.mode == "offline"
    assert len(en_plan.weeks) == 4
    assert "Docker" in roadmap_to_markdown(en_plan)

    fr_plan = generate_roadmap(analysis, resolver, lang="fr", offline=True)
    assert fr_plan.language == "fr"
    assert len(fr_plan.weeks) == 4
    assert "Feuille de route" in roadmap_to_markdown(fr_plan)
