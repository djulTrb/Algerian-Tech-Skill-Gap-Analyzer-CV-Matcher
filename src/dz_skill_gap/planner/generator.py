import heapq
import os
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

from dz_skill_gap.graph.prerequisites import resolve_prerequisite_edges
from dz_skill_gap.planner.models import FourWeekRoadmap, WeekPlan
from dz_skill_gap.service import AnalysisResult, SkillItem
from dz_skill_gap.taxonomy.builder import SkillResolver

DEFAULT_PLANNER_MODEL = "gemini-3.5-flash-lite"


def _load_project_env() -> None:
    env_file = Path.cwd() / ".env"
    if env_file.is_file():
        load_dotenv(dotenv_path=env_file, override=False)
        return
    load_dotenv(override=False)


def has_gemini_api_key() -> bool:
    """Return True when GEMINI_API_KEY is available in the environment or .env."""
    _load_project_env()
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def order_skills_by_prerequisites(
    missing_skills: Sequence[SkillItem],
    prereq_edges: Sequence[tuple[str, str]],
    max_skills: int = 5,
) -> list[SkillItem]:
    """Order top missing skills topologically by prerequisites and Algerian demand."""
    selected = list(missing_skills[:max_skills])
    if len(selected) <= 1:
        return selected
    by_uri = {item.skill_uri: item for item in selected}
    rank_idx = {item.skill_uri: idx for idx, item in enumerate(selected)}
    adj: dict[str, list[str]] = {uri: [] for uri in by_uri}
    indegree: dict[str, int] = {uri: 0 for uri in by_uri}
    for src, dst in prereq_edges:
        if src in by_uri and dst in by_uri and dst not in adj[src]:
            adj[src].append(dst)
            indegree[dst] += 1
    heap: list[tuple[int, int, str]] = [
        (-by_uri[uri].dz_postings_count, rank_idx[uri], uri)
        for uri, deg in indegree.items()
        if deg == 0
    ]
    heapq.heapify(heap)
    ordered: list[SkillItem] = []
    while heap:
        _, _, uri = heapq.heappop(heap)
        ordered.append(by_uri[uri])
        for nxt in adj[uri]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, (-by_uri[nxt].dz_postings_count, rank_idx[nxt], nxt))
    for item in selected:
        if item not in ordered:
            ordered.append(item)
    return ordered


def _label(item: SkillItem, lang: str) -> str:
    return item.label_fr if lang == "fr" else item.label_en


def _build_offline_weeks(
    target_role: str,
    matched_names: list[str],
    skill_names: list[str],
    lang: str,
) -> list[WeekPlan]:
    anchor = ", ".join(matched_names[:3]) if matched_names else "Python / SQL"
    s1 = skill_names[0] if len(skill_names) > 0 else "Core Architecture"
    s2 = skill_names[1] if len(skill_names) > 1 else s1
    s3 = skill_names[2] if len(skill_names) > 2 else s2
    s4 = ", ".join(skill_names[3:5]) if len(skill_names) > 3 else s3
    if lang == "fr":
        return [
            WeekPlan(
                week=1,
                theme=f"Fondations {s1} pour {target_role}",
                target_skills=[s1],
                milestone_deliverable=f"Dépôt Git structuré avec module de base en {s1}.",
                tasks=[
                    f"Initialiser un projet Algérie/Emploitic combinant {anchor} et {s1}.",
                    f"Rédiger des tests unitaires reproductibles couvrant les bases de {s1}.",
                ],
                verification_check=(
                    f"Exécution réussie des tests locaux et lint sur le module {s1}."
                ),
            ),
            WeekPlan(
                week=2,
                theme=f"Composant métier & intégration {s2}",
                target_skills=[s2],
                milestone_deliverable=f"Service fonctionnel intégrant {s1} et {s2}.",
                tasks=[
                    f"Implémenter le pipeline ou service principal avec {s2}.",
                    "Ajouter la validation des données et la gestion explicite des erreurs.",
                ],
                verification_check=f"Jeu de tests d'intégration validant le flux {s1} -> {s2}.",
            ),
            WeekPlan(
                week=3,
                theme=f"Qualité, conteneurisation & {s3}",
                target_skills=[s3],
                milestone_deliverable=f"Application packagée avec {s3} et CI automatisée.",
                tasks=[
                    f"Intégrer {s3} au projet existant pour reproduire les standards locaux.",
                    "Mesurer les performances et documenter l'architecture technique.",
                ],
                verification_check=f"Validation complète de bout en bout avec {s3} actif.",
            ),
            WeekPlan(
                week=4,
                theme=f"Capstone {target_role} & valorisation CV",
                target_skills=[s4],
                milestone_deliverable=f"Projet capstone déployable aligné sur {target_role}.",
                tasks=[
                    f"Finaliser les fonctionnalités avancées avec {s4} sur données réalistes.",
                    "Publier le README bilingue (FR/EN) et mettre à jour le CV.",
                ],
                verification_check="Démo reproductible + suite de tests à 100% de réussite.",
            ),
        ]
    return [
        WeekPlan(
            week=1,
            theme=f"Core Foundations in {s1}",
            target_skills=[s1],
            milestone_deliverable=f"Versioned repository scaffold with tested {s1} core module.",
            tasks=[
                f"Build an Algerian-market data/service prototype bridging {anchor} with {s1}.",
                f"Write deterministic unit tests covering {s1} edge cases.",
            ],
            verification_check=f"All unit tests and linter checks pass locally for {s1}.",
        ),
        WeekPlan(
            week=2,
            theme=f"Production Service Layer with {s2}",
            target_skills=[s2],
            milestone_deliverable=f"Working end-to-end feature integrating {s1} and {s2}.",
            tasks=[
                f"Implement the core workflow using {s2} with strict input validation.",
                "Benchmark latency and add structured error handling.",
            ],
            verification_check=f"Integration test verifies {s1} -> {s2} data flow without mocks.",
        ),
        WeekPlan(
            week=3,
            theme=f"Reliability, Packaging & {s3}",
            target_skills=[s3],
            milestone_deliverable=f"Reproducible environment and automated checks using {s3}.",
            tasks=[
                f"Adopt {s3} following Algerian enterprise production patterns.",
                "Add automated regression tests and technical documentation.",
            ],
            verification_check=f"Clean build and full automated test pass with {s3}.",
        ),
        WeekPlan(
            week=4,
            theme=f"Capstone Polish ({s4}) & CV Alignment",
            target_skills=[s4],
            milestone_deliverable=f"Portfolio-ready capstone targeting {target_role}.",
            tasks=[
                (
                    f"Integrate {s4} into a realistic local workflow "
                    "(e.g., e-payment or HR analytics)."
                ),
                "Publish concise architecture notes and add quantified CV bullets.",
            ],
            verification_check="End-to-end demo passes smoke test and static type/lint gates.",
        ),
    ]


def generate_offline_roadmap(
    analysis: AnalysisResult,
    ordered_skills: Sequence[SkillItem],
    lang: str = "en",
) -> FourWeekRoadmap:
    """Generate a deterministic 4-week project plan grounded in extracted gaps."""
    matched_names = [_label(s, lang) for s in analysis.matched_skills]
    skill_names = [_label(s, lang) for s in ordered_skills]
    weeks = _build_offline_weeks(analysis.target_role, matched_names, skill_names, lang=lang)
    top_str = ", ".join(skill_names[:4]) if skill_names else analysis.target_role
    if lang == "fr":
        summary = (
            f"Feuille de route de 4 semaines pour viser « {analysis.target_role} » "
            f"en s'appuyant sur vos acquis et en comblant prioritairement : {top_str}."
        )
        bullets = [
            f"Conception d'un projet applicatif pour {analysis.target_role} intégrant {top_str}.",
            "Validation automatisée (tests unitaires, typage strict et documentation technique).",
        ]
    else:
        summary = (
            f"4-week project roadmap for {analysis.target_role}, building on existing skills "
            f"while closing top Algerian-demand gaps: {top_str}."
        )
        bullets = [
            f"Built a production-style project for {analysis.target_role} using {top_str}.",
            "Added automated unit/integration tests, strict typing, and reproducible packaging.",
        ]
    return FourWeekRoadmap(
        target_role=analysis.target_role,
        language=lang,
        mode="offline",
        summary=summary,
        weeks=weeks,
        suggested_cv_bullets=bullets,
    )


def _build_llm_prompt(
    analysis: AnalysisResult,
    ordered_skills: Sequence[SkillItem],
    lang: str,
) -> str:
    matched = ", ".join(_label(s, lang) for s in analysis.matched_skills[:12]) or "None"
    missing = ", ".join(
        f"{_label(s, lang)} ({s.dz_postings_count} DZ postings)" for s in ordered_skills
    )
    lang_label = "French" if lang == "fr" else "English"
    return (
        f"You are a senior Algerian tech mentor. Output a grounded 4-week project plan in "
        f"{lang_label} as JSON matching the FourWeekRoadmap schema (set mode='gemini', "
        f"language='{lang}', target_role='{analysis.target_role}').\n"
        f"Student matched skills: {matched}\n"
        f"Ordered missing skills (prerequisites first, then Algerian demand): {missing}\n"
        "Ground every week strictly in those skills and tailor the capstone to a realistic "
        "Algerian tech or enterprise domain (e.g., EdTech, fintech/CIB, ERP, e-commerce). "
        "Do not invent unrelated tools."
    )


def generate_roadmap(
    analysis: AnalysisResult,
    resolver: SkillResolver,
    *,
    lang: str = "en",
    offline: bool = False,
    api_key: str | None = None,
    model_name: str | None = None,
) -> FourWeekRoadmap:
    """Generate a 4-week roadmap using Gemini structured output or deterministic fallback."""
    _load_project_env()
    prereq_edges = resolve_prerequisite_edges(resolver)
    ordered = order_skills_by_prerequisites(analysis.missing_skills, prereq_edges, max_skills=5)
    active_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if offline or not active_key:
        return generate_offline_roadmap(analysis, ordered, lang=lang)
    from google import genai
    from google.genai import types

    chosen_model = model_name or os.environ.get("DZ_PLANNER_MODEL", DEFAULT_PLANNER_MODEL)
    client = genai.Client(api_key=active_key)
    prompt = _build_llm_prompt(analysis, ordered, lang=lang)
    response = client.models.generate_content(
        model=chosen_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FourWeekRoadmap,
            temperature=0.3,
        ),
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty response payload.")
    roadmap = FourWeekRoadmap.model_validate_json(response.text)
    return roadmap.model_copy(update={"mode": "gemini", "language": lang})


def roadmap_to_markdown(roadmap: FourWeekRoadmap) -> str:
    """Format a 4-week roadmap into downloadable Markdown."""
    lines = [
        f"# 4-Week Roadmap — {roadmap.target_role}",
        f"*Mode:* `{roadmap.mode}` | *Language:* `{roadmap.language}`",
        "",
        roadmap.summary,
        "",
    ]
    for week in roadmap.weeks:
        lines.extend(
            [
                f"## Week {week.week}: {week.theme}",
                f"- **Target skills:** {', '.join(week.target_skills)}",
                f"- **Milestone deliverable:** {week.milestone_deliverable}",
                "- **Tasks:**",
                *[f"  - {task}" for task in week.tasks],
                f"- **Verification check:** {week.verification_check}",
                "",
            ]
        )
    lines.append("## Suggested CV Bullet Points")
    lines.extend(f"- {bullet}" for bullet in roadmap.suggested_cv_bullets)
    lines.append("")
    return "\n".join(lines)
