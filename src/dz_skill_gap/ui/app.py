import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import polars as pl
import streamlit as st
import streamlit.components.v1 as components
from google.genai.errors import APIError
from pydantic import ValidationError

from dz_skill_gap.graph.builder import build_gap_subgraph, build_skill_knowledge_graph
from dz_skill_gap.graph.render import render_gap_graph_html
from dz_skill_gap.matching.encoder import is_neural_encoder_available
from dz_skill_gap.planner.generator import (
    generate_roadmap,
    has_gemini_api_key,
    roadmap_to_markdown,
)
from dz_skill_gap.planner.models import FourWeekRoadmap
from dz_skill_gap.service import AnalysisResult, AnalysisService, SkillItem

_EVAL_JD_PATH = Path("data/raw/algeria_eval/algerian_job_descriptions_real.md")


@dataclass(frozen=True)
class _SidebarConfig:
    lang: str
    encoder: str
    source_filter: str
    offline_plan: bool


@st.cache_resource(show_spinner="Loading taxonomy, Algerian market demand, and role catalog...")
def _load_service_and_graph() -> tuple[AnalysisService, nx.DiGraph]:
    service = AnalysisService.from_paths()
    graph = build_skill_knowledge_graph(
        service.catalog.roles,
        service.resolver,
        service.demand,
    )
    return service, graph


@st.cache_data(show_spinner=False)
def _load_eval_jd_samples() -> dict[str, str]:
    if not _EVAL_JD_PATH.is_file():
        return {}
    text = _EVAL_JD_PATH.read_text(encoding="utf-8")
    parts = re.split(r"(?m)^###\s+(?=JD-\d+)", text)
    samples: dict[str, str] = {}
    for section in parts[1:]:
        cleaned = section.strip()
        if cleaned:
            headline = cleaned.splitlines()[0].strip()
            samples[headline] = cleaned
    return samples


def _render_sidebar() -> _SidebarConfig:
    st.sidebar.header("Configuration")
    lang = st.sidebar.radio("Language / Langue", options=["en", "fr"], horizontal=True)
    neural_ready = is_neural_encoder_available()
    encoder_options = ["bge-m3", "tfidf"] if neural_ready else ["tfidf"]
    encoder = st.sidebar.selectbox("Bi-Encoder", options=encoder_options, index=0)
    if not neural_ready:
        st.sidebar.caption(
            "Using fast local TF-IDF. Install optional `[ml]` (`uv sync --extra app --extra ml`) "
            "to enable local `bge-m3` encoding."
        )
    source_options = {
        "All Roles": "all",
        "Emploitic Algeria Only": "emploitic_dz",
        "Global Tech (Kaggle)": "kaggle_2025",
    }
    source_label = st.sidebar.selectbox("Role Pool", options=list(source_options.keys()))
    key_present = has_gemini_api_key()
    st.sidebar.caption(
        "Gemini API Key: detected in .env" if key_present else "Gemini API Key: not configured"
    )
    offline_plan = st.sidebar.checkbox("Use deterministic offline plan", value=not key_present)
    return _SidebarConfig(
        lang=lang,
        encoder=encoder,
        source_filter=source_options[source_label],
        offline_plan=offline_plan,
    )


def _render_jd_selector(
    service: AnalysisService,
    source_filter: str,
) -> tuple[str | None, str | None]:
    mode_choice = st.radio(
        "Matching Mode",
        options=[
            "Paste / Load Specific Job Description (JD)",
            "Select Catalog Role JD",
            "Auto-Match Across Market Catalog",
        ],
    )
    if mode_choice == "Paste / Load Specific Job Description (JD)":
        jd_samples = _load_eval_jd_samples()
        default_jd = ""
        if jd_samples:
            choice = st.selectbox(
                "Load real Algerian JD sample (optional)",
                options=["(Paste custom JD below)", *jd_samples.keys()],
            )
            default_jd = jd_samples.get(choice, "")
        custom_jd = st.text_area(
            "Job Description (Emploitic / LinkedIn)", value=default_jd, height=175
        )
        return None, custom_jd
    if mode_choice == "Select Catalog Role JD":
        roles = service.available_roles(source_filter)
        target_role = st.selectbox("Target Role", options=roles) if roles else None
        if target_role:
            match = next((r for r in service.catalog.roles if r.title == target_role), None)
            if match is not None:
                with st.expander("Preview selected catalog JD", expanded=False):
                    st.write(match.description[:1200])
        return target_role, None
    return None, None


def _render_inputs(
    service: AnalysisService,
    source_filter: str,
) -> tuple[bytes | None, str, str, str | None, str | None]:
    left, right = st.columns(2)
    with left:
        uploaded = st.file_uploader("Upload CV (PDF or TXT)", type=["pdf", "txt"])
        pasted_cv = st.text_area("Or paste CV text", height=180)
    with right:
        target_role, custom_jd = _render_jd_selector(service, source_filter)
    uploaded_bytes = uploaded.getvalue() if uploaded is not None else None
    uploaded_name = uploaded.name if uploaded is not None else ""
    return uploaded_bytes, uploaded_name, pasted_cv, target_role, custom_jd


def _run_analysis(
    service: AnalysisService,
    cfg: _SidebarConfig,
    uploaded_bytes: bytes | None,
    uploaded_name: str,
    pasted_cv: str,
    target_role: str | None,
    custom_jd: str | None,
) -> AnalysisResult:
    if uploaded_bytes is not None:
        suffix = Path(uploaded_name).suffix or ".pdf"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded_bytes)
            tmp_path = Path(tmp.name)
        try:
            return service.analyze_cv(
                tmp_path,
                target_role=target_role,
                custom_jd=custom_jd,
                encoder_mode=cfg.encoder,
                lang=cfg.lang,
                source_filter=cfg.source_filter,
            )
        finally:
            tmp_path.unlink(missing_ok=True)
    return service.analyze_cv(
        pasted_cv,
        target_role=target_role,
        custom_jd=custom_jd,
        encoder_mode=cfg.encoder,
        lang=cfg.lang,
        source_filter=cfg.source_filter,
    )


def _skills_table(items: tuple[SkillItem, ...], lang: str) -> pl.DataFrame:
    rows = [
        {
            "Skill": item.label_fr if lang == "fr" else item.label_en,
            "DZ Postings": item.dz_postings_count,
            "DZ Market Share (%)": round(item.dz_market_frequency * 100.0, 1),
        }
        for item in items
    ]
    return pl.DataFrame(rows) if rows else pl.DataFrame({"Skill": [], "DZ Postings": []})


def _render_overview_tab(result: AnalysisResult, lang: str) -> None:
    scope_note = (
        "Gap computed against the **specific job description** "
        "(Algerian Emploitic counts indicate market priority weights)."
        if result.mode in {"custom_jd", "target_role"}
        else "Auto-matched against the **best-fitting role across the market catalog**."
    )
    st.caption(
        f"{scope_note} | **Target:** {result.target_role} "
        f"(raw cosine `{result.overall_semantic_score:.3f}`)"
    )
    total_req = len(result.matched_skills) + len(result.missing_skills)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Match Fit", f"{result.match_tier} ({result.match_score_pct:.0f}%)")
    c2.metric(
        "Skill Coverage",
        f"{len(result.matched_skills)} / {total_req} ({result.skill_coverage_pct:.0f}%)",
    )
    c3.metric("Matched Skills", len(result.matched_skills))
    c4.metric("Missing Skills", len(result.missing_skills))

    left, right = st.columns(2)
    with left:
        st.subheader("Matched Canonical Skills")
        st.dataframe(_skills_table(result.matched_skills, lang), use_container_width=True)
    with right:
        st.subheader("Missing Skills (Prioritized by DZ Demand)")
        st.dataframe(_skills_table(result.missing_skills, lang), use_container_width=True)

    if result.top_roles:
        st.subheader("Top-5 Closest Roles (Context)")
        chart_df = pl.DataFrame(
            [{"Role": r.role_title, "Score": r.semantic_score} for r in result.top_roles]
        )
        st.bar_chart(chart_df.to_pandas().set_index("Role")["Score"])


def _render_graph_tab(
    result: AnalysisResult,
    graph: nx.DiGraph,
    service: AnalysisService,
    lang: str,
) -> None:
    st.caption(
        "Left: Matched Skills (Green) -> Center: Target Role (Blue) -> "
        "Right: Missing Skills (Red/Amber) -> Far Right: Next-Step Bridges (Slate). "
        "Drag nodes or zoom; red arrows show prerequisites."
    )
    subgraph = build_gap_subgraph(
        result, graph, service.resolver, service.demand, max_nodes=22, max_bridges=3
    )
    html_str = render_gap_graph_html(subgraph, lang=lang, height="560px")
    components.html(html_str, height=600, scrolling=False)


def _build_safe_roadmap(
    result: AnalysisResult,
    service: AnalysisService,
    cfg: _SidebarConfig,
) -> FourWeekRoadmap:
    if cfg.offline_plan:
        return generate_roadmap(result, service.resolver, lang=cfg.lang, offline=True)
    try:
        return generate_roadmap(result, service.resolver, lang=cfg.lang, offline=False)
    except (APIError, ValidationError, ValueError, RuntimeError, OSError) as exc:
        st.warning(f"Gemini planner unavailable ({type(exc).__name__}); using offline fallback.")
        return generate_roadmap(result, service.resolver, lang=cfg.lang, offline=True)


def _render_planner_tab(
    result: AnalysisResult,
    roadmap: FourWeekRoadmap,
) -> None:
    st.write(roadmap.summary)
    st.caption(f"Planner mode: `{roadmap.mode}`")
    for week in roadmap.weeks:
        with st.expander(f"Week {week.week}: {week.theme}", expanded=True):
            st.markdown(f"**Target skills:** {', '.join(week.target_skills)}")
            st.markdown(f"**Milestone:** {week.milestone_deliverable}")
            for task in week.tasks:
                st.markdown(f"- {task}")
            st.markdown(f"**Verification:** {week.verification_check}")
    st.subheader("Suggested CV Bullets")
    for bullet in roadmap.suggested_cv_bullets:
        st.markdown(f"- {bullet}")
    col_md, col_json = st.columns(2)
    col_md.download_button(
        "Download Roadmap (.md)",
        data=roadmap_to_markdown(roadmap),
        file_name="four_week_roadmap.md",
        mime="text/markdown",
    )
    col_json.download_button(
        "Download Full Analysis (.json)",
        data=json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
        file_name="analysis_result.json",
        mime="application/json",
    )


def main() -> None:
    """Render the Streamlit Algerian Tech-Skill Gap Analyzer interface."""
    st.set_page_config(page_title="DZ Tech-Skill Gap Analyzer", layout="wide")
    st.title("Algerian Graduate Tech-Skill Gap Analyzer & CV Matcher")
    service, graph = _load_service_and_graph()
    cfg = _render_sidebar()
    uploaded_bytes, uploaded_name, pasted_cv, target_role, custom_jd = _render_inputs(
        service, cfg.source_filter
    )
    if st.button("Analyze CV", type="primary"):
        if uploaded_bytes is None and not pasted_cv.strip():
            st.error("Please upload a PDF/TXT CV or paste CV text before analyzing.")
            return
        if custom_jd is not None and not custom_jd.strip():
            st.error("Please paste or select a Job Description before analyzing.")
            return
        with st.spinner("Analyzing CV and building skill-gap roadmap..."):
            result = _run_analysis(
                service, cfg, uploaded_bytes, uploaded_name, pasted_cv, target_role, custom_jd
            )
            roadmap = _build_safe_roadmap(result, service, cfg)
        st.session_state["last_result"] = result
        st.session_state["last_roadmap"] = roadmap

    cached_result = st.session_state.get("last_result")
    cached_roadmap = st.session_state.get("last_roadmap")
    if isinstance(cached_result, AnalysisResult) and isinstance(cached_roadmap, FourWeekRoadmap):
        tab_overview, tab_graph, tab_plan = st.tabs(
            ["Match & Skill Gap", "Interactive Skill Graph", "4-Week Project Plan"]
        )
        with tab_overview:
            _render_overview_tab(cached_result, cfg.lang)
        with tab_graph:
            _render_graph_tab(cached_result, graph, service, cfg.lang)
        with tab_plan:
            _render_planner_tab(cached_result, cached_roadmap)


if __name__ == "__main__":
    main()
