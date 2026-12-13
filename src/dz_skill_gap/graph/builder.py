import math
from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import combinations

import networkx as nx

from dz_skill_gap.graph.prerequisites import resolve_prerequisite_edges
from dz_skill_gap.matching.matcher import RoleProfile
from dz_skill_gap.parsing.skill_extractor import MarketDemandStats
from dz_skill_gap.service import AnalysisResult
from dz_skill_gap.taxonomy.builder import SkillResolver


def _skill_node_attrs(
    uri: str, resolver: SkillResolver, demand: MarketDemandStats
) -> dict[str, object]:
    skill = resolver.get_skill(uri)
    count = demand.skill_counts.get(uri, 0)
    return {
        "kind": "skill",
        "label_en": skill.label_en,
        "label_fr": skill.label_fr,
        "dz_count": count,
        "dz_freq": round(demand.frequency(uri), 4),
    }


def _add_cooccurrence_edges(
    graph: nx.DiGraph,
    roles: Sequence[RoleProfile],
    resolver: SkillResolver,
    min_cooccurrence: int,
) -> None:
    skill_freq: Counter[str] = Counter()
    pair_freq: Counter[tuple[str, str]] = Counter()
    valid_roles = 0
    for role in roles:
        uris = sorted(
            {u for u in role.required_skill_uris if not resolver.get_skill(u).is_umbrella}
        )
        if not uris:
            continue
        valid_roles += 1
        skill_freq.update(uris)
        for u1, u2 in combinations(uris, 2):
            pair_freq[(u1, u2)] += 1
    if valid_roles == 0:
        return
    for (u1, u2), co_cnt in pair_freq.items():
        if co_cnt < min_cooccurrence:
            continue
        pmi = math.log2((co_cnt * valid_roles) / (skill_freq[u1] * skill_freq[u2]))
        if pmi <= 0.0:
            continue
        graph.add_edge(u1, u2, relation="CO_OCCURS_WITH", weight=round(pmi, 3), count=co_cnt)
        graph.add_edge(u2, u1, relation="CO_OCCURS_WITH", weight=round(pmi, 3), count=co_cnt)


def build_skill_knowledge_graph(
    roles: Sequence[RoleProfile],
    resolver: SkillResolver,
    demand: MarketDemandStats,
    min_cooccurrence: int = 2,
) -> nx.DiGraph:
    """Build a directed skill-role knowledge graph with demand, PMI, and prerequisite edges."""
    graph: nx.DiGraph = nx.DiGraph()
    for role in roles:
        role_node = f"role:{role.role_id}"
        graph.add_node(role_node, kind="role", label_en=role.title, label_fr=role.title, dz_count=0)
        for uri in role.required_skill_uris:
            if resolver.get_skill(uri).is_umbrella:
                continue
            if uri not in graph:
                graph.add_node(uri, **_skill_node_attrs(uri, resolver, demand))
            freq = demand.frequency(uri)
            graph.add_edge(role_node, uri, relation="REQUIRED_BY", weight=round(max(freq, 0.01), 4))
    _add_cooccurrence_edges(graph, roles, resolver, min_cooccurrence=min_cooccurrence)
    for src_uri, dst_uri in resolve_prerequisite_edges(resolver):
        if src_uri not in graph:
            graph.add_node(src_uri, **_skill_node_attrs(src_uri, resolver, demand))
        if dst_uri not in graph:
            graph.add_node(dst_uri, **_skill_node_attrs(dst_uri, resolver, demand))
        graph.add_edge(src_uri, dst_uri, relation="PREREQUISITE_OF", weight=1.0)
    return graph


def _collect_bridge_candidates(
    graph: nx.DiGraph,
    selected_skills: list[str],
    resolver: SkillResolver,
    demand: MarketDemandStats,
) -> list[str]:
    scores: Counter[str] = Counter()
    selected_set = set(selected_skills)
    for uri in selected_skills:
        if uri not in graph:
            continue
        for nbr in (*graph.successors(uri), *graph.predecessors(uri)):
            if (
                not str(nbr).startswith("role:")
                and nbr not in selected_set
                and not resolver.get_skill(str(nbr)).is_umbrella
            ):
                scores[str(nbr)] += max(demand.skill_counts.get(str(nbr), 1), 1)
    return [uri for uri, _ in scores.most_common()]


def _append_nodes(
    chosen: list[tuple[str, str]],
    seen: set[str],
    candidates: Iterable[tuple[str, str]],
    budget: int,
) -> None:
    for uri, status in candidates:
        if len(chosen) >= budget:
            return
        if uri not in seen:
            chosen.append((uri, status))
            seen.add(uri)


def _select_subgraph_nodes(
    analysis: AnalysisResult,
    graph: nx.DiGraph,
    resolver: SkillResolver,
    demand: MarketDemandStats,
    budget: int,
    max_bridges: int,
) -> list[tuple[str, str]]:
    chosen: list[tuple[str, str]] = []
    seen: set[str] = set()
    missing = (
        (
            item.skill_uri,
            "missing_high" if demand.frequency(item.skill_uri) >= 0.10 or idx < 3 else "missing",
        )
        for idx, item in enumerate(analysis.missing_skills)
    )
    _append_nodes(chosen, seen, missing, budget)
    _append_nodes(
        chosen, seen, ((item.skill_uri, "matched") for item in analysis.matched_skills), budget
    )
    bridge_budget = min(budget, len(chosen) + max(max_bridges, 0))
    bridges = _collect_bridge_candidates(graph, [u for u, _ in chosen], resolver, demand)
    _append_nodes(chosen, seen, ((uri, "bridge") for uri in bridges), bridge_budget)
    return chosen


def _copy_skill_edges(subgraph: nx.DiGraph, graph: nx.DiGraph) -> None:
    node_set = set(subgraph.nodes)
    co_by_node: dict[str, list[tuple[float, str, dict[str, object]]]] = {}
    for u, v, data in graph.edges(data=True):
        if u not in node_set or v not in node_set or str(u).startswith("role:"):
            continue
        relation = str(data.get("relation", ""))
        if relation == "PREREQUISITE_OF":
            subgraph.add_edge(u, v, **data)
        elif relation == "CO_OCCURS_WITH" and str(u) < str(v):
            weight = float(data.get("weight", 0.0))
            co_by_node.setdefault(str(u), []).append((weight, str(v), dict(data)))
    for src, candidates in co_by_node.items():
        for _, dst, data in sorted(candidates, key=lambda item: -item[0])[:2]:
            subgraph.add_edge(src, dst, **data)


def _populate_subgraph(
    subgraph: nx.DiGraph,
    role_node: str,
    chosen: list[tuple[str, str]],
    graph: nx.DiGraph,
    resolver: SkillResolver,
    demand: MarketDemandStats,
) -> None:
    for uri, status in chosen:
        attrs = _skill_node_attrs(uri, resolver, demand)
        attrs["status"] = status
        subgraph.add_node(uri, **attrs)
        if status in {"matched", "missing_high", "missing"}:
            subgraph.add_edge(
                role_node, uri, relation="REQUIRED_BY", weight=round(demand.frequency(uri), 4)
            )
    _copy_skill_edges(subgraph, graph)


def build_gap_subgraph(
    analysis: AnalysisResult,
    graph: nx.DiGraph,
    resolver: SkillResolver,
    demand: MarketDemandStats,
    max_nodes: int = 22,
    max_bridges: int = 3,
) -> nx.DiGraph:
    """Extract a capped ego-subgraph around the target role, matched, missing, and bridge skills."""
    subgraph: nx.DiGraph = nx.DiGraph()
    if max_nodes <= 0:
        return subgraph
    role_node = f"role:{analysis.target_role_id}"
    subgraph.add_node(
        role_node,
        kind="role",
        status="target_role",
        label_en=analysis.target_role,
        label_fr=analysis.target_role,
        dz_count=0,
        dz_freq=0.0,
    )
    chosen = _select_subgraph_nodes(
        analysis, graph, resolver, demand, max(max_nodes - 1, 0), max_bridges
    )
    _populate_subgraph(subgraph, role_node, chosen, graph, resolver, demand)
    return subgraph
