import html
import math

import networkx as nx
from pyvis.network import Network

_NODE_COLORS: dict[str, str] = {
    "target_role": "#2563EB",
    "matched": "#16A34A",
    "missing_high": "#DC2626",
    "missing": "#D97706",
    "bridge": "#64748B",
}

_EDGE_STYLES: dict[str, tuple[str, bool]] = {
    "REQUIRED_BY": ("#94A3B8", False),
    "PREREQUISITE_OF": ("#EF4444", False),
    "CO_OCCURS_WITH": ("#CBD5E1", True),
}

_GRAPH_OPTIONS = (
    '{"physics":{"enabled":false},'
    '"edges":{"smooth":{"type":"curvedCW","roundness":0.14}},'
    '"interaction":{"hover":true,"dragNodes":true,"dragView":true,'
    '"zoomView":true,"navigationButtons":true}}'
)


def _arc_positions(
    node_ids: list[str],
    start_deg: float,
    end_deg: float,
    radius: float,
) -> dict[str, tuple[float, float]]:
    if not node_ids:
        return {}
    if len(node_ids) == 1:
        rad = math.radians(0.5 * (start_deg + end_deg))
        return {node_ids[0]: (round(radius * math.cos(rad), 1), round(radius * math.sin(rad), 1))}
    step = (end_deg - start_deg) / float(len(node_ids) - 1)
    return {
        node_id: (
            round(radius * math.cos(math.radians(start_deg + idx * step)), 1),
            round(radius * math.sin(math.radians(start_deg + idx * step)), 1),
        )
        for idx, node_id in enumerate(node_ids)
    }


def _compute_node_positions(subgraph: nx.DiGraph) -> dict[str, tuple[float, float]]:
    positions: dict[str, tuple[float, float]] = {}
    matched: list[str] = []
    missing: list[str] = []
    bridges: list[str] = []
    for node_id, data in subgraph.nodes(data=True):
        status = str(data.get("status", "bridge"))
        key = str(node_id)
        if status == "target_role":
            positions[key] = (0.0, 0.0)
        elif status == "matched":
            matched.append(key)
        elif status in {"missing_high", "missing"}:
            missing.append(key)
        else:
            bridges.append(key)
    positions.update(_arc_positions(matched, 125.0, 235.0, 260.0))
    positions.update(_arc_positions(missing, -55.0, 55.0, 260.0))
    top_bridges = bridges[0::2]
    bot_bridges = bridges[1::2]
    positions.update(_arc_positions(top_bridges, -135.0, -45.0, 430.0))
    positions.update(_arc_positions(bot_bridges, 45.0, 135.0, 430.0))
    return positions


def render_gap_graph_html(
    subgraph: nx.DiGraph,
    lang: str = "en",
    height: str = "560px",
) -> str:
    """Render a static, inline PyVis HTML visualization for a skill-gap subgraph."""
    net = Network(
        height=height,
        width="100%",
        directed=True,
        bgcolor="#F8FAFC",
        font_color="#0F172A",
        cdn_resources="in_line",
    )
    net.set_options(_GRAPH_OPTIONS)
    positions = _compute_node_positions(subgraph)
    for node_id, data in subgraph.nodes(data=True):
        status = str(data.get("status", "bridge"))
        label_key = "label_fr" if lang == "fr" else "label_en"
        label = str(data.get(label_key) or data.get("label_en") or node_id)
        dz_count = int(data.get("dz_count", 0))
        dz_freq = float(data.get("dz_freq", 0.0))
        size = 28 if status == "target_role" else max(14, min(32, 14 + int(dz_freq * 80)))
        tooltip = (
            f"{html.escape(str(data.get('label_en', label)))} / "
            f"{html.escape(str(data.get('label_fr', label)))}"
            f"\nStatus: {status}\nDZ postings: {dz_count} ({dz_freq * 100:.1f}%)"
        )
        pos_x, pos_y = positions.get(str(node_id), (0.0, 0.0))
        net.add_node(
            str(node_id),
            label=label,
            title=tooltip,
            color=_NODE_COLORS.get(status, "#64748B"),
            size=size,
            shape="box" if status == "target_role" else "dot",
            x=pos_x,
            y=pos_y,
            physics=False,
        )
    for src, dst, edge_data in subgraph.edges(data=True):
        relation = str(edge_data.get("relation", "CO_OCCURS_WITH"))
        color, dashed = _EDGE_STYLES.get(relation, ("#CBD5E1", False))
        net.add_edge(
            str(src),
            str(dst),
            color=color,
            dashes=dashed,
            title=relation,
            arrows="to" if relation != "CO_OCCURS_WITH" else "",
        )
    return str(net.generate_html(notebook=False))
