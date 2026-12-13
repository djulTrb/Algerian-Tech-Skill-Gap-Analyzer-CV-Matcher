import html
import textwrap

import networkx as nx
from pyvis.network import Network

_NODE_STYLES: dict[str, tuple[dict[str, str], dict[str, object]]] = {
    "target_role": (
        {"background": "#1E40AF", "border": "#1E3A8A"},
        {"color": "#FFFFFF", "size": 16, "face": "Inter, Arial, sans-serif"},
    ),
    "matched": (
        {"background": "#DCFCE7", "border": "#16A34A"},
        {"color": "#14532D", "size": 13, "face": "Inter, Arial, sans-serif"},
    ),
    "missing_high": (
        {"background": "#FEE2E2", "border": "#DC2626"},
        {"color": "#7F1D1D", "size": 13, "face": "Inter, Arial, sans-serif"},
    ),
    "missing": (
        {"background": "#FEF3C7", "border": "#D97706"},
        {"color": "#78350F", "size": 13, "face": "Inter, Arial, sans-serif"},
    ),
    "bridge": (
        {"background": "#F1F5F9", "border": "#64748B"},
        {"color": "#334155", "size": 12, "face": "Inter, Arial, sans-serif"},
    ),
}

_EDGE_STYLES: dict[str, tuple[str, bool, float]] = {
    "REQUIRED_BY": ("#94A3B8", False, 1.5),
    "PREREQUISITE_OF": ("#EF4444", False, 2.2),
    "CO_OCCURS_WITH": ("#CBD5E1", True, 1.0),
}

_GRAPH_OPTIONS = (
    '{"physics":{"enabled":false},'
    '"edges":{"smooth":{"type":"cubicBezier","forceDirection":"horizontal","roundness":0.4}},'
    '"interaction":{"hover":true,"dragNodes":true,"dragView":true,'
    '"zoomView":true,"navigationButtons":true}}'
)


def _column_positions(
    node_ids: list[str],
    x_pos: float,
    step_y: float,
) -> dict[str, tuple[float, float]]:
    if not node_ids:
        return {}
    total_height = float(len(node_ids) - 1) * step_y
    start_y = -0.5 * total_height
    return {
        node_id: (x_pos, round(start_y + idx * step_y, 1)) for idx, node_id in enumerate(node_ids)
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
    positions.update(_column_positions(matched, -360.0, 64.0))
    positions.update(_column_positions(missing, 360.0, 64.0))
    positions.update(_column_positions(bridges, 680.0, 84.0))
    return positions


def _format_node_label(raw_label: str, is_role: bool) -> str:
    limit = 42 if is_role else 32
    clipped = raw_label if len(raw_label) <= limit else f"{raw_label[: limit - 1].rstrip()}…"
    return textwrap.fill(clipped, width=22)


def render_gap_graph_html(
    subgraph: nx.DiGraph,
    lang: str = "en",
    height: str = "560px",
) -> str:
    """Render a static 3-column inline PyVis HTML visualization for a skill-gap subgraph."""
    net = Network(
        height=height,
        width="100%",
        directed=True,
        bgcolor="#FFFFFF",
        font_color="#0F172A",
        cdn_resources="in_line",
    )
    net.set_options(_GRAPH_OPTIONS)
    positions = _compute_node_positions(subgraph)
    for node_id, data in subgraph.nodes(data=True):
        status = str(data.get("status", "bridge"))
        label_key = "label_fr" if lang == "fr" else "label_en"
        raw_label = str(data.get(label_key) or data.get("label_en") or node_id)
        dz_count = int(data.get("dz_count", 0))
        dz_freq = float(data.get("dz_freq", 0.0))
        color, font = _NODE_STYLES.get(status, _NODE_STYLES["bridge"])
        tooltip = (
            f"{html.escape(str(data.get('label_en', raw_label)))} / "
            f"{html.escape(str(data.get('label_fr', raw_label)))}"
            f"\nStatus: {status}\nDZ postings: {dz_count} ({dz_freq * 100:.1f}%)"
        )
        pos_x, pos_y = positions.get(str(node_id), (0.0, 0.0))
        net.add_node(
            str(node_id),
            label=_format_node_label(raw_label, is_role=status == "target_role"),
            title=tooltip,
            color=color,
            font=font,
            shape="box",
            margin=10,
            borderWidth=2,
            x=pos_x,
            y=pos_y,
            physics=False,
        )
    for src, dst, edge_data in subgraph.edges(data=True):
        relation = str(edge_data.get("relation", "CO_OCCURS_WITH"))
        edge_color, dashed, width = _EDGE_STYLES.get(relation, ("#CBD5E1", False, 1.0))
        net.add_edge(
            str(src),
            str(dst),
            color=edge_color,
            dashes=dashed,
            width=width,
            title=relation,
            arrows="to" if relation != "CO_OCCURS_WITH" else "",
        )
    return str(net.generate_html(notebook=False))
