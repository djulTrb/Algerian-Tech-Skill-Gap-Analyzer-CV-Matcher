import html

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


def render_gap_graph_html(
    subgraph: nx.DiGraph,
    lang: str = "en",
    height: str = "560px",
) -> str:
    """Render a PyVis self-contained HTML visualization for a skill-gap subgraph."""
    net = Network(
        height=height, width="100%", directed=True, bgcolor="#FFFFFF", font_color="#0F172A"
    )
    net.set_options(
        '{"physics":{"stabilization":{"iterations":120},"barnesHut":{"springLength":145,"gravitationalConstant":-3200}},'
        '"interaction":{"hover":true,"navigationButtons":true}}'
    )
    for node_id, data in subgraph.nodes(data=True):
        status = str(data.get("status", "bridge"))
        label_key = "label_fr" if lang == "fr" else "label_en"
        label = str(data.get(label_key) or data.get("label_en") or node_id)
        dz_count = int(data.get("dz_count", 0))
        dz_freq = float(data.get("dz_freq", 0.0))
        size = 30 if status == "target_role" else max(14, min(34, 14 + int(dz_freq * 80)))
        tooltip = (
            f"{html.escape(str(data.get('label_en', label)))} / "
            f"{html.escape(str(data.get('label_fr', label)))}"
            f"\nStatus: {status}\nDZ postings: {dz_count} ({dz_freq * 100:.1f}%)"
        )
        net.add_node(
            str(node_id),
            label=label,
            title=tooltip,
            color=_NODE_COLORS.get(status, "#64748B"),
            size=size,
            shape="box" if status == "target_role" else "dot",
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
