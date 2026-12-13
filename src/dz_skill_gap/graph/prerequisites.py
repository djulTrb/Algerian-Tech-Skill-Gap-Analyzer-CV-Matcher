from dz_skill_gap.taxonomy.builder import SkillResolver

PREREQUISITE_EDGES: tuple[tuple[str, str], ...] = (
    ("python", "fastapi"),
    ("python", "django"),
    ("python", "flask"),
    ("python", "pytorch"),
    ("python", "tensorflow"),
    ("python", "scikit-learn"),
    ("python", "pandas"),
    ("python", "machine learning"),
    ("machine learning", "deep learning"),
    ("sql", "postgresql"),
    ("sql", "mysql"),
    ("sql", "sql server"),
    ("sql", "oracle"),
    ("sql", "pl/sql"),
    ("sql", "t-sql"),
    ("sql", "power bi"),
    ("git", "ci/cd"),
    ("linux", "docker"),
    ("linux", "ansible"),
    ("docker", "kubernetes"),
    ("docker", "ci/cd"),
    ("javascript", "typescript"),
    ("javascript", "react"),
    ("javascript", "angular"),
    ("javascript", "vue.js"),
    ("javascript", "node.js"),
    ("typescript", "react"),
    ("typescript", "next.js"),
    ("typescript", "angular"),
    ("typescript", "nestjs"),
    ("react", "next.js"),
    ("html", "css"),
    ("css", "tailwind css"),
    ("java", "spring boot"),
    ("java", "hibernate"),
    ("php", "laravel"),
    ("php", "symfony"),
    ("c#", "asp.net"),
    ("c#", "unity"),
    ("cisco", "ccna"),
    ("dhcp", "vpn"),
    ("windows 10", "active directory"),
    ("windows 10", "windows server"),
    ("helpdesk", "itsm"),
    ("câblage", "wi-fi"),
)


def resolve_prerequisite_edges(resolver: SkillResolver) -> tuple[tuple[str, str], ...]:
    """Resolve curated prerequisite pairs into canonical (src_uri, dst_uri) edges."""
    resolved: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for src_term, dst_term in PREREQUISITE_EDGES:
        src_uri = resolver.resolve(src_term)
        dst_uri = resolver.resolve(dst_term)
        if src_uri and dst_uri and src_uri != dst_uri and (src_uri, dst_uri) not in seen:
            seen.add((src_uri, dst_uri))
            resolved.append((src_uri, dst_uri))
    return tuple(resolved)
