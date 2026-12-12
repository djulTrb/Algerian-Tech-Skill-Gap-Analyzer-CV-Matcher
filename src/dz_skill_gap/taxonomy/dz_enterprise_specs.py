from dataclasses import dataclass


@dataclass(frozen=True)
class CuratedSkillSpec:
    """Curated tech skill alias mapping optionally anchored to an ESCO label."""

    slug: str
    label_en: str
    label_fr: str
    aliases: tuple[str, ...]
    esco_label_en: str | None = None


DZ_ENTERPRISE_SPECS: tuple[CuratedSkillSpec, ...] = (
    CuratedSkillSpec(
        slug="oracle",
        label_en="Oracle Relational Database",
        label_fr="Oracle Relational Database",
        aliases=("oracle", "oracle db", "oracle database"),
        esco_label_en="Oracle Relational Database",
    ),
    CuratedSkillSpec(
        slug="sql-server",
        label_en="SQL Server",
        label_fr="SQL Server",
        aliases=("sql server", "microsoft sql server", "mssql", "ms sql server"),
        esco_label_en="SQL Server",
    ),
    CuratedSkillSpec(
        slug="sap",
        label_en="SAP R3",
        label_fr="SAP R3",
        aliases=("sap", "sap erp", "sap r/3"),
        esco_label_en="SAP R3",
    ),
    CuratedSkillSpec(
        slug="cisco",
        label_en="Cisco",
        label_fr="Cisco",
        aliases=("cisco", "cisco ios"),
        esco_label_en="Cisco",
    ),
    CuratedSkillSpec(
        slug="cobol",
        label_en="COBOL",
        label_fr="COBOL",
        aliases=("cobol",),
        esco_label_en="COBOL",
    ),
    CuratedSkillSpec(
        slug="abap",
        label_en="ABAP",
        label_fr="ABAP",
        aliases=("abap",),
        esco_label_en="ABAP",
    ),
    CuratedSkillSpec(
        slug="merise",
        label_en="Merise",
        label_fr="Merise",
        aliases=("merise",),
    ),
    CuratedSkillSpec(
        slug="uml",
        label_en="UML",
        label_fr="UML",
        aliases=("uml", "modélisation uml"),
    ),
    CuratedSkillSpec(
        slug="pl-sql",
        label_en="PL/SQL",
        label_fr="PL/SQL",
        aliases=("pl/sql", "plsql"),
    ),
    CuratedSkillSpec(
        slug="t-sql",
        label_en="T-SQL",
        label_fr="T-SQL",
        aliases=("t-sql", "tsql"),
    ),
    CuratedSkillSpec(
        slug="windev",
        label_en="WinDev",
        label_fr="WinDev",
        aliases=("windev",),
    ),
    CuratedSkillSpec(
        slug="webdev",
        label_en="WebDev",
        label_fr="WebDev",
        aliases=("webdev",),
    ),
    CuratedSkillSpec(
        slug="windev-mobile",
        label_en="WinDev Mobile",
        label_fr="WinDev Mobile",
        aliases=("windev mobile",),
    ),
    CuratedSkillSpec(
        slug="talend",
        label_en="Talend",
        label_fr="Talend",
        aliases=("talend", "talend etl"),
    ),
    CuratedSkillSpec(
        slug="odoo",
        label_en="Odoo",
        label_fr="Odoo",
        aliases=("odoo",),
    ),
    CuratedSkillSpec(
        slug="sage",
        label_en="Sage ERP",
        label_fr="Sage ERP",
        aliases=("sage 100", "sage x3", "sage erp", "sage paie", "sage saari", "logiciel sage"),
    ),
    CuratedSkillSpec(
        slug="erp",
        label_en="Enterprise Resource Planning (ERP)",
        label_fr="Progiciel de gestion intégré (ERP)",
        aliases=("erp", "progiciel de gestion intégré"),
    ),
    CuratedSkillSpec(
        slug="power-bi",
        label_en="Power BI",
        label_fr="Power BI",
        aliases=("power bi", "powerbi"),
    ),
    CuratedSkillSpec(
        slug="power-platform",
        label_en="Microsoft Power Platform",
        label_fr="Microsoft Power Platform",
        aliases=("power apps", "power automate", "sharepoint", "dynamics 365"),
    ),
    CuratedSkillSpec(
        slug="active-directory",
        label_en="Active Directory",
        label_fr="Active Directory",
        aliases=("active directory",),
    ),
    CuratedSkillSpec(
        slug="vmware",
        label_en="VMware",
        label_fr="VMware",
        aliases=("vmware", "vsphere", "esxi"),
    ),
    CuratedSkillSpec(
        slug="ccna",
        label_en="Cisco CCNA",
        label_fr="Cisco CCNA",
        aliases=("ccna", "ccnp"),
    ),
    CuratedSkillSpec(
        slug="fortinet",
        label_en="Fortinet",
        label_fr="Fortinet",
        aliases=("fortinet", "fortigate"),
    ),
    CuratedSkillSpec(
        slug="core-banking",
        label_en="Core Banking Systems",
        label_fr="Systèmes Core Banking",
        aliases=(
            "core banking",
            "core banking system",
            "banque digitale",
            "système bancaire",
            "processus bancaires",
        ),
    ),
    CuratedSkillSpec(
        slug="network-routing",
        label_en="Network Routing & Switching",
        label_fr="Réseaux et Routage (BGP/OSPF/VLAN/MPLS)",
        aliases=("bgp", "ospf", "vlan", "mpls", "vpn", "firewall", "pare-feu"),
    ),
    CuratedSkillSpec(
        slug="windows-server",
        label_en="Windows Server",
        label_fr="Windows Server",
        aliases=("windows server",),
    ),
)
