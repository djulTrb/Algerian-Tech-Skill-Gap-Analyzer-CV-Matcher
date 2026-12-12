from dataclasses import dataclass

EXTENSION_URI_PREFIX = "urn:dz-skill-gap:skill:"


@dataclass(frozen=True)
class CuratedSkillSpec:
    """Curated tech skill alias mapping optionally anchored to an ESCO label."""

    slug: str
    label_en: str
    label_fr: str
    aliases: tuple[str, ...]
    esco_label_en: str | None = None


CURATED_TECH_SPECS: tuple[CuratedSkillSpec, ...] = (
    CuratedSkillSpec(
        slug="python",
        label_en="Python (computer programming)",
        label_fr="Python (programmation informatique)",
        aliases=("python", "py"),
        esco_label_en="Python (computer programming)",
    ),
    CuratedSkillSpec(
        slug="java",
        label_en="Java (computer programming)",
        label_fr="Java (programmation informatique)",
        aliases=("java", "java jee", "jee", "j2ee"),
        esco_label_en="Java (computer programming)",
    ),
    CuratedSkillSpec(
        slug="javascript",
        label_en="JavaScript",
        label_fr="JavaScript",
        aliases=("javascript", "js", "ecmascript"),
        esco_label_en="JavaScript",
    ),
    CuratedSkillSpec(
        slug="typescript",
        label_en="TypeScript",
        label_fr="TypeScript",
        aliases=("typescript", "ts"),
        esco_label_en="TypeScript",
    ),
    CuratedSkillSpec(
        slug="sql",
        label_en="SQL",
        label_fr="SQL",
        aliases=("sql", "t-sql", "pl/sql"),
        esco_label_en="SQL",
    ),
    CuratedSkillSpec(
        slug="postgresql",
        label_en="PostgreSQL",
        label_fr="PostgreSQL",
        aliases=("postgresql", "postgres", "psql"),
        esco_label_en="PostgreSQL",
    ),
    CuratedSkillSpec(
        slug="mysql",
        label_en="MySQL",
        label_fr="MySQL",
        aliases=("mysql",),
        esco_label_en="MySQL",
    ),
    CuratedSkillSpec(
        slug="csharp",
        label_en="C#",
        label_fr="C#",
        aliases=("c#", "csharp"),
        esco_label_en="C#",
    ),
    CuratedSkillSpec(
        slug="aspnet",
        label_en="ASP.NET",
        label_fr="ASP.NET",
        aliases=("asp.net", ".net", "dotnet", ".net core"),
        esco_label_en="ASP.NET",
    ),
    CuratedSkillSpec(
        slug="angular",
        label_en="Angular",
        label_fr="Angular",
        aliases=("angular", "angularjs"),
        esco_label_en="Angular",
    ),
    CuratedSkillSpec(
        slug="php",
        label_en="PHP",
        label_fr="PHP",
        aliases=("php",),
        esco_label_en="PHP",
    ),
    CuratedSkillSpec(
        slug="css",
        label_en="CSS",
        label_fr="CSS",
        aliases=("css", "css3"),
        esco_label_en="CSS",
    ),
    CuratedSkillSpec(
        slug="devops",
        label_en="DevOps",
        label_fr="DevOps",
        aliases=("devops", "devsecops"),
        esco_label_en="DevOps",
    ),
    CuratedSkillSpec(
        slug="machine-learning",
        label_en="machine learning",
        label_fr="apprentissage automatique",
        aliases=("machine learning", "ml", "apprentissage automatique"),
        esco_label_en="machine learning",
    ),
    CuratedSkillSpec(
        slug="deep-learning",
        label_en="deep learning",
        label_fr="apprentissage profond",
        aliases=("deep learning", "dl", "apprentissage profond"),
        esco_label_en="deep learning",
    ),
    CuratedSkillSpec(
        slug="data-science",
        label_en="data science",
        label_fr="science des données",
        aliases=("data science", "science des données"),
        esco_label_en="data science",
    ),
    CuratedSkillSpec(
        slug="business-intelligence",
        label_en="business intelligence",
        label_fr="informatique décisionnelle",
        aliases=("business intelligence", "bi", "informatique décisionnelle"),
        esco_label_en="business intelligence",
    ),
    CuratedSkillSpec(
        slug="unity",
        label_en="Unity (digital game creation systems)",
        label_fr="Unity (systèmes de création de jeux numériques)",
        aliases=("unity", "unity3d"),
        esco_label_en="Unity (digital game creation systems)",
    ),
    CuratedSkillSpec(
        slug="sap",
        label_en="SAP R3",
        label_fr="SAP R3",
        aliases=("sap", "sap erp", "sap r/3"),
        esco_label_en="SAP R3",
    ),
    CuratedSkillSpec(
        slug="docker",
        label_en="Docker",
        label_fr="Docker",
        aliases=("docker", "conteneurisation docker"),
    ),
    CuratedSkillSpec(
        slug="kubernetes",
        label_en="Kubernetes",
        label_fr="Kubernetes",
        aliases=("kubernetes", "k8s"),
    ),
    CuratedSkillSpec(
        slug="pytorch",
        label_en="PyTorch",
        label_fr="PyTorch",
        aliases=("pytorch", "torch"),
    ),
    CuratedSkillSpec(
        slug="tensorflow",
        label_en="TensorFlow",
        label_fr="TensorFlow",
        aliases=("tensorflow", "tf"),
    ),
    CuratedSkillSpec(
        slug="fastapi",
        label_en="FastAPI",
        label_fr="FastAPI",
        aliases=("fastapi",),
    ),
    CuratedSkillSpec(
        slug="nextjs",
        label_en="Next.js",
        label_fr="Next.js",
        aliases=("next.js", "nextjs"),
    ),
    CuratedSkillSpec(
        slug="react",
        label_en="React",
        label_fr="React",
        aliases=("react", "reactjs", "react.js"),
    ),
    CuratedSkillSpec(
        slug="vuejs",
        label_en="Vue.js",
        label_fr="Vue.js",
        aliases=("vue.js", "vuejs", "vue"),
    ),
    CuratedSkillSpec(
        slug="nodejs",
        label_en="Node.js",
        label_fr="Node.js",
        aliases=("node.js", "nodejs"),
    ),
    CuratedSkillSpec(
        slug="spring-boot",
        label_en="Spring Boot",
        label_fr="Spring Boot",
        aliases=("spring boot", "spring"),
    ),
    CuratedSkillSpec(
        slug="laravel",
        label_en="Laravel",
        label_fr="Laravel",
        aliases=("laravel",),
    ),
    CuratedSkillSpec(
        slug="odoo",
        label_en="Odoo",
        label_fr="Odoo",
        aliases=("odoo",),
    ),
    CuratedSkillSpec(
        slug="power-bi",
        label_en="Power BI",
        label_fr="Power BI",
        aliases=("power bi", "powerbi"),
    ),
    CuratedSkillSpec(
        slug="aws",
        label_en="Amazon Web Services (AWS)",
        label_fr="Amazon Web Services (AWS)",
        aliases=("aws", "amazon web services"),
    ),
    CuratedSkillSpec(
        slug="azure",
        label_en="Microsoft Azure",
        label_fr="Microsoft Azure",
        aliases=("azure", "microsoft azure"),
    ),
    CuratedSkillSpec(
        slug="gcp",
        label_en="Google Cloud Platform (GCP)",
        label_fr="Google Cloud Platform (GCP)",
        aliases=("gcp", "google cloud", "google cloud platform"),
    ),
    CuratedSkillSpec(
        slug="linux",
        label_en="Linux",
        label_fr="Linux",
        aliases=("linux", "ubuntu", "debian"),
    ),
    CuratedSkillSpec(
        slug="git",
        label_en="Git",
        label_fr="Git",
        aliases=("git", "github", "gitlab"),
    ),
    CuratedSkillSpec(
        slug="mongodb",
        label_en="MongoDB",
        label_fr="MongoDB",
        aliases=("mongodb", "mongo"),
    ),
    CuratedSkillSpec(
        slug="redis",
        label_en="Redis",
        label_fr="Redis",
        aliases=("redis",),
    ),
    CuratedSkillSpec(
        slug="django",
        label_en="Django",
        label_fr="Django",
        aliases=("django",),
    ),
    CuratedSkillSpec(
        slug="flask",
        label_en="Flask",
        label_fr="Flask",
        aliases=("flask",),
    ),
    CuratedSkillSpec(
        slug="flutter",
        label_en="Flutter",
        label_fr="Flutter",
        aliases=("flutter",),
    ),
    CuratedSkillSpec(
        slug="ci-cd",
        label_en="CI/CD",
        label_fr="Intégration et déploiement continus (CI/CD)",
        aliases=("ci/cd", "cicd", "github actions", "jenkins", "gitlab ci"),
    ),
    CuratedSkillSpec(
        slug="rest-api",
        label_en="REST API",
        label_fr="API REST",
        aliases=("rest api", "restful", "restfull", "api rest"),
    ),
    CuratedSkillSpec(
        slug="graphql",
        label_en="GraphQL",
        label_fr="GraphQL",
        aliases=("graphql",),
    ),
    CuratedSkillSpec(
        slug="hibernate",
        label_en="Hibernate",
        label_fr="Hibernate",
        aliases=("hibernate",),
    ),
    CuratedSkillSpec(
        slug="jsf",
        label_en="JavaServer Faces (JSF)",
        label_fr="JavaServer Faces (JSF)",
        aliases=("jsf", "javaserver faces"),
    ),
    CuratedSkillSpec(
        slug="html",
        label_en="HTML",
        label_fr="HTML",
        aliases=("html", "html5"),
    ),
    CuratedSkillSpec(
        slug="cybersecurity",
        label_en="Cybersecurity",
        label_fr="Cybersécurité",
        aliases=("cybersecurity", "cybersécurité", "securite informatique", "pentest"),
    ),
    CuratedSkillSpec(
        slug="erp",
        label_en="Enterprise Resource Planning (ERP)",
        label_fr="Progiciel de gestion intégré (ERP)",
        aliases=("erp", "progiciel de gestion intégré"),
    ),
    CuratedSkillSpec(
        slug="scikit-learn",
        label_en="scikit-learn",
        label_fr="scikit-learn",
        aliases=("scikit-learn", "sklearn"),
    ),
    CuratedSkillSpec(
        slug="pandas",
        label_en="pandas",
        label_fr="pandas",
        aliases=("pandas",),
    ),
    CuratedSkillSpec(
        slug="polars",
        label_en="Polars",
        label_fr="Polars",
        aliases=("polars",),
    ),
    CuratedSkillSpec(
        slug="apache-spark",
        label_en="Apache Spark",
        label_fr="Apache Spark",
        aliases=("apache spark", "spark", "pyspark"),
    ),
    CuratedSkillSpec(
        slug="tailwind-css",
        label_en="Tailwind CSS",
        label_fr="Tailwind CSS",
        aliases=("tailwind", "tailwindcss", "tailwind css"),
    ),
)
