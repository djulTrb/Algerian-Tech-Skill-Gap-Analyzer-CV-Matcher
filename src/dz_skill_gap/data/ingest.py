from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from huggingface_hub import HfApi, hf_hub_download

EMPLOITIC_REPO_ID = "Shifat2110724169/job-market-intel-corpus"
EMPLOITIC_SHARD_PREFIX = "shards/source=emploitic/"
NORMALIZED_TITLES_FILE = "ref/normalized_job_titles.parquet"
MATCHING_REPO_ID = "Saharsha11/job-resume-matching"
MATCHING_FILES: tuple[str, ...] = ("cv.csv", "job.csv", "matches.csv")


class RepoFileLister(Protocol):
    """Protocol for listing files inside a Hugging Face dataset repository."""

    def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
        """Return repository file paths for the given repo identifier."""
        ...


FileDownloader = Callable[[str, str, Path], Path]


@dataclass(frozen=True)
class IngestResult:
    """Paths produced by ingesting public Hugging Face datasets."""

    emploitic_shards: tuple[Path, ...]
    normalized_titles_path: Path
    matching_files: dict[str, Path]
    esco_dir: Path
    algeria_eval_dir: Path


class _HfRepoLister:
    def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
        return HfApi().list_repo_files(repo_id=repo_id, repo_type=repo_type)


def _default_download(repo_id: str, filename: str, local_dir: Path) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=local_dir,
    )
    if not isinstance(downloaded, str):
        raise RuntimeError(
            f"Expected local file path string for {filename}, got {type(downloaded)}"
        )
    return Path(downloaded)


def list_emploitic_shards(lister: RepoFileLister | None = None) -> list[str]:
    """List sorted Parquet shard paths for the Algerian Emploitic source."""
    active_lister = lister or _HfRepoLister()
    repo_files = active_lister.list_repo_files(repo_id=EMPLOITIC_REPO_ID, repo_type="dataset")
    shards = sorted(
        path
        for path in repo_files
        if path.startswith(EMPLOITIC_SHARD_PREFIX) and path.endswith(".parquet")
    )
    if not shards:
        raise FileNotFoundError(
            f"No Parquet shards found under '{EMPLOITIC_SHARD_PREFIX}' in {EMPLOITIC_REPO_ID}."
        )
    return shards


def ensure_human_drop_dirs(raw_dir: Path) -> tuple[Path, Path]:
    """Create directories for human-supplied ESCO, Kaggle, and Algerian eval samples."""
    esco_dir = raw_dir / "esco"
    algeria_eval_dir = raw_dir / "algeria_eval"
    kaggle_dir = raw_dir / "kaggle"
    esco_dir.mkdir(parents=True, exist_ok=True)
    algeria_eval_dir.mkdir(parents=True, exist_ok=True)
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    return esco_dir, algeria_eval_dir


def download_emploitic_corpus(
    raw_dir: Path,
    lister: RepoFileLister | None = None,
    downloader: FileDownloader | None = None,
) -> tuple[tuple[Path, ...], Path]:
    """Download Emploitic Parquet shards and the normalized job title reference table."""
    active_downloader = downloader or _default_download
    target_dir = raw_dir / "emploitic"
    shard_names = list_emploitic_shards(lister=lister)
    shard_paths = tuple(
        active_downloader(EMPLOITIC_REPO_ID, shard_name, target_dir) for shard_name in shard_names
    )
    titles_path = active_downloader(EMPLOITIC_REPO_ID, NORMALIZED_TITLES_FILE, target_dir)
    return shard_paths, titles_path


def download_job_resume_matching(
    raw_dir: Path,
    downloader: FileDownloader | None = None,
) -> dict[str, Path]:
    """Download CV, job, and labeled match CSVs for benchmark evaluation."""
    active_downloader = downloader or _default_download
    target_dir = raw_dir / "job_resume_matching"
    return {
        filename: active_downloader(MATCHING_REPO_ID, filename, target_dir)
        for filename in MATCHING_FILES
    }


def ingest_huggingface_datasets(
    raw_dir: Path = Path("data/raw"),
    lister: RepoFileLister | None = None,
    downloader: FileDownloader | None = None,
) -> IngestResult:
    """Download public Hugging Face datasets and prepare human drop directories."""
    esco_dir, algeria_eval_dir = ensure_human_drop_dirs(raw_dir)
    emploitic_shards, titles_path = download_emploitic_corpus(
        raw_dir=raw_dir,
        lister=lister,
        downloader=downloader,
    )
    matching_files = download_job_resume_matching(raw_dir=raw_dir, downloader=downloader)
    return IngestResult(
        emploitic_shards=emploitic_shards,
        normalized_titles_path=titles_path,
        matching_files=matching_files,
        esco_dir=esco_dir,
        algeria_eval_dir=algeria_eval_dir,
    )
