from pathlib import Path

import pytest

from dz_skill_gap.data.ingest import (
    EMPLOITIC_REPO_ID,
    MATCHING_FILES,
    MATCHING_REPO_ID,
    NORMALIZED_TITLES_FILE,
    ingest_huggingface_datasets,
    list_emploitic_shards,
)


class _FakeRepoLister:
    def __init__(self, files: list[str]) -> None:
        self._files = files

    def list_repo_files(self, repo_id: str, repo_type: str) -> list[str]:
        assert repo_id == EMPLOITIC_REPO_ID
        assert repo_type == "dataset"
        return self._files


def test_list_emploitic_shards_filters_and_sorts() -> None:
    lister = _FakeRepoLister(
        [
            "shards/source=yassir_careers/dt=2026-12-10/part-0.parquet",
            "shards/source=emploitic/dt=2026-12-11/part-0.parquet",
            "shards/source=emploitic/dt=2026-12-10/README.md",
            "shards/source=emploitic/dt=2026-12-10/part-0.parquet",
            "data/train-00000-of-00005.parquet",
        ]
    )
    shards = list_emploitic_shards(lister=lister)
    assert shards == [
        "shards/source=emploitic/dt=2026-12-10/part-0.parquet",
        "shards/source=emploitic/dt=2026-12-11/part-0.parquet",
    ]


def test_list_emploitic_shards_raises_when_missing() -> None:
    lister = _FakeRepoLister(["shards/source=yassir_careers/dt=2026-12-10/part-0.parquet"])
    with pytest.raises(FileNotFoundError, match="emploitic"):
        list_emploitic_shards(lister=lister)


def test_ingest_huggingface_datasets_writes_expected_layout(tmp_path: Path) -> None:
    shard_rel = "shards/source=emploitic/dt=2026-12-10/part-0.parquet"
    lister = _FakeRepoLister([shard_rel, NORMALIZED_TITLES_FILE])
    downloads: list[tuple[str, str]] = []

    def fake_download(repo_id: str, filename: str, local_dir: Path) -> Path:
        downloads.append((repo_id, filename))
        target = local_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"placeholder")
        return target

    result = ingest_huggingface_datasets(raw_dir=tmp_path, lister=lister, downloader=fake_download)

    assert result.emploitic_shards == (tmp_path / "emploitic" / shard_rel,)
    assert result.normalized_titles_path == tmp_path / "emploitic" / NORMALIZED_TITLES_FILE
    assert set(result.matching_files.keys()) == set(MATCHING_FILES)
    assert result.esco_dir.is_dir()
    assert result.algeria_eval_dir.is_dir()
    assert (tmp_path / "kaggle").is_dir()
    assert (EMPLOITIC_REPO_ID, shard_rel) in downloads
    assert (MATCHING_REPO_ID, "matches.csv") in downloads
