"""Registry of indexed repositories.

Scans ``repositories/`` for any directory containing a manifest, so the UI can
list previously indexed repos, switch between them, and detect whether a given
:class:`RepoRef` is already indexed (and reusable).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import config
from core import manifest as manifest_mod
from core.context import RepositoryContext
from core.repo_url import RepoRef


@dataclass(frozen=True)
class RegistryEntry:
    """A summary row for one indexed repository, read from its manifest."""

    slug: str
    owner: str
    name: str
    status: str
    reusable: bool
    reuse_reason: str
    manifest: dict[str, Any]

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    @property
    def chunks(self) -> int:
        return int(self.manifest.get("stats", {}).get("chunks", 0))


def _entry_from_manifest(m: dict[str, Any]) -> RegistryEntry:
    reusable, reason = manifest_mod.is_reusable(m)
    repo = m.get("repo", {})
    return RegistryEntry(
        slug=repo.get("slug", ""),
        owner=repo.get("owner", ""),
        name=repo.get("name", ""),
        status=m.get("status", "unknown"),
        reusable=reusable,
        reuse_reason=reason,
        manifest=m,
    )


def list_repositories(repositories_dir: Path | None = None) -> list[RegistryEntry]:
    """Return all indexed repositories, newest-updated first."""
    root = Path(repositories_dir or config.REPOSITORIES_DIR)
    if not root.exists():
        return []
    entries: list[RegistryEntry] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        mpath = child / "manifest.json"
        if not mpath.exists():
            continue
        try:
            m = manifest_mod.read_manifest(mpath)
            if not isinstance(m.get("repo"), dict):
                continue
        except manifest_mod.ManifestError:
            continue  # skip corrupt manifests rather than crash the registry
        entries.append(_entry_from_manifest(m))
    entries.sort(key=lambda e: e.manifest.get("updated_at", ""), reverse=True)
    return entries


def find(ref: RepoRef, repositories_dir: Path | None = None) -> RegistryEntry | None:
    """Return the registry entry for ``ref`` if it is already indexed."""
    ctx = RepositoryContext.for_ref(ref, repositories_dir)
    if not ctx.manifest_path.exists():
        return None
    try:
        m = manifest_mod.read_manifest(ctx.manifest_path)
        if not isinstance(m.get("repo"), dict):
            return None
    except manifest_mod.ManifestError:
        return None
    return _entry_from_manifest(m)


def is_indexed_and_reusable(
    ref: RepoRef, repositories_dir: Path | None = None
) -> bool:
    """True only if ``ref`` is indexed AND its index is reusable per config."""
    entry = find(ref, repositories_dir)
    return bool(entry and entry.reusable)


class DeleteError(RuntimeError):
    """Raised when a repository directory cannot be safely deleted."""


def delete_repository(slug: str, repositories_dir: Path | None = None) -> int:
    """Permanently delete one indexed repository's directory.

    Removes the raw data, chunks, embeddings, and index for ``slug`` so the disk
    space is reclaimed and it disappears from the registry. The repository can
    always be re-indexed from GitHub afterwards — nothing unrecoverable is lost.

    Guardrails, because this deletes a directory tree:
      * ``slug`` must be a bare directory name (no ``/``, ``\\``, or ``..``)
      * the resolved path must sit directly inside ``repositories/``
      * the target must exist and be a directory

    Returns the number of bytes freed. Raises :class:`DeleteError` if any
    guardrail fails, rather than deleting something unintended.
    """
    import shutil

    base = (repositories_dir or config.REPOSITORIES_DIR).resolve()
    if not slug or slug in (".", "..") or "/" in slug or "\\" in slug:
        raise DeleteError(f"Unsafe repository name: {slug!r}")

    candidate = base / slug
    if candidate.is_symlink():
        raise DeleteError(f"Refusing to delete a symlink: {slug}")
    target = candidate.resolve()
    # Must be a direct child of repositories/ — blocks traversal and symlinks.
    if target.parent != base:
        raise DeleteError(f"Refusing to delete outside {base}: {target}")
    if target == base:
        raise DeleteError("Refusing to delete the repositories root")
    if not target.exists():
        raise DeleteError(f"No such indexed repository: {slug}")
    if not target.is_dir():
        raise DeleteError(f"Not a directory: {target}")

    # Share the ingestion lock so the UI cannot delete an active build.
    from jobs.runner import RepoLock, LockError
    ctx = RepositoryContext(RepoRef("local", "deletion"), target)
    try:
        with RepoLock(ctx):
            freed = sum(f.stat().st_size for f in target.rglob("*")
                        if f.is_file() and not f.is_symlink())
            shutil.rmtree(target)
    except LockError as exc:
        raise DeleteError("An ingestion job is active; wait for it to finish.") from exc
    return freed
