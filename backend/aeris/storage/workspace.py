"""Workspace path helpers (docs/09 §1)."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from aeris.config import get_settings


class PathOutsideWorkspace(ValueError):
    pass


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return s or "project"


class Workspace:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or get_settings().workspace).expanduser().resolve()

    @property
    def meta_dir(self) -> Path:
        return self.root / ".aeris"

    @property
    def db_path(self) -> Path:
        return self.meta_dir / "aeris.db"

    @property
    def llm_cache_dir(self) -> Path:
        return self.meta_dir / "llm_cache"

    @property
    def logs_dir(self) -> Path:
        return self.meta_dir / "logs"

    @property
    def projects_dir(self) -> Path:
        return self.root / "projects"

    @property
    def knowledge_dir(self) -> Path:
        """User knowledge base merged on top of the built-in one (ADR-0010)."""
        return self.root / "knowledge"

    @property
    def knowledge_cache_dir(self) -> Path:
        return self.meta_dir / "kb_cache"

    def init(self) -> None:
        for d in (self.meta_dir, self.llm_cache_dir, self.logs_dir, self.projects_dir):
            d.mkdir(parents=True, exist_ok=True)

    def project_dir(self, slug: str) -> Path:
        return self.projects_dir / slug

    def ensure_inside(self, p: Path) -> Path:
        rp = Path(p).expanduser().resolve()
        if self.root != rp and self.root not in rp.parents:
            raise PathOutsideWorkspace(f"path {rp} is outside workspace {self.root}")
        return rp

    def trash(self, slug: str) -> None:
        src = self.project_dir(slug)
        if src.exists():
            dst = self.root / ".trash" / slug
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            shutil.move(str(src), str(dst))


class ProjectPaths:
    """Paths inside one project directory."""

    SUBDIRS = ("uploads", "datasets", "profiles", "plots", "splits", "pipelines", "trials", "studies",
               "models", "runs", "deployments", "artifacts", "augmentations")

    def __init__(self, root: Path) -> None:
        self.root = root

    def init(self) -> None:
        for d in self.SUBDIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)

    def __getattr__(self, item: str) -> Path:
        if item in self.SUBDIRS:
            return self.root / item
        raise AttributeError(item)

    @property
    def config_path(self) -> Path:
        return self.root / "aeris.yaml"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
