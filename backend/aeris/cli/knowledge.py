"""`aeris knowledge ...`: build, extend, search and export the knowledge base (ADR-0010, docs/13, docs/19)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

knowledge_app = typer.Typer(help="Knowledge graph + RAG of data-science practice (build/add/search/stats/export)",
                            no_args_is_help=True)
console = Console(highlight=False)


def _workspace():
    from aeris.storage.workspace import Workspace

    return Workspace()


def _embed_fn():
    """Query embeddings when the base has vectors and an OpenAI key is configured; otherwise BM25 only."""
    from aeris.knowledge.store import get_kb
    from aeris.llm.adapter import LLMClient
    from aeris.llm.providers import PROVIDERS

    kb = get_kb(_workspace().root)
    if kb.embedding_model is None or not PROVIDERS[kb.embedding_model.split(":", 1)[0]].configured:
        return None
    cli = LLMClient()

    def fn(texts: list[str]):
        return cli.embed(texts, model_ref=kb.embedding_model or "", dimensions=kb.embedding_dims)[0]

    return fn


@knowledge_app.command("build")
def build(builtin: bool = typer.Option(False, "--builtin", help="rebuild the built-in base (maintainers)"),
          sources: Path | None = typer.Option(None, "--sources", help="sources.yaml (default: workspace's)"),
          out: Path | None = typer.Option(None, "--out", help="output directory"),
          max_usd: float = typer.Option(8.0, "--max-usd", help="hard cost cap for LLM + embedding calls"),
          extraction_model: str = typer.Option("openai:gpt-4.1-mini", "--extraction-model"),
          synthesis_model: str = typer.Option("openai:gpt-5.5", "--synthesis-model",
                                              help="'none' to skip discipline synthesis"),
          embedding_model: str = typer.Option("openai:text-embedding-3-small", "--embedding-model",
                                              help="'none' for a BM25-only base"),
          workers: int = typer.Option(8, "--workers")):
    """Fetch sources, extract concepts/relations/practice cards with an LLM, embed, and write the base."""
    import aeris.config  # noqa: F401  (loads .env)
    from aeris.knowledge.build import SOURCES_PATH, BuildConfig, Builder, load_sources
    from aeris.knowledge.store import BUILTIN_DIR

    ws = _workspace()
    if builtin:
        src_path, out_dir, origin, prefix = sources or SOURCES_PATH, out or BUILTIN_DIR, "extracted", ""
        cache = Path(__file__).resolve().parents[2] / ".kb_cache"
    else:
        src_path = sources or ws.knowledge_dir / "sources.yaml"
        out_dir, origin, prefix = out or ws.knowledge_dir, "user", "user:"
        cache = ws.knowledge_cache_dir
        if not src_path.exists():
            console.print(f"[red]no sources file at {src_path}[/red]; add one with `aeris knowledge add PATH_OR_URL`")
            raise typer.Exit(1)
    srcs = load_sources(src_path)
    cfg = BuildConfig(out_dir=out_dir, cache_dir=cache, sources=srcs, extraction_model=extraction_model,
                      synthesis_model=None if synthesis_model == "none" else synthesis_model,
                      embedding_model=None if embedding_model == "none" else embedding_model,
                      max_usd=max_usd, workers=workers, origin=origin, id_prefix=prefix,
                      log=lambda m: console.print(m, markup=False))
    if not builtin:
        cfg.synthesis_model = None  # user bases hold the user's own material only
    man = Builder(cfg).run()
    console.print(f"[green]built[/green] {out_dir} version {man.version}: {man.counts} (cost ${man.cost_usd:.2f})")


@knowledge_app.command("add")
def add(path_or_url: str, license: str = typer.Option("proprietary", "--license"),
        discipline: list[str] = typer.Option([], "--discipline", "-d", help="discipline id(s) from the taxonomy"),
        title: str = typer.Option("", "--title"), rebuild: bool = typer.Option(True, "--rebuild/--no-rebuild"),
        max_usd: float = typer.Option(2.0, "--max-usd")):
    """Add your own document (file or URL: .md/.rst/.txt/.html) to the workspace knowledge base and rebuild it."""
    from aeris.knowledge.build import load_taxonomy

    ws = _workspace()
    ws.knowledge_dir.mkdir(parents=True, exist_ok=True)
    sp = ws.knowledge_dir / "sources.yaml"
    data = yaml.safe_load(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    data = data or {}
    items = data.setdefault("sources", [])
    is_url = path_or_url.startswith(("http://", "https://"))
    loc = path_or_url if is_url else str(Path(path_or_url).expanduser().resolve())
    if not is_url and not Path(loc).is_file():
        console.print(f"[red]file not found:[/red] {loc}")
        raise typer.Exit(1)
    ext = loc.lower().rsplit(".", 1)[-1] if "." in loc.rsplit("/", 1)[-1] else ""
    fmt = {"rst": "rst", "md": "md", "markdown": "md", "html": "html", "htm": "html"}.get(ext, "html" if is_url else "text")
    valid = set(load_taxonomy()["disciplines"])
    bad = [d for d in discipline if d not in valid]
    if bad:
        console.print(f"[red]unknown discipline(s) {bad}[/red]; valid: {sorted(valid)}")
        raise typer.Exit(1)
    sid = re.sub(r"[^a-z0-9]+", "-", (title or Path(loc).stem).lower()).strip("-")[:60] or "doc"
    items[:] = [s for s in items if s.get("id") != sid]
    items.append({"id": sid, "url": loc, "format": fmt, "license": license, "publisher": "user", "title": title or sid,
                  "disciplines": discipline or ["model_selection"]})
    sp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    console.print(f"added source [bold]{sid}[/bold] to {sp}")
    if rebuild:
        build(builtin=False, sources=None, out=None, max_usd=max_usd, extraction_model="openai:gpt-4.1-mini",
              synthesis_model="none", embedding_model="openai:text-embedding-3-small", workers=6)


@knowledge_app.command("search")
def search(query: str, k: int = typer.Option(6, "-k"), phase: str | None = typer.Option(None, "--phase"),
           cards_only: bool = typer.Option(False, "--cards"), json_out: bool = typer.Option(False, "--json")):
    """Hybrid search over practice cards and source passages."""
    from aeris.knowledge.store import get_kb

    kb = get_kb(_workspace().root)
    hits = kb.search(query, k=k, kinds=("card",) if cards_only else ("card", "chunk"), phase=phase,
                     embed_fn=_embed_fn())
    if json_out:
        print(json.dumps([h.as_dict() for h in hits], ensure_ascii=False, indent=1))
        return
    for h in hits:
        if h.card is not None:
            c = h.card
            console.print(f"[bold cyan]{c.title}[/bold cyan] [{c.severity}] ({c.discipline}"
                          + (f"; when {', '.join(c.conditions)}" if c.conditions else "") + ")")
            console.print(f"  {c.guidance}\n  [dim]why: {c.rationale}[/dim]")
        elif h.chunk is not None:
            console.print(f"[bold]{h.chunk.heading}[/bold] [dim]{h.chunk.url} ({h.chunk.license})[/dim]")
            console.print("  " + h.chunk.text[:400].replace("\n", " ") + " ...")


@knowledge_app.command("stats")
def stats(json_out: bool = typer.Option(False, "--json")):
    """Counts per discipline, licenses and embedding info."""
    from aeris.knowledge.store import get_kb

    s = get_kb(_workspace().root).stats()
    if json_out:
        print(json.dumps(s, indent=1))
        return
    t = Table(title=f"Aeris knowledge base {s['version']}")
    t.add_column("item")
    t.add_column("value")
    for k in ("disciplines", "concepts", "relations", "cards", "chunks", "sources", "dense", "embedding_model"):
        t.add_row(k, str(s[k]))
    console.print(t)
    console.print("cards by discipline: " + ", ".join(f"{k}={v}" for k, v in s["cards_by_discipline"].items()))
    console.print("source licenses: " + ", ".join(f"{k}={v}" for k, v in s["licenses"].items()))


@knowledge_app.command("export")
def export(out: Path = typer.Option(Path("aeris-knowledge"), "--out"),
           fmt: list[str] = typer.Option(["json", "graphml", "jsonl", "markdown"], "--format", "-f")):
    """Export the graph (JSON node-link, GraphML for Gephi/Neo4j/yEd), a JSONL RAG corpus and a Markdown playbook."""
    from aeris.knowledge.exporters import EXPORTERS
    from aeris.knowledge.store import get_kb

    kb = get_kb(_workspace().root)
    out.mkdir(parents=True, exist_ok=True)
    for f in fmt:
        if f not in EXPORTERS:
            console.print(f"[red]unknown format {f}[/red]; choose from {list(EXPORTERS)}")
            raise typer.Exit(1)
        name, fn = EXPORTERS[f]
        p = fn(kb, out / name)
        console.print(f"wrote {p}")
