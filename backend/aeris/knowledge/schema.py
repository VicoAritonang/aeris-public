"""Knowledge base records (ADR-0010, docs/19). Stored as JSONL under a knowledge data directory."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ConceptKind = Literal["technique", "metric", "model_family", "pitfall", "principle", "data_issue", "statistic",
                      "library", "concept"]
RelationType = Literal["mitigates", "causes", "detects", "requires", "evaluates", "alternative_to", "part_of",
                       "applies_to", "contraindicated_for", "implemented_by"]
Severity = Literal["info", "advice", "warning"]
Origin = Literal["extracted", "synthesized", "user"]


class Source(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    url: str
    format: Literal["rst", "md", "html", "wikipedia", "text"] = "html"
    license: str
    publisher: str = ""
    title: str = ""
    disciplines: list[str] = Field(default_factory=list)
    max_chunks: int | None = None  # cap per source (Wikipedia defaults to 10: lead and early sections)


class Chunk(BaseModel):
    id: str
    source_id: str
    heading: str
    text: str
    url: str
    license: str
    disciplines: list[str] = Field(default_factory=list)


class Concept(BaseModel):
    id: str
    name: str
    kind: ConceptKind = "concept"
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    disciplines: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)


class Relation(BaseModel):
    src: str
    rel: RelationType
    dst: str
    chunk_ids: list[str] = Field(default_factory=list)


class PracticeCard(BaseModel):
    """One actionable professional practice. `conditions` use the taxonomy vocabulary (all must hold)."""

    id: str
    title: str
    guidance: str
    rationale: str = ""
    discipline: str
    phases: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    severity: Severity = "advice"
    concepts: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    origin: Origin = "extracted"


class Discipline(BaseModel):
    id: str
    name: str
    description: str
    phases: list[str] = Field(default_factory=list)
    overview: str = ""  # synthesized summary of the discipline's key principles


class Manifest(BaseModel):
    version: str
    built_at: str
    embedding_model: str | None = None
    embedding_dims: int | None = None
    extraction_model: str | None = None
    synthesis_model: str | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    cost_usd: float = 0.0


# ---------------------------------------------------------------- LLM extraction schema (structured output)
class XConcept(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="canonical lowercase name, e.g. 'stratified k-fold', 'target encoding'")
    kind: ConceptKind
    description: str = Field(description="one sentence, max 30 words")


class XRelation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    src: str = Field(description="concept name (must be in concepts)")
    rel: RelationType
    dst: str = Field(description="concept name (must be in concepts)")


class XCard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(description="short imperative title, max 10 words")
    guidance: str = Field(description="what a professional data scientist should do, imperative, max 60 words")
    rationale: str = Field(description="why, max 40 words")
    discipline: str = Field(description="one discipline id from the list")
    phases: list[str] = Field(description="workflow phases where this applies")
    conditions: list[str] = Field(description="dataset conditions that must hold; empty if always applicable")
    severity: Severity
    concepts: list[str] = Field(description="concept names this card is about")


class ChunkExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    concepts: list[XConcept]
    relations: list[XRelation]
    cards: list[XCard]


class DisciplineSynthesis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    overview: str = Field(description="120-200 words: the discipline's core principles as a senior practitioner")
    cards: list[XCard] = Field(description="5-10 high-value practices missing from or underrepresented in the evidence")
