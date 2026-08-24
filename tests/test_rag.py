from src.citations import (
    add_source_ids,
    consolidate_sources,
    format_citation,
    validate_citations,
)
from src.rag_pipeline import build_context


def test_citation_generation():
    sources = add_source_ids([{
        "company": "MSFT",
        "document": "Annual.pdf",
        "page": 42,
        "text": "Azure grew."
    }])
    assert sources[0]["source_id"] == "S1"
    assert format_citation(sources[0]) == "[MSFT | Annual.pdf | p. 42]"


def test_duplicate_page_sources_are_consolidated():
    sources = add_source_ids([
        {"company": "MSFT", "document": "Annual.pdf", "page": 42, "text": "Azure grew."},
        {"company": "MSFT", "document": "Annual.pdf", "page": 42, "text": "Cloud revenue increased."},
        {"company": "MSFT", "document": "Annual.pdf", "page": 43, "text": "Another page."},
    ])
    assert len(sources) == 2
    assert sources[0]["source_id"] == "S1"
    assert "Azure grew." in sources[0]["text"]
    assert "Cloud revenue increased." in sources[0]["text"]


def test_context_contains_source_id():
    sources = add_source_ids([{
        "company": "MSFT",
        "document": "Annual.pdf",
        "page": 42,
        "text": "Azure grew."
    }])
    context = build_context(sources)
    assert "S1" in context
    assert "Azure grew." in context


def test_invalid_citation_is_detected():
    audit = validate_citations(
        "Revenue increased [S1]. This other claim is [S99].",
        [{"source_id": "S1", "company": "MSFT", "document": "A.pdf", "page": 1}],
    )
    assert audit["valid_source_ids"] == ["S1"]
    assert audit["invalid_source_ids"] == ["S99"]
    assert audit["has_invalid_citations"] is True
