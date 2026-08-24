from src.chunker import chunk_pages


def test_chunking_preserves_metadata():
    pages = [{
        "text": "Revenue increased strongly.\n\n" * 50,
        "company": "TEST",
        "document": "test.pdf",
        "document_type": "Annual Report",
        "page": 3,
        "reporting_year": 2024,
    }]
    chunks = chunk_pages(pages, chunk_size=50, overlap=10)
    assert chunks
    assert chunks[0]["company"] == "TEST"
    assert chunks[0]["page"] == 3
    assert chunks[0]["chunk_id"].startswith("TEST_")
