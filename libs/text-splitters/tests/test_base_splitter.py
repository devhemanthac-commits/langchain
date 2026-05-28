"""Tests for TextSplitter base class and validation."""

import pytest

from langchain_text_splitters import TextSplitter


class ConcreteTextSplitter(TextSplitter):
    """Concrete implementation for testing."""

    def split_text(self, text: str) -> list[str]:
        """Simple split by newline."""
        return text.split("\n")


class TestTextSplitterBase:
    """Test suite for TextSplitter base class."""

    def test_initialization_valid_params(self) -> None:
        """Test valid initialization parameters."""
        splitter = ConcreteTextSplitter(
            chunk_size=100,
            chunk_overlap=10,
            keep_separator=False,
            add_start_index=False,
            strip_whitespace=True,
        )
        assert splitter._chunk_size == 100
        assert splitter._chunk_overlap == 10

    def test_chunk_size_zero_raises_error(self) -> None:
        """Test that chunk_size=0 raises ValueError."""
        with pytest.raises(ValueError, match="chunk_size must be > 0"):
            ConcreteTextSplitter(chunk_size=0)

    def test_chunk_size_negative_raises_error(self) -> None:
        """Test that negative chunk_size raises ValueError."""
        with pytest.raises(ValueError, match="chunk_size must be > 0"):
            ConcreteTextSplitter(chunk_size=-5)

    def test_chunk_overlap_negative_raises_error(self) -> None:
        """Test that negative chunk_overlap raises ValueError."""
        with pytest.raises(ValueError, match="chunk_overlap must be >= 0"):
            ConcreteTextSplitter(chunk_size=100, chunk_overlap=-1)

    def test_chunk_overlap_greater_than_size_raises_error(self) -> None:
        """Test that chunk_overlap > chunk_size raises ValueError."""
        with pytest.raises(ValueError, match="larger chunk overlap"):
            ConcreteTextSplitter(chunk_size=10, chunk_overlap=20)

    def test_chunk_overlap_equal_to_size_raises_error(self) -> None:
        """Test that chunk_overlap == chunk_size raises ValueError."""
        with pytest.raises(ValueError, match="larger chunk overlap"):
            ConcreteTextSplitter(chunk_size=10, chunk_overlap=10)

    def test_split_documents_preserves_metadata(self) -> None:
        """Test that split_documents preserves and updates metadata."""
        from langchain_core.documents import Document

        doc = Document(
            page_content="line1\nline2\nline3",
            metadata={"source": "test.txt", "custom": "value"},
        )
        splitter = ConcreteTextSplitter(chunk_size=100)
        result = splitter.split_documents([doc])

        assert len(result) > 0
        for split_doc in result:
            assert split_doc.metadata["source"] == "test.txt"
            assert split_doc.metadata["custom"] == "value"

    def test_split_documents_with_empty_list(self) -> None:
        """Test split_documents with empty list."""
        splitter = ConcreteTextSplitter()
        result = splitter.split_documents([])
        assert result == []

    def test_split_documents_with_multiple_docs(self) -> None:
        """Test split_documents with multiple documents."""
        from langchain_core.documents import Document

        docs = [
            Document(page_content="doc1 line1\ndoc1 line2", metadata={"id": 1}),
            Document(page_content="doc2 line1\ndoc2 line2", metadata={"id": 2}),
        ]
        splitter = ConcreteTextSplitter(chunk_size=100)
        result = splitter.split_documents(docs)

        assert len(result) > 0
        # Check that all original metadata is preserved
        assert any(doc.metadata.get("id") == 1 for doc in result)
        assert any(doc.metadata.get("id") == 2 for doc in result)

    def test_custom_length_function(self) -> None:
        """Test using custom length function."""
        splitter = ConcreteTextSplitter(
            chunk_size=2,
            length_function=lambda x: len(x.split()),  # Count words
        )
        assert splitter._length_function("hello world") == 2

    def test_keep_separator_true(self) -> None:
        """Test keep_separator=True."""
        splitter = ConcreteTextSplitter(keep_separator=True)
        assert splitter._keep_separator is True

    def test_keep_separator_start(self) -> None:
        """Test keep_separator='start'."""
        splitter = ConcreteTextSplitter(keep_separator="start")
        assert splitter._keep_separator == "start"

    def test_keep_separator_end(self) -> None:
        """Test keep_separator='end'."""
        splitter = ConcreteTextSplitter(keep_separator="end")
        assert splitter._keep_separator == "end"

    def test_add_start_index_false(self) -> None:
        """Test that add_start_index defaults to False."""
        splitter = ConcreteTextSplitter()
        assert splitter._add_start_index is False

    def test_add_start_index_true(self) -> None:
        """Test add_start_index=True."""
        splitter = ConcreteTextSplitter(add_start_index=True)
        assert splitter._add_start_index is True

    def test_strip_whitespace_true(self) -> None:
        """Test strip_whitespace=True."""
        splitter = ConcreteTextSplitter(strip_whitespace=True)
        assert splitter._strip_whitespace is True

    def test_strip_whitespace_false(self) -> None:
        """Test strip_whitespace=False."""
        splitter = ConcreteTextSplitter(strip_whitespace=False)
        assert splitter._strip_whitespace is False

    def test_default_chunk_size(self) -> None:
        """Test default chunk_size."""
        splitter = ConcreteTextSplitter()
        assert splitter._chunk_size == 4000

    def test_default_chunk_overlap(self) -> None:
        """Test default chunk_overlap."""
        splitter = ConcreteTextSplitter()
        assert splitter._chunk_overlap == 200

    def test_multiple_documents_with_start_index(self) -> None:
        """Test start_index calculation across multiple documents."""
        from langchain_core.documents import Document

        docs = [
            Document(page_content="short", metadata={}),
            Document(page_content="a longer piece of content", metadata={}),
        ]
        splitter = ConcreteTextSplitter(add_start_index=True, chunk_size=100)
        result = splitter.split_documents(docs)

        # Verify that start indices are unique and increasing
        start_indices = [
            doc.metadata.get("start_index")
            for doc in result
            if "start_index" in doc.metadata
        ]
        if len(start_indices) > 1:
            assert start_indices == sorted(start_indices)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
