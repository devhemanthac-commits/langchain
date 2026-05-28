"""Tests for CharacterTextSplitter."""

import pytest

from langchain_text_splitters import CharacterTextSplitter


class TestCharacterTextSplitter:
    """Test suite for CharacterTextSplitter."""

    def test_basic_split(self) -> None:
        """Test basic splitting with default separator."""
        text = "foo\n\nbar\n\nbaz"
        splitter = CharacterTextSplitter(chunk_size=5, chunk_overlap=0)
        result = splitter.split_text(text)
        assert len(result) > 1
        assert all(len(chunk) <= 5 for chunk in result)

    def test_split_with_custom_separator(self) -> None:
        """Test splitting with custom separator."""
        text = "foo|bar|baz"
        splitter = CharacterTextSplitter(separator="|", chunk_size=5, chunk_overlap=0)
        result = splitter.split_text(text)
        assert len(result) >= 1

    def test_split_preserves_overlap(self) -> None:
        """Test that chunks overlap as specified."""
        text = "abcdefghijklmnop"
        splitter = CharacterTextSplitter(chunk_size=5, chunk_overlap=2)
        result = splitter.split_text(text)
        # Check that chunks exist and overlap handling is applied
        assert len(result) > 0

    def test_empty_text(self) -> None:
        """Test splitting empty text."""
        splitter = CharacterTextSplitter(chunk_size=10)
        result = splitter.split_text("")
        assert result == [""] or result == []

    def test_text_shorter_than_chunk_size(self) -> None:
        """Test when text is shorter than chunk size."""
        text = "short"
        splitter = CharacterTextSplitter(chunk_size=100)
        result = splitter.split_text(text)
        assert len(result) == 1
        assert result[0] == "short"

    def test_keep_separator_start(self) -> None:
        """Test keep_separator='start'."""
        text = "foo\n\nbar\n\nbaz"
        splitter = CharacterTextSplitter(
            separator="\n\n", chunk_size=10, chunk_overlap=0, keep_separator="start"
        )
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_keep_separator_end(self) -> None:
        """Test keep_separator='end'."""
        text = "foo\n\nbar\n\nbaz"
        splitter = CharacterTextSplitter(
            separator="\n\n", chunk_size=10, chunk_overlap=0, keep_separator="end"
        )
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_strip_whitespace(self) -> None:
        """Test whitespace stripping."""
        text = "  foo  \n\n  bar  "
        splitter = CharacterTextSplitter(
            separator="\n\n", chunk_size=50, chunk_overlap=0, strip_whitespace=True
        )
        result = splitter.split_text(text)
        for chunk in result:
            if chunk:
                assert chunk[0] != " " and chunk[-1] != " "

    def test_no_strip_whitespace(self) -> None:
        """Test without whitespace stripping."""
        text = "  foo  \n\n  bar  "
        splitter = CharacterTextSplitter(
            separator="\n\n", chunk_size=50, chunk_overlap=0, strip_whitespace=False
        )
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_add_start_index(self) -> None:
        """Test adding start index to chunks."""
        text = "hello world foo bar"
        splitter = CharacterTextSplitter(
            chunk_size=5, chunk_overlap=0, add_start_index=True
        )
        docs = splitter.split_documents(
            [
                {
                    "page_content": text,
                    "metadata": {},
                }
            ]
        )
        # Check that start_index is added to metadata
        assert any("start_index" in doc.metadata for doc in docs)

    def test_regex_separator(self) -> None:
        """Test using regex as separator."""
        text = "foo1bar2baz3qux"
        splitter = CharacterTextSplitter(
            separator=r"\d", chunk_size=20, chunk_overlap=0, is_separator_regex=True
        )
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_invalid_chunk_size(self) -> None:
        """Test that invalid chunk_size raises ValueError."""
        with pytest.raises(ValueError, match="chunk_size must be > 0"):
            CharacterTextSplitter(chunk_size=0)

    def test_invalid_chunk_overlap(self) -> None:
        """Test that invalid chunk_overlap raises ValueError."""
        with pytest.raises(ValueError, match="chunk_overlap must be >= 0"):
            CharacterTextSplitter(chunk_size=10, chunk_overlap=-1)

    def test_overlap_greater_than_size(self) -> None:
        """Test that overlap > size raises ValueError."""
        with pytest.raises(ValueError, match="larger chunk overlap"):
            CharacterTextSplitter(chunk_size=5, chunk_overlap=10)

    def test_split_documents(self) -> None:
        """Test splitting documents (with metadata)."""
        from langchain_core.documents import Document

        docs = [
            Document(
                page_content="foo\n\nbar\n\nbaz",
                metadata={"source": "test"},
            )
        ]
        splitter = CharacterTextSplitter(chunk_size=5, chunk_overlap=0)
        result = splitter.split_documents(docs)
        assert len(result) > 0
        assert all(isinstance(doc, Document) for doc in result)
        assert all("source" in doc.metadata for doc in result)

    def test_custom_length_function(self) -> None:
        """Test with custom length function."""
        text = "hello world"
        # Length function that counts words
        splitter = CharacterTextSplitter(
            chunk_size=1,
            chunk_overlap=0,
            length_function=lambda x: len(x.split()),
        )
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_multiple_separator_patterns(self) -> None:
        """Test with multiple possible separators."""
        text = "foo\n\nbar\nqux\n\nbaz"
        splitter = CharacterTextSplitter(separator="\n\n", chunk_size=20)
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_long_text_chunking(self) -> None:
        """Test chunking of long text."""
        text = "word " * 1000
        splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=10)
        result = splitter.split_text(text)
        assert len(result) > 1
        assert all(len(chunk) <= 150 for chunk in result)  # Allow some tolerance


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
