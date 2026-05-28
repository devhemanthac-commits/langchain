"""Tests for MarkdownTextSplitter."""

import pytest

from langchain_text_splitters import MarkdownTextSplitter


class TestMarkdownTextSplitter:
    """Test suite for MarkdownTextSplitter."""

    def test_basic_markdown_split(self) -> None:
        """Test basic markdown splitting by headers."""
        text = """# Header 1

Content for header 1.

## Header 2

Content for header 2.

### Header 3

Content for header 3.
"""
        splitter = MarkdownTextSplitter(chunk_size=100, chunk_overlap=0)
        result = splitter.split_text(text)
        assert len(result) > 0
        assert all(isinstance(chunk, str) for chunk in result)

    def test_preserves_markdown_structure(self) -> None:
        """Test that markdown structure is preserved."""
        text = "# Title\n\nContent here."
        splitter = MarkdownTextSplitter(chunk_size=100)
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_split_by_multiple_header_levels(self) -> None:
        """Test splitting by different header levels."""
        text = """# H1
Content 1
## H2
Content 2
### H3
Content 3"""
        splitter = MarkdownTextSplitter(chunk_size=50, chunk_overlap=0)
        result = splitter.split_text(text)
        assert len(result) > 1

    def test_split_documents(self) -> None:
        """Test splitting markdown documents."""
        from langchain_core.documents import Document

        text = "# Header\n\nContent\n\n## Subheader\n\nMore content"
        docs = [Document(page_content=text, metadata={"source": "markdown"})]
        splitter = MarkdownTextSplitter(chunk_size=50)
        result = splitter.split_documents(docs)
        assert len(result) > 0
        assert all("source" in doc.metadata for doc in result)

    def test_empty_markdown(self) -> None:
        """Test splitting empty markdown."""
        splitter = MarkdownTextSplitter(chunk_size=100)
        result = splitter.split_text("")
        assert result == [""] or result == []

    def test_markdown_with_code_blocks(self) -> None:
        """Test markdown with code blocks."""
        text = """# Python Example

```python
def hello():
    print("world")
```

This is code.
"""
        splitter = MarkdownTextSplitter(chunk_size=100)
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_markdown_with_lists(self) -> None:
        """Test markdown with lists."""
        text = """# Items

- Item 1
- Item 2
- Item 3

More content here.
"""
        splitter = MarkdownTextSplitter(chunk_size=50)
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_markdown_with_inline_formatting(self) -> None:
        """Test markdown with bold, italic, etc."""
        text = "# Title\n\nThis is **bold** and *italic* text."
        splitter = MarkdownTextSplitter(chunk_size=100)
        result = splitter.split_text(text)
        assert len(result) > 0

    def test_markdown_overlap(self) -> None:
        """Test chunk overlap in markdown."""
        text = "# Header\n\n" + "Content line\n" * 20
        splitter = MarkdownTextSplitter(chunk_size=50, chunk_overlap=10)
        result = splitter.split_text(text)
        assert len(result) > 1

    def test_add_start_index(self) -> None:
        """Test adding start index to markdown chunks."""
        text = "# Header\n\nContent here."
        splitter = MarkdownTextSplitter(chunk_size=50, add_start_index=True)
        from langchain_core.documents import Document

        docs = splitter.split_documents(
            [Document(page_content=text, metadata={})]
        )
        assert any("start_index" in doc.metadata for doc in docs)

    def test_strip_whitespace(self) -> None:
        """Test whitespace stripping."""
        text = "# Header  \n\n  Content  "
        splitter = MarkdownTextSplitter(
            chunk_size=100, strip_whitespace=True
        )
        result = splitter.split_text(text)
        for chunk in result:
            if chunk and chunk.strip():
                assert chunk == chunk.strip() or chunk[0] == "#"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
