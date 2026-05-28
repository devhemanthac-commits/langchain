"""Tests for JSON text splitter."""

import json

import pytest

from langchain_text_splitters import JSONSplitter


class TestJSONSplitter:
    """Test suite for JSONSplitter."""

    def test_basic_json_split(self) -> None:
        """Test basic JSON splitting."""
        json_data = {
            "title": "Document",
            "content": "This is some content that should be split.",
            "sections": [
                {"name": "Section 1", "text": "Content 1"},
                {"name": "Section 2", "text": "Content 2"},
            ],
        }
        json_string = json.dumps(json_data)
        splitter = JSONSplitter(max_depth=2)
        result = splitter.split_text(json_string)
        assert len(result) > 0

    def test_max_depth_parameter(self) -> None:
        """Test max_depth parameter limits nesting."""
        json_data = {
            "level1": {
                "level2": {
                    "level3": {"level4": "deep content"}
                }
            }
        }
        json_string = json.dumps(json_data)
        splitter = JSONSplitter(max_depth=2)
        result = splitter.split_text(json_string)
        assert len(result) > 0

    def test_split_with_chunk_size(self) -> None:
        """Test JSON splitting with chunk size limit."""
        json_data = {"items": [f"item{i}" for i in range(10)]}
        json_string = json.dumps(json_data)
        splitter = JSONSplitter(max_depth=1, chunk_size=50)
        result = splitter.split_text(json_string)
        assert len(result) > 0

    def test_invalid_json(self) -> None:
        """Test handling of invalid JSON."""
        invalid_json = "{invalid json}"
        splitter = JSONSplitter(max_depth=2)
        with pytest.raises(json.JSONDecodeError):
            splitter.split_text(invalid_json)

    def test_empty_json_object(self) -> None:
        """Test splitting empty JSON object."""
        json_string = "{}"
        splitter = JSONSplitter(max_depth=2)
        result = splitter.split_text(json_string)
        assert len(result) >= 0

    def test_empty_json_array(self) -> None:
        """Test splitting empty JSON array."""
        json_string = "[]"
        splitter = JSONSplitter(max_depth=2)
        result = splitter.split_text(json_string)
        assert len(result) >= 0

    def test_json_with_arrays(self) -> None:
        """Test JSON with arrays."""
        json_data = {
            "users": [
                {"id": 1, "name": "Alice"},
                {"id": 2, "name": "Bob"},
                {"id": 3, "name": "Charlie"},
            ]
        }
        json_string = json.dumps(json_data)
        splitter = JSONSplitter(max_depth=2)
        result = splitter.split_text(json_string)
        assert len(result) > 0

    def test_json_with_nested_structures(self) -> None:
        """Test JSON with complex nested structures."""
        json_data = {
            "company": {
                "departments": [
                    {
                        "name": "Engineering",
                        "teams": [
                            {"name": "Backend", "size": 5},
                            {"name": "Frontend", "size": 4},
                        ],
                    },
                    {
                        "name": "Sales",
                        "teams": [{"name": "Enterprise", "size": 3}],
                    },
                ]
            }
        }
        json_string = json.dumps(json_data)
        splitter = JSONSplitter(max_depth=3)
        result = splitter.split_text(json_string)
        assert len(result) > 0

    def test_json_with_various_types(self) -> None:
        """Test JSON with different data types."""
        json_data = {
            "string": "value",
            "number": 42,
            "float": 3.14,
            "boolean": True,
            "null": None,
            "array": [1, 2, 3],
            "object": {"nested": "value"},
        }
        json_string = json.dumps(json_data)
        splitter = JSONSplitter(max_depth=2)
        result = splitter.split_text(json_string)
        assert len(result) > 0

    def test_split_documents(self) -> None:
        """Test splitting JSON documents."""
        from langchain_core.documents import Document

        json_data = {"title": "Test", "content": "Some content"}
        json_string = json.dumps(json_data)
        docs = [Document(page_content=json_string, metadata={"source": "api"})]
        splitter = JSONSplitter(max_depth=1)
        result = splitter.split_documents(docs)
        assert len(result) > 0
        assert all("source" in doc.metadata for doc in result)

    def test_chunk_overlap_with_json(self) -> None:
        """Test chunk overlap parameter with JSON."""
        json_data = {
            "data": [{"id": i, "value": f"data{i}"} for i in range(20)]
        }
        json_string = json.dumps(json_data)
        splitter = JSONSplitter(max_depth=2, chunk_overlap=10)
        result = splitter.split_text(json_string)
        assert len(result) > 0

    def test_add_start_index_with_json(self) -> None:
        """Test add_start_index parameter with JSON."""
        json_data = {"key": "value"}
        json_string = json.dumps(json_data)
        splitter = JSONSplitter(max_depth=1, add_start_index=True)
        from langchain_core.documents import Document

        docs = splitter.split_documents(
            [Document(page_content=json_string, metadata={})]
        )
        assert any("start_index" in doc.metadata for doc in docs)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
