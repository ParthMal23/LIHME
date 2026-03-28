"""Tests for Phase 8 (EXTR-02): JSON repair integration in extractor pipeline."""

import pytest
from unittest.mock import AsyncMock, patch


class TestJsonRepairIntegration:
    @pytest.mark.asyncio
    @patch("app.memory.extractor._call_ollama", new_callable=AsyncMock)
    async def test_truncated_json_repaired(self, mock_ollama):
        """Truncated LLM output recovers a valid result instead of NOOP."""
        from app.memory.extractor import _parse_with_retry
        mock_ollama.return_value = '[{"entity": "name", "value": "Aarav"'
        result = await _parse_with_retry("User: My name is Aarav")
        assert isinstance(result, list)
        assert len(result) > 0
        assert isinstance(result[0], dict)

    @pytest.mark.asyncio
    @patch("app.memory.extractor._call_ollama", new_callable=AsyncMock)
    async def test_valid_json_passes_through_unchanged(self, mock_ollama):
        """Valid JSON is not corrupted by repair step."""
        from app.memory.extractor import _parse_with_retry
        mock_ollama.return_value = '[{"operation": "ADD", "fact": "Name is Aarav"}]'
        result = await _parse_with_retry("User: My name is Aarav")
        assert result[0]["operation"] == "ADD"
        assert result[0]["fact"] == "Name is Aarav"

    @pytest.mark.asyncio
    @patch("app.memory.extractor._call_ollama", new_callable=AsyncMock)
    async def test_totally_garbled_input_falls_back_to_noop(self, mock_ollama):
        """Garbled output that repair cannot fix returns NOOP, not an exception."""
        from app.memory.extractor import _parse_with_retry
        mock_ollama.return_value = "xyz garbled not json at all %%% ###"
        result = await _parse_with_retry("some conversation")
        assert result == [{"operation": "NOOP"}]
