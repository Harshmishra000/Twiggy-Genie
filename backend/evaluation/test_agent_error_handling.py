import asyncio
import json
import os
import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.security import HTTPAuthorizationCredentials
from groq import RateLimitError

os.environ.setdefault("ADMIN_API_KEY", "unit-test-admin-key")
os.environ.setdefault("INTERNAL_API_KEY", "unit-test-internal-key")
os.environ.setdefault("GROQ_API_KEY", "unit-test-groq-key")

from backend.app import main as api_main
from backend.app.services import agent as agent_module


def rate_limit_error():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return RateLimitError("mocked rate limit", response=response, body={"error": "mocked"})


class AgentErrorHandlingTests(unittest.TestCase):
    def test_classifies_rate_limit_timeout_and_upstream_failure(self):
        self.assertEqual(api_main.classify_agent_failure(rate_limit_error()), "rate_limit")
        nested = ExceptionGroup("outer", [ValueError("wrapper"), ExceptionGroup("inner", [rate_limit_error()])])
        nested = ExceptionGroup(
            "outer", [ValueError("wrapper"), ExceptionGroup("inner", [rate_limit_error()])]
        )
        self.assertEqual(api_main.classify_agent_failure(nested), "rate_limit")
        self.assertEqual(api_main.classify_agent_failure(TimeoutError("mocked timeout")), "timeout")
        upstream = SimpleNamespace(status_code=503)
        self.assertEqual(api_main.classify_agent_failure(upstream), "upstream_unavailable")
        self.assertEqual(api_main.classify_agent_failure(RuntimeError("mocked")), "agent_failure")