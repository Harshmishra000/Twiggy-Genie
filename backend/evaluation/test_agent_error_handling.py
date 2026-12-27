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
    def test_groq_error_details_are_safe_and_include_request_id(self):
        response = httpx.Response(
            429,
            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
            headers={"x-request-id": "req-safe-123"},
        )
        error = SimpleNamespace(
            body={
                "error": {
                    "code": "rate_limit_exceeded",
                    "message": "limit hit gsk_secret Bearer abc123 user@example.com",
                }
            },
            response=response,
        )

        details = agent_module.groq_error_details(error)

        self.assertEqual(details["code"], "rate_limit_exceeded")
        self.assertEqual(details["request_id"], "req-safe-123")
        self.assertIn("[REDACTED_KEY]", details["message"])
        self.assertIn("Bearer [REDACTED]", details["message"])
        self.assertIn("[REDACTED_EMAIL]", details["message"])
        self.assertNotIn("gsk_secret", details["message"])
        self.assertNotIn("abc123", details["message"])
        self.assertNotIn("user@example.com", details["message"])

    def test_safe_rate_headers_include_only_approved_headers(self):
        response = httpx.Response(
            429,
            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
            headers={
                "retry-after": "21",
                "x-ratelimit-remaining-tokens": "4208",
                "authorization": "Bearer hidden",
            },
        )

        headers = agent_module.safe_rate_limit_headers(response)

        self.assertEqual(headers, {
            "retry-after": "21",
            "x-ratelimit-remaining-tokens": "4208",
        })
        self.assertNotIn("authorization", headers)

    def test_completion_usage_accumulates_provider_totals(self):
        totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        agent_module.record_completion_usage(
            totals,
            SimpleNamespace(usage=SimpleNamespace(
                prompt_tokens=11, completion_tokens=3, total_tokens=14
            )),
        )
        agent_module.record_completion_usage(
            totals,
            SimpleNamespace(usage=SimpleNamespace(
                prompt_tokens=5, completion_tokens=2, total_tokens=7
            )),
        )

        self.assertEqual(totals, {
            "prompt_tokens": 16,
            "completion_tokens": 5,
            "total_tokens": 21,
        })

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