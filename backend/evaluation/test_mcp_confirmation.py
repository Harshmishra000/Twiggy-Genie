import importlib.util
import inspect
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.models.user import User

os.environ.setdefault("INTERNAL_API_KEY", "test-internal-key")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVER_PATH = PROJECT_ROOT / "mcp-server" / "server.py"
SPEC = importlib.util.spec_from_file_location("twiggy_mcp_server_test", SERVER_PATH)
MCP_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MCP_MODULE)


class MCPConfirmationTests(unittest.TestCase):
    def test_tool_needs_confirmation_id_without_a_private_client_secret(self):
        parameters = inspect.signature(MCP_MODULE.place_order).parameters
        self.assertIn("confirmation_id", parameters)
        self.assertNotIn("approval_proof", parameters)

    def test_remove_tool_targets_only_the_requested_dish(self):
        with (
            patch.object(MCP_MODULE, "get_user_token", return_value="test-token"),
            patch.object(
                MCP_MODULE,
                "call_backend",
                return_value={"message": "Item removed from cart"},
            ) as backend_call,
        ):
            result = MCP_MODULE.remove_from_cart("d0042")

        self.assertEqual(result["message"], "Item removed from cart")
        backend_call.assert_called_once_with(
            "DELETE", "/api/cart/D0042", "test-token"
        )

    def test_high_value_order_needs_two_separate_tool_calls(self):
        with (
            patch.object(MCP_MODULE, "get_user_token", return_value="test-token"),
            patch.object(
                MCP_MODULE,
                "call_backend",
                return_value={
                    "additional_approval_required": True,
                    "total_price": 2400,
                    "approval_stage": "additional_pending",
                },
            ) as backend_call,
        ):
            pending = MCP_MODULE.place_order("preview-id")

        self.assertEqual(pending["approval_stage"], "additional_pending")
        self.assertEqual(backend_call.call_count, 1)

        with (
            patch.object(MCP_MODULE, "get_user_token", return_value="test-token"),
            patch.object(
                MCP_MODULE,
                "call_backend",
                side_effect=[None, {"order": {"order_id": "ORD-TEST"}}],
            ) as backend_call,
        ):
            placed = MCP_MODULE.place_order(
                "preview-id",
                additional_approval=True,
            )

        self.assertEqual(placed["order"]["order_id"], "ORD-TEST")
        self.assertEqual(backend_call.call_count, 2)
        self.assertIn("/additional", backend_call.call_args_list[0].args[1])
        self.assertEqual(backend_call.call_args_list[1].args[1], "/api/orders/place")


class MCPTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_authenticated_streamable_client_discovers_order_tool_schema(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        User.__table__.create(bind=engine)
        session_factory = sessionmaker(bind=engine)
        token = "mcp-discovery-test-token"
        with session_factory() as db:
            db.add(User(
                user_id="USR-MCP-TEST",
                token=token,
                city="Pune",
                diet="veg",
                allergens=[],
                budget=500,
            ))
            db.commit()

        try:
            with patch.object(MCP_MODULE, "SessionLocal", session_factory):
                async with MCP_MODULE.app.router.lifespan_context(MCP_MODULE.app):
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=MCP_MODULE.app),
                        base_url="http://127.0.0.1:8001",
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=10,
                    ) as http_client:
                        async with streamable_http_client(
                            "http://127.0.0.1:8001/mcp",
                            http_client=http_client,
                        ) as (read_stream, write_stream):
                            async with ClientSession(read_stream, write_stream) as session:
                                await session.initialize()
                                result = await session.list_tools()

            tools = {tool.name: tool for tool in result.tools}
            expected_tools = {
                "search_restaurants",
                "get_menu",
                "set_cart_budget",
                "add_to_cart",
                "set_cart_quantity",
                "remove_from_cart",
                "view_cart",
                "preview_order",
                "place_order",
                "track_order",
                "cancel_order",
            }
            self.assertEqual(set(tools), expected_tools)
            for tool in tools.values():
                with self.subTest(tool=tool.name):
                    self.assertEqual(tool.input_schema.get("type"), "object")
                    self.assertIsInstance(tool.input_schema.get("properties"), dict)
            self.assertIn("search_restaurants", tools)
            self.assertIn("preview_order", tools)
            self.assertIn("place_order", tools)
            self.assertIn("remove_from_cart", tools)
            properties = tools["place_order"].input_schema["properties"]
            self.assertIn("confirmation_id", properties)
            self.assertIn("additional_approval", properties)
            self.assertNotIn("approval_proof", properties)
        finally:
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
