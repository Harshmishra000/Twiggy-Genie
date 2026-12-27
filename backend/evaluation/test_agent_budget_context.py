import os
import unittest
from types import SimpleNamespace

from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

os.environ.setdefault("ADMIN_API_KEY", "agent-budget-test-admin")
os.environ.setdefault("INTERNAL_API_KEY", "agent-budget-test-internal")

from backend.app.database import Base
from backend.app.main import view_cart
from backend.app.models.cart import Cart
from backend.app.models.cart_constraint import CartConstraint
from backend.app.services.agent import (
    build_agent_budget_context,
    format_agent_budget_context,
    load_authenticated_agent_context,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class SequencedProfileCartClient:
    def __init__(self, snapshots):
        self.snapshots = iter(snapshots)
        self.requested_urls = []
        self.current_profile = None

    async def get(self, url):
        self.requested_urls.append(url)
        if url.endswith("/api/auth/me"):
            profile, cart = next(self.snapshots)
            self.current_profile = profile
            self.current_cart = cart
            return FakeResponse(profile)
        if url.endswith("/api/cart"):
            return FakeResponse(self.current_cart)
        raise AssertionError(f"Unexpected URL: {url}")


class AgentBudgetContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_active_request_budget_is_in_trusted_agent_context(self):
        client = SequencedProfileCartClient([(
            {"user_id": "user-a", "budget": 500},
            {
                "user_id": "user-a", "total_price": 100,
                "request_budget": 300, "effective_budget": 300,
            },
        )])

        profile, budget = await load_authenticated_agent_context(client, "http://api")
        context = format_agent_budget_context(budget)

        self.assertEqual(profile["user_id"], "user-a")
        self.assertIn("Saved profile total-order budget: Rs. 500.00", context)
        self.assertIn("Active request total-order budget: Rs. 300.00", context)
        self.assertIn("Effective total-order budget (lower applicable limit): Rs. 300.00", context)
        self.assertIn("per-dish maximum is separate", context)

    async def test_lower_of_profile_and_request_limits_is_effective(self):
        budget = build_agent_budget_context(
            profile_budget=500,
            request_budget=300,
            current_cart_total=100,
            backend_effective_budget=300,
        )

        self.assertEqual(budget["profile_budget"], 500)
        self.assertEqual(budget["request_budget"], 300)
        self.assertEqual(budget["effective_budget"], 300)

    async def test_remaining_budget_uses_actual_current_cart_total(self):
        budget = build_agent_budget_context(
            profile_budget=500,
            request_budget=350,
            current_cart_total=143,
            backend_effective_budget=350,
        )

        self.assertEqual(budget["remaining_budget"], 207)
        self.assertIn("Current cart total: Rs. 143.00", format_agent_budget_context(budget))

    async def test_cleared_request_budget_falls_back_to_profile_limit(self):
        budget = build_agent_budget_context(
            profile_budget=500,
            request_budget=None,
            current_cart_total=125,
            backend_effective_budget=500,
        )

        context = format_agent_budget_context(budget)
        self.assertEqual(budget["effective_budget"], 500)
        self.assertEqual(budget["remaining_budget"], 375)
        self.assertIn("Active request total-order budget: None (cleared or not set)", context)

    async def test_subsequent_agent_requests_reload_changed_budget(self):
        profile = {"user_id": "user-a", "budget": 500}
        client = SequencedProfileCartClient([
            (profile, {
                "user_id": "user-a", "total_price": 100,
                "request_budget": 350, "effective_budget": 350,
            }),
            (profile, {
                "user_id": "user-a", "total_price": 150,
                "request_budget": 250, "effective_budget": 250,
            }),
        ])

        _, first = await load_authenticated_agent_context(client, "http://api")
        _, second = await load_authenticated_agent_context(client, "http://api")

        self.assertEqual(first["effective_budget"], 350)
        self.assertEqual(first["remaining_budget"], 250)
        self.assertEqual(second["effective_budget"], 250)
        self.assertEqual(second["remaining_budget"], 100)
        self.assertEqual(len(client.requested_urls), 4)


class CartBudgetUserIsolationTests(unittest.TestCase):
    def test_cart_endpoint_never_returns_another_users_request_budget(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=engine)

        try:
            with Session(engine) as db:
                db.add(CartConstraint(user_id="user-a", request_max_total=300))
                db.add(Cart(user_id="user-a", dish_id="D0101", quantity=1))
                db.commit()

                user_a_cart = view_cart(
                    current_user=SimpleNamespace(user_id="user-a", budget=500),
                    db=db,
                )
                user_b_cart = view_cart(
                    current_user=SimpleNamespace(user_id="user-b", budget=900),
                    db=db,
                )

            self.assertEqual(user_a_cart["request_budget"], 300)
            self.assertEqual(user_a_cart["total_price"], 143)
            self.assertEqual(user_a_cart["remaining_budget"], 157)
            self.assertEqual(user_b_cart["user_id"], "user-b")
            self.assertIsNone(user_b_cart["request_budget"])
            self.assertEqual(user_b_cart["effective_budget"], 900)
            self.assertEqual(user_b_cart["total_price"], 0)
            self.assertEqual(user_b_cart["remaining_budget"], 900)
        finally:
            Base.metadata.drop_all(bind=engine)
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
