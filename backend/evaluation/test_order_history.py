import os
import unittest
from datetime import datetime, timezone

os.environ.setdefault("ADMIN_API_KEY", "test-admin-key")
os.environ.setdefault("INTERNAL_API_KEY", "test-internal-key")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import backend.app.main as api_main
from backend.app.models.order import Order


class OrderHistoryTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        self.session_factory = sessionmaker(bind=self.engine)
        self.original_engine = api_main.engine
        self.original_session_local = api_main.SessionLocal
        self.original_overrides = dict(api_main.app.dependency_overrides)
        api_main.engine = self.engine
        api_main.SessionLocal = self.session_factory

        def override_get_db():
            db = self.session_factory()
            try:
                yield db
            finally:
                db.close()

        api_main.app.dependency_overrides[api_main.get_db] = override_get_db
        self.client_context = TestClient(api_main.app)
        self.client = self.client_context.__enter__()
        signup = self.client.post("/api/auth/signup", json={
            "name": "History Test",
            "email": "history@example.test",
            "password": "history-password-123",
            "city": "Pune",
            "diet": "veg",
            "allergens": [],
            "budget": 5000,
        })
        self.assertEqual(signup.status_code, 200, signup.text)
        self.user_id = signup.json()["user_id"]
        login = self.client.post("/api/auth/login", json={
            "email": "history@example.test",
            "password": "history-password-123",
        })
        self.assertEqual(login.status_code, 200, login.text)
        self.headers = {"Authorization": f"Bearer {login.json()['token']}"}

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        api_main.app.dependency_overrides.clear()
        api_main.app.dependency_overrides.update(self.original_overrides)
        api_main.engine = self.original_engine
        api_main.SessionLocal = self.original_session_local
        self.engine.dispose()

    def add_order(self, user_id, order_id, created_at, total=457, items=None):
        with self.session_factory() as db:
            db.add(Order(
                order_id=order_id,
                user_id=user_id,
                items=items or [{
                    "dish_id": "D0001",
                    "name": "Paneer Bowl",
                    "price": 457,
                    "quantity": 1,
                    "item_total": 457,
                }],
                total_price=total,
                status="PLACED",
                created_at=created_at,
            ))
            db.commit()

    def create_other_user(self):
        signup = self.client.post("/api/auth/signup", json={
            "name": "Other User",
            "email": "other-history@example.test",
            "password": "history-password-456",
            "city": "Pune",
            "diet": "veg",
            "allergens": [],
            "budget": 5000,
        })
        self.assertEqual(signup.status_code, 200, signup.text)
        return signup.json()["user_id"]

    def test_order_history_requires_authentication(self):
        response = self.client.get("/api/orders")
        self.assertEqual(response.status_code, 401)

    def test_empty_order_history_returns_empty_list(self):
        response = self.client.get("/api/orders", headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"orders": []})

    def test_order_history_is_isolated_to_authenticated_user(self):
        other_user_id = self.create_other_user()
        self.add_order(
            self.user_id, "ORD-MINE", datetime(2025, 1, 1, tzinfo=timezone.utc)
        )
        self.add_order(
            other_user_id, "ORD-OTHER", datetime(2025, 1, 2, tzinfo=timezone.utc)
        )

        response = self.client.get("/api/orders", headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            [order["order_id"] for order in response.json()["orders"]],
            ["ORD-MINE"],
        )

    def test_multiple_orders_are_sorted_newest_first(self):
        self.add_order(
            self.user_id, "ORD-OLDER", datetime(2025, 1, 1, tzinfo=timezone.utc)
        )
        self.add_order(
            self.user_id, "ORD-NEWER", datetime(2025, 1, 3, tzinfo=timezone.utc)
        )
        self.add_order(
            self.user_id, "ORD-MIDDLE", datetime(2025, 1, 2, tzinfo=timezone.utc)
        )

        response = self.client.get("/api/orders", headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(
            [order["order_id"] for order in response.json()["orders"]],
            ["ORD-NEWER", "ORD-MIDDLE", "ORD-OLDER"],
        )

    def test_order_history_returns_order_details_and_creation_date(self):
        created_at = datetime(2025, 3, 4, 12, 30, tzinfo=timezone.utc)
        items = [{
            "dish_id": "D0001",
            "name": "Paneer Bowl",
            "price": 457,
            "quantity": 1,
            "item_total": 457,
        }]
        self.add_order(
            self.user_id,
            "ORD-DETAILS",
            created_at,
            total=457,
            items=items,
        )

        response = self.client.get("/api/orders", headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        order = response.json()["orders"][0]
        self.assertEqual(
            set(order),
            {"order_id", "items", "total_price", "status", "created_at"},
        )
        self.assertEqual(order["order_id"], "ORD-DETAILS")
        self.assertEqual(order["items"], items)
        self.assertEqual(order["total_price"], 457)
        self.assertEqual(order["status"], "PLACED")
        self.assertEqual(order["created_at"], "2025-03-04T12:30:00")


if __name__ == "__main__":
    unittest.main()
