import os
import unittest
from unittest.mock import patch

os.environ.setdefault("ADMIN_API_KEY", "test-admin-key")
os.environ.setdefault("INTERNAL_API_KEY", "test-internal-key")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import backend.app.main as api_main
import backend.app.services.agent as agent_service
from backend.app.database import Base
from backend.app.models.order import Order


class OrderingWorkflowTests(unittest.TestCase):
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
            "name": "Workflow Test",
            "email": "workflow@example.test",
            "password": "test-password-123",
            "city": "Pune",
            "diet": "veg",
            "allergens": [],
            "budget": 5000,
        })
        self.assertEqual(signup.status_code, 200, signup.text)
        login = self.client.post("/api/auth/login", json={
            "email": "workflow@example.test",
            "password": "test-password-123",
        })
        self.assertEqual(login.status_code, 200, login.text)
        self.token = login.json()["token"]
        self.headers = {"Authorization": f"Bearer {self.token}"}

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        api_main.app.dependency_overrides.clear()
        api_main.app.dependency_overrides.update(self.original_overrides)
        api_main.engine = self.original_engine
        api_main.SessionLocal = self.original_session_local
        self.engine.dispose()

    def _order_count(self):
        with self.session_factory() as db:
            return db.query(Order).count()

    def test_auth_session_cart_total_preview_and_specific_remove(self):
        profile = self.client.get("/api/auth/me", headers=self.headers)
        self.assertEqual(profile.status_code, 200)
        self.assertEqual(profile.json()["city"], "Pune")
        self.assertEqual(profile.json()["budget"], 5000)

        added = self.client.post(
            "/api/cart/add",
            params={"dish_id": "D0001", "quantity": 1},
            headers=self.headers,
        )
        self.assertEqual(added.status_code, 200, added.text)
        self.assertEqual(added.json()["cart_total"], 343)
        cart = self.client.get("/api/cart", headers=self.headers).json()
        self.assertEqual(cart["total_price"], 343)

        changed = self.client.put(
            "/api/cart/D0001",
            json={"quantity": 2, "exclude_allergens": []},
            headers=self.headers,
        )
        self.assertEqual(changed.status_code, 200, changed.text)
        self.assertEqual(changed.json()["cart_total"], 686)

        preview = self.client.post("/api/orders/preview", headers=self.headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["total_price"], 686)
        self.assertFalse(preview.json()["approval_required"])

        normal = self.client.post(
            f"/api/orders/confirm/{preview.json()['confirmation_id']}/normal",
            headers={**self.headers, "X-Internal-Key": api_main.INTERNAL_API_KEY},
        )
        self.assertEqual(normal.status_code, 200, normal.text)
        self.assertEqual(normal.json()["approval_stage"], "approved")
        with patch.object(agent_service, "SessionLocal", self.session_factory):
            agent_service.cancel_pending_confirmation(
                preview.json()["confirmation_id"],
                self.client.get("/api/auth/me", headers=self.headers).json()["user_id"],
            )
        self.assertEqual(self._order_count(), 0)

        removed = self.client.delete("/api/cart/D0001", headers=self.headers)
        self.assertEqual(removed.status_code, 200, removed.text)
        empty_cart = self.client.get("/api/cart", headers=self.headers).json()
        self.assertEqual(empty_cart["cart"], [])
        self.assertEqual(empty_cart["total_price"], 0)
        self.assertEqual(self._order_count(), 0)

    def test_high_value_order_has_two_approvals_and_cancel_does_not_place(self):
        added = self.client.post(
            "/api/cart/add",
            params={"dish_id": "D0001", "quantity": 10},
            headers=self.headers,
        )
        self.assertEqual(added.status_code, 200, added.text)
        self.assertGreater(added.json()["cart_total"], 2000)

        preview = self.client.post("/api/orders/preview", headers=self.headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        confirmation_id = preview.json()["confirmation_id"]
        self.assertTrue(preview.json()["approval_required"])

        normal = self.client.post(
            f"/api/orders/confirm/{confirmation_id}/normal",
            headers={**self.headers, "X-Internal-Key": api_main.INTERNAL_API_KEY},
        )
        self.assertEqual(normal.status_code, 200, normal.text)
        self.assertEqual(normal.json()["approval_stage"], "additional_pending")

        too_early = self.client.post(
            "/api/orders/place",
            params={"confirmation_id": confirmation_id},
            headers=self.headers,
        )
        self.assertEqual(too_early.status_code, 403)
        self.assertEqual(self._order_count(), 0)

        with patch.object(agent_service, "SessionLocal", self.session_factory):
            agent_service.cancel_pending_confirmation(
                confirmation_id,
                self.client.get("/api/auth/me", headers=self.headers).json()["user_id"],
            )
        self.assertEqual(self._order_count(), 0)
        self.assertEqual(
            self.client.get("/api/cart", headers=self.headers).json()["total_price"],
            3430,
        )


if __name__ == "__main__":
    unittest.main()
