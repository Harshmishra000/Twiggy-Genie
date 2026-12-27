import os
import unittest

os.environ.setdefault("ADMIN_API_KEY", "isolated-e2e-admin-key")
os.environ.setdefault("INTERNAL_API_KEY", "isolated-e2e-internal-key")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app import main as api_main
from backend.app.database import Base
from backend.app.models.order import Order


class IsolatedOrderingEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.session_factory = sessionmaker(bind=self.engine)
        self.original_overrides = dict(api_main.app.dependency_overrides)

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
            "name": "Isolated E2E",
            "email": "isolated-order@example.test",
            "password": "test-password-123",
            "city": "Pune",
            "diet": "veg",
            "allergens": [],
            "budget": 5000,
        })
        self.assertEqual(signup.status_code, 200, signup.text)
        login = self.client.post("/api/auth/login", json={
            "email": "isolated-order@example.test",
            "password": "test-password-123",
        })
        self.assertEqual(login.status_code, 200, login.text)
        self.headers = {"Authorization": f"Bearer {login.json()['token']}"}

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        api_main.app.dependency_overrides.clear()
        api_main.app.dependency_overrides.update(self.original_overrides)
        self.engine.dispose()

    def order_count(self):
        with self.session_factory() as db:
            return db.query(Order).count()

    def test_order_requires_confirmation_and_approved_flow_is_single_use(self):
        added = self.client.post(
            "/api/cart/add", params={"dish_id": "D0001", "quantity": 1},
            headers=self.headers,
        )
        self.assertEqual(added.status_code, 200, added.text)

        preview = self.client.post("/api/orders/preview", headers=self.headers)
        self.assertEqual(preview.status_code, 200, preview.text)
        confirmation_id = preview.json()["confirmation_id"]

        early = self.client.post(
            "/api/orders/place", params={"confirmation_id": confirmation_id},
            headers=self.headers,
        )
        self.assertEqual(early.status_code, 403)
        self.assertEqual(self.order_count(), 0)

        confirmed = self.client.post(
            f"/api/orders/confirm/{confirmation_id}/normal",
            headers={**self.headers, "X-Internal-Key": api_main.INTERNAL_API_KEY},
        )
        self.assertEqual(confirmed.status_code, 200, confirmed.text)
        placed = self.client.post(
            "/api/orders/place", params={"confirmation_id": confirmation_id},
            headers=self.headers,
        )
        self.assertEqual(placed.status_code, 200, placed.text)
        self.assertEqual(self.order_count(), 1)

        duplicate = self.client.post(
            "/api/orders/place", params={"confirmation_id": confirmation_id},
            headers=self.headers,
        )
        self.assertEqual(duplicate.status_code, 404)
        self.assertEqual(self.order_count(), 1)

    def test_user_isolation_and_invalid_token_are_enforced(self):
        first_cart = self.client.post(
            "/api/cart/add", params={"dish_id": "D0001", "quantity": 1},
            headers=self.headers,
        )
        self.assertEqual(first_cart.status_code, 200)
        unauthorized = self.client.get(
            "/api/cart", headers={"Authorization": "Bearer invalid-token"}
        )
        self.assertEqual(unauthorized.status_code, 401)

        other_signup = self.client.post("/api/auth/signup", json={
            "name": "Other User", "email": "other-isolated@example.test",
            "password": "test-password-456", "city": "Pune", "diet": "veg",
        })
        self.assertEqual(other_signup.status_code, 200)
        other_login = self.client.post("/api/auth/login", json={
            "email": "other-isolated@example.test", "password": "test-password-456",
        })
        self.assertEqual(other_login.status_code, 200)
        other_headers = {"Authorization": f"Bearer {other_login.json()['token']}"}
        other_cart = self.client.get("/api/cart", headers=other_headers)
        self.assertEqual(other_cart.status_code, 200)
        self.assertEqual(other_cart.json()["cart"], [])


if __name__ == "__main__":
    unittest.main()
