import asyncio
import json
import unittest
import tempfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base
from backend.app.models.cart import Cart
from backend.app.models.cart_constraint import CartConstraint
from backend.app.models.order import Order
import backend.app.main as api_main
from backend.app.services.agent import (
    build_cart_summary_reply,
    build_no_match_allergy_reply,
    build_menu_alternatives_reply,
    build_order_preview_reply,
    correct_profile_budget_claims,
    enforce_dish_search_arguments,
    register_restaurant_search,
    restaurant_search_key,
)
from backend.app.main import (
    CartQuantityRequest,
    add_to_cart,
    data,
    get_cart_allergens,
    get_effective_allergens,
    get_restaurant,
    normalize_allergen,
    preview_order,
    set_cart_quantity,
    validate_dish_for_user,
)


class AllergenValidationTests(unittest.TestCase):
    def test_tree_nut_aliases_match_dataset_label(self):
        user = SimpleNamespace(diet="veg", allergens=["tree nuts"])
        dish = {
            "name": "Test dish",
            "veg_type": "veg",
            "jain_friendly": True,
            "allergens": ["tree_nut"],
        }

        self.assertEqual(normalize_allergen("tree nuts"), "tree_nut")
        with self.assertRaises(HTTPException):
            validate_dish_for_user(dish, user)

    def test_restaurant_search_key_canonicalizes_implicit_profile_city(self):
        implicit = restaurant_search_key({"cuisine": "Chinese"}, "Pune")
        explicit = restaurant_search_key(
            {
                "city": "Pune",
                "cuisine": "Chinese",
                "min_rating": 0,
                "max_price_band": 4,
                "open_only": True,
            },
            "Pune",
        )
        self.assertEqual(implicit, explicit)

    def test_restaurant_search_guard_blocks_only_identical_queries(self):
        seen = set()
        self.assertTrue(register_restaurant_search(
            {"cuisine": "Chinese"}, "Pune", seen
        ))
        self.assertFalse(register_restaurant_search(
            {"city": "Pune", "cuisine": "Chinese", "open_only": True},
            "Pune",
            seen,
        ))
        self.assertTrue(register_restaurant_search(
            {"city": "Pune", "cuisine": "Biryani", "open_only": True},
            "Pune",
            seen,
        ))

    def test_dish_search_uses_menu_name_without_guessing_cuisine(self):
        search = enforce_dish_search_arguments(
            "search_restaurants",
            {"cuisine": "Indian"},
            "Find paneer biryani",
        )
        menu = enforce_dish_search_arguments(
            "get_menu",
            {"restaurant_id": "R001"},
            "Find paneer biryani",
        )
        self.assertIsNone(search["cuisine"])
        self.assertEqual(menu["dish_name"], "paneer biryani")

    def test_dish_search_preserves_explicit_cuisine(self):
        search = enforce_dish_search_arguments(
            "search_restaurants",
            {"cuisine": "Chinese"},
            "Find paneer biryani at Chinese restaurants",
        )
        self.assertEqual(search["cuisine"], "Chinese")

    def test_profile_budget_claim_uses_backend_value(self):
        reply = "Your budget is ₹50,000. The cart total is Rs. 5,000."
        corrected = correct_profile_budget_claims(reply, 5000)
        self.assertEqual(
            corrected,
            "Your budget is Rs. 5,000. The cart total is Rs. 5,000.",
        )

    def test_explicit_allergy_is_checked_when_adding(self):
        user = SimpleNamespace(diet="veg", allergens=[])
        dish = {
            "name": "Test dish",
            "veg_type": "veg",
            "jain_friendly": True,
            "allergens": ["soy"],
        }

        with self.assertRaises(HTTPException):
            validate_dish_for_user(dish, user, ["soy"])

    def test_missing_allergen_data_is_not_treated_as_safe(self):
        user = SimpleNamespace(diet="veg", allergens=["soy"])
        base = {
            "name": "Test dish",
            "veg_type": "veg",
            "jain_friendly": True,
        }

        for has_key, allergens in ((False, None), (True, None)):
            dish = dict(base)
            if has_key:
                dish["allergens"] = allergens
            with self.subTest(has_allergen_key=has_key):
                with self.assertRaises(HTTPException):
                    validate_dish_for_user(dish, user)

    def test_empty_search_preserves_allergy_in_alternative_wording(self):
        reply = build_no_match_allergy_reply(
            {"city": "Hyderabad", "cuisine": "Chinese", "restaurants": []},
            {"diet": "veg", "allergens": ["soy"]},
            "Chinese food, I am allergic to soy",
        )
        self.assertIn("No suitable restaurants were found", reply)
        self.assertIn("search another cuisine", reply)
        self.assertIn("soy allergy restriction in place", reply)
        self.assertNotIn("relax", reply.lower())
        self.assertNotIn("soy-free", reply.lower())

    def test_broad_menu_search_returns_deterministic_options_and_totals(self):
        tool_calls = [
            {
                "name": "set_cart_budget",
                "result": '{"request_max_total":350,"cart_total":0}',
            },
            {
                "name": "get_menu",
                "result": (
                    '{"restaurant":"Green Kitchen","restaurant_id":"R1",'
                    '"match_type":"all","menu":['
                    '{"id":"D1","name":"Veg Thali","price":320,"allergens":[]},'
                    '{"id":"D2","name":"Lemon Rice","price":280,"allergens":[]}]} '
                ),
            }
        ]
        reply = build_menu_alternatives_reply(
            tool_calls,
            "a vegetarian dinner without dairy under 350",
            500,
        )
        self.assertIn("Veg Thali", reply)
        self.assertIn("Rs. 320.00 per serving x 1 = Rs. 320.00 — within budget", reply)
        self.assertIn("Lemon Rice", reply)
        self.assertIn("Which dish would you like?", reply)
        self.assertIn("active request budget is Rs. 350.00", reply)
        self.assertIn("haven't added anything to your cart", reply)
        self.assertNotIn("preview_order", reply)
        self.assertNotIn("place_order", reply)

    def test_menu_summary_keeps_each_dish_with_its_actual_restaurant(self):
        calls = [
            {"name": "get_menu", "result": json.dumps({
                "restaurant_id": "R101", "restaurant": "Tadka Junction 5",
                "match_type": "all", "menu": [{"name": "Dal", "price": 120}],
            })},
            {"name": "get_menu", "result": json.dumps({
                "restaurant_id": "R102", "restaurant": "Green Kitchen",
                "match_type": "all", "menu": [{"name": "Thali", "price": 240}],
            })},
            {"name": "get_menu", "result": json.dumps({
                "restaurant_id": "R103", "restaurant": "Coastal Table",
                "match_type": "all", "menu": [{"name": "Rice Bowl", "price": 180}],
            })},
        ]
        reply = build_menu_alternatives_reply(calls, "find dinner", 500)
        self.assertIn("Dal** - Tadka Junction 5", reply)
        self.assertIn("Thali** - Green Kitchen", reply)
        self.assertIn("Rice Bowl** - Coastal Table", reply)

    def test_cart_summary_uses_actual_cart_total_and_zero_for_empty_cart(self):
        reply = build_cart_summary_reply(json.dumps({
            "cart": [{
                "dish_id": "D0001", "name": "Pav Bhaji", "price": 143,
                "quantity": 1, "item_total": 143,
            }],
            "total_price": 143,
        }))
        self.assertIn("Pav Bhaji ×1", reply)
        self.assertIn("Cart total: ₹143.", reply)
        self.assertNotIn("₹2,500", reply)
        self.assertIn("Cart total: ₹0.", build_cart_summary_reply(
            json.dumps({"cart": [], "total_price": 0})
        ))

    def test_order_preview_is_readable_and_hides_internal_ids(self):
        reply = build_order_preview_reply(json.dumps({
            "confirmation_id": "secret-confirmation-id",
            "user_id": "USR-INTERNAL",
            "items": [{
                "name": "Pav Bhaji", "price": 143,
                "quantity": 1, "item_total": 143,
            }],
            "total_price": 143,
            "approval_required": False,
        }))
        self.assertIn("Pav Bhaji ×1: ₹143 each = ₹143", reply)
        self.assertIn("Total: ₹143.", reply)
        self.assertIn("Reply YES", reply)
        self.assertNotIn("secret-confirmation-id", reply)
        self.assertNotIn("USR-INTERNAL", reply)

    def test_empty_search_with_missing_allergen_data_makes_no_safety_claim(self):
        reply = build_no_match_allergy_reply(
            {"city": "Hyderabad", "cuisine": "Chinese", "restaurants": []},
            {"diet": "veg", "allergens": ["soy"]},
            "Chinese food",
        )
        self.assertIn("menu allergen data verifies", reply)
        self.assertNotIn("soy-free", reply.lower())


class CartQuantityTests(unittest.TestCase):
    def test_allergy_restriction_survives_database_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            db_path = Path(folder) / "persistent.sqlite"
            engine = create_engine(f"sqlite:///{db_path}")
            Base.metadata.create_all(bind=engine)
            dish = next(
                item for item in data["dishes"]
                if "soy" not in (item.get("allergens") or [])
                and (restaurant := get_restaurant(item["restaurant_id"]))
                and restaurant["is_open"]
            )
            user = SimpleNamespace(
                user_id="restart-user",
                diet="nonveg",
                allergens=[],
                budget=100000,
            )
            with Session(engine) as db:
                add_to_cart(
                    dish["id"], 1, "soy", current_user=user, db=db
                )
            engine.dispose()


            restarted_engine = create_engine(f"sqlite:///{db_path}")
            try:
                with Session(restarted_engine) as db:
                    self.assertEqual(get_cart_allergens(user.user_id, db), ["soy"])
                    soy_dish = next(
                        item for item in data["dishes"]
                        if "soy" in (item.get("allergens") or [])
                        and (restaurant := get_restaurant(item["restaurant_id"]))
                        and restaurant["is_open"]
                    )
                    db.add(Cart(
                        user_id=user.user_id,
                        dish_id=soy_dish["id"],
                        quantity=1,
                    ))
                    db.commit()
                    with self.assertRaises(HTTPException):
                        preview_order(current_user=user, db=db)
            finally:
                restarted_engine.dispose()

    def test_explicit_allergy_is_persisted_for_the_active_cart(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=engine)
        dish = next(
            item for item in data["dishes"]
            if "soy" not in (item.get("allergens") or [])
            and (restaurant := get_restaurant(item["restaurant_id"]))
            and restaurant["is_open"]
        )
        user = SimpleNamespace(
            user_id="allergy-user",
            diet="nonveg",
            allergens=[],
            budget=100000,
        )

        try:
            with Session(engine) as db:
                add_to_cart(
                    dish["id"],
                    1,
                    "soy",
                    current_user=user,
                    db=db,
                )
                self.assertEqual(get_cart_allergens(user.user_id, db), ["soy"])
                self.assertIn("soy", get_effective_allergens(user, db))
                soy_dish = next(
                    item for item in data["dishes"]
                    if "soy" in (item.get("allergens") or [])
                    and (restaurant := get_restaurant(item["restaurant_id"]))
                    and restaurant["is_open"]
                )
                with self.assertRaises(HTTPException):
                    add_to_cart(
                        soy_dish["id"],
                        1,
                        current_user=user,
                        db=db,
                    )
                db.add(Cart(
                    user_id=user.user_id,
                    dish_id=soy_dish["id"],
                    quantity=1,
                ))
                db.commit()
                with self.assertRaises(HTTPException):
                    preview_order(current_user=user, db=db)
        finally:
            Base.metadata.drop_all(bind=engine)
            engine.dispose()

    def test_quantity_replacement_sets_exact_quantity_and_total(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=engine)
        dish = next(
            item for item in data["dishes"]
            if (restaurant := get_restaurant(item["restaurant_id"]))
            and restaurant["is_open"]
        )
        user = SimpleNamespace(
            user_id="test-user",
            diet="nonveg",
            allergens=[],
            budget=100000,
        )

        try:
            with Session(engine) as db:
                db.add(Cart(
                    user_id=user.user_id,
                    dish_id=dish["id"],
                    quantity=1,
                ))
                db.commit()

                for quantity in (1, 2, 5):
                    result = set_cart_quantity(
                        dish["id"],
                        CartQuantityRequest(quantity=quantity),
                        current_user=user,
                        db=db,
                    )
                    item = db.query(Cart).filter_by(
                        user_id=user.user_id,
                        dish_id=dish["id"],
                    ).one()
                    self.assertEqual(item.quantity, quantity)
                    self.assertEqual(result["quantity"], quantity)
                    self.assertEqual(result["cart_total"], dish["price"] * quantity)

                for invalid in (0, -1):
                    with self.assertRaises(ValidationError):
                        CartQuantityRequest(quantity=invalid)
        finally:
            Base.metadata.drop_all(bind=engine)
            engine.dispose()

    def test_quantity_replacement_rejects_budget_allergy_and_other_user(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=engine)
        dish = next(
            item for item in data["dishes"]
            if "soy" not in (item.get("allergens") or [])
            and (restaurant := get_restaurant(item["restaurant_id"]))
            and restaurant["is_open"]
        )
        soy_dish = next(
            item for item in data["dishes"]
            if "soy" in (item.get("allergens") or [])
            and (restaurant := get_restaurant(item["restaurant_id"]))
            and restaurant["is_open"]
        )
        user = SimpleNamespace(
            user_id="budget-user",
            diet="nonveg",
            allergens=[],
            budget=dish["price"] * 2 - 1,
        )

        try:
            with Session(engine) as db:
                db.add(Cart(user_id=user.user_id, dish_id=dish["id"], quantity=1))
                db.commit()
                with self.assertRaises(HTTPException):
                    set_cart_quantity(
                        dish["id"], CartQuantityRequest(quantity=2),
                        current_user=user, db=db,
                    )
                with self.assertRaises(HTTPException):
                    set_cart_quantity(
                        soy_dish["id"],
                        CartQuantityRequest(quantity=1, exclude_allergens=["soy"]),
                        current_user=user, db=db,
                    )
                other_user = SimpleNamespace(
                    user_id="different-user", diet="nonveg", allergens=[], budget=100000
                )
                with self.assertRaises(HTTPException) as error:
                    set_cart_quantity(
                        dish["id"], CartQuantityRequest(quantity=2),
                        current_user=other_user, db=db,
                    )
                self.assertEqual(error.exception.status_code, 404)
                self.assertNotEqual(dish["id"], soy_dish["id"])
        finally:
            Base.metadata.drop_all(bind=engine)
            engine.dispose()


class CartBudgetAddTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.db = Session(self.engine)
        self.user = SimpleNamespace(
            user_id="cart-budget-test-user",
            diet="veg",
            allergens=[],
            budget=500,
        )
        self.pav_bhaji = next(dish for dish in data["dishes"] if dish["id"] == "D0101")
        self.medu_vada = next(dish for dish in data["dishes"] if dish["id"] == "D0027")

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)
        self.engine.dispose()

    def test_add_within_budget_accepts_exact_combined_total(self):
        first = add_to_cart(
            self.pav_bhaji["id"], quantity=1,
            current_user=self.user, db=self.db
        )
        second = add_to_cart(
            self.medu_vada["id"], quantity=1,
            current_user=self.user, db=self.db
        )

        self.assertEqual(first["cart_total"], 143)
        self.assertEqual(second["cart_total"], 484)
        self.assertEqual(second["active_budget"], 500)

    def test_add_over_budget_rejects_without_mutating_cart(self):
        self.user.budget = 340

        with self.assertRaises(HTTPException) as error:
            add_to_cart(
                self.medu_vada["id"], quantity=1,
                current_user=self.user, db=self.db
            )

        self.assertEqual(error.exception.detail["budget"], 340)
        self.assertEqual(error.exception.detail["new_total"], 341)
        self.assertEqual(
            self.db.query(Cart).filter_by(user_id=self.user.user_id).count(), 0
        )

    def test_combined_items_over_active_request_budget_rejects_second_add(self):
        self.db.add(CartConstraint(
            user_id=self.user.user_id,
            request_max_total=483,
        ))
        self.db.commit()
        add_to_cart(
            self.pav_bhaji["id"], quantity=1,
            current_user=self.user, db=self.db,
        )

        with self.assertRaises(HTTPException) as error:
            add_to_cart(
                self.medu_vada["id"], quantity=1,
                current_user=self.user, db=self.db
            )

        self.assertEqual(error.exception.detail["current_total"], 143)
        self.assertEqual(error.exception.detail["new_total"], 484)
        rows = self.db.query(Cart).filter_by(user_id=self.user.user_id).all()
        self.assertEqual([(row.dish_id, row.quantity) for row in rows], [("D0101", 1)])


class DatabaseStartupTests(unittest.TestCase):
    def test_fresh_database_creates_cart_restrictions_table(self):
        engine = create_engine("sqlite://")
        try:
            Base.metadata.create_all(bind=engine)
            self.assertIn("cart_restrictions", Base.metadata.tables)
            with engine.connect() as connection:
                self.assertTrue(engine.dialect.has_table(connection, "cart_restrictions"))
        finally:
            engine.dispose()

    def test_existing_database_startup_preserves_cart_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            db_path = Path(folder) / "existing.sqlite"
            engine = create_engine(f"sqlite:///{db_path}")
            legacy = MetaData()
            carts = Table(
                "carts", legacy,
                Column("id", Integer, primary_key=True),
                Column("user_id", String),
                Column("dish_id", String),
                Column("quantity", Integer),
            )
            legacy.create_all(bind=engine)
            with engine.begin() as connection:
                connection.execute(carts.insert().values(
                    id=13, user_id="existing-user", dish_id="D0001", quantity=3
                ))

            Base.metadata.create_all(bind=engine)
            with engine.connect() as connection:
                rows = connection.execute(
                    carts.select().where(carts.c.user_id == "existing-user")
                ).all()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0].quantity, 3)
                self.assertTrue(engine.dialect.has_table(connection, "cart_restrictions"))
            engine.dispose()


class OrderSimulatorTests(unittest.TestCase):
    def test_simulator_advances_due_orders_and_skips_cancelled(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=engine)
        session_factory = sessionmaker(bind=engine)
        db = session_factory()
        now = datetime.now(timezone.utc)
        db.add_all([
            Order(
                order_id="ORD-SIM-DUE",
                user_id="sim-user",
                items=[],
                total_price=100,
                status="PLACED",
                created_at=now - timedelta(seconds=16),
            ),
            Order(
                order_id="ORD-SIM-CANCELLED",
                user_id="sim-user",
                items=[],
                total_price=100,
                status="CANCELLED",
                created_at=now - timedelta(minutes=5),
            ),
        ])
        db.commit()
        db.close()

        sleep_calls = 0

        async def sleep_for_one_tick(_seconds):
            nonlocal sleep_calls
            sleep_calls += 1
            if sleep_calls > 1:
                raise asyncio.CancelledError

        try:
            with (
                patch.object(api_main, "SessionLocal", session_factory),
                patch.object(api_main.asyncio, "sleep", sleep_for_one_tick),
            ):
                with self.assertRaises(asyncio.CancelledError):
                    asyncio.run(api_main.simulate_order_lifecycle())

            with session_factory() as check_db:
                due = check_db.query(Order).filter_by(
                    order_id="ORD-SIM-DUE"
                ).one()
                cancelled = check_db.query(Order).filter_by(
                    order_id="ORD-SIM-CANCELLED"
                ).one()
                self.assertEqual(due.status, "ACCEPTED")
                self.assertEqual(cancelled.status, "CANCELLED")
        finally:
            engine.dispose()

if __name__ == "__main__":
    unittest.main()
