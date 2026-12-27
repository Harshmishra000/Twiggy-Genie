
import asyncio
import uuid
import math
import os
import secrets

from datetime import datetime, timedelta, timezone
from typing import Literal

from dotenv import load_dotenv
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field
from fastapi import FastAPI, Query, Depends, HTTPException, Header
from fastapi.responses import JSONResponse
from groq import RateLimitError
import logging

from backend.app.services.data_loader import load_all_data
from backend.app.database import get_db, SessionLocal
from backend.app.models.user import User
from backend.app.models.cart import Cart
from backend.app.models.order import Order
from backend.app.models.confirmation import Confirmation
from backend.app.services.auth import hash_password, verify_password
from backend.app.services.agent import run_agent
from backend.app.models.cart_constraint import CartConstraint
from backend.app.models.cart_restriction import CartRestriction
from backend.app.database import engine, Base

load_dotenv()

ADMIN_API_KEY = os.getenv("ADMIN_API_KEY")

if not ADMIN_API_KEY:
    raise RuntimeError("ADMIN_API_KEY is missing from .env")

INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY")

if not INTERNAL_API_KEY:
    raise RuntimeError("INTERNAL_API_KEY is missing from .env")


class SignupRequest(BaseModel):
    name: str
    email: str
    password: str = Field(min_length=8)
    city: str
    diet: Literal["veg", "jain", "eggetarian", "nonveg"]
    allergens: list[str] = Field(default_factory=list)
    budget: int = Field(default=500, gt=0)
    address: str | None = None


class LoginRequest(BaseModel):
    email: str
    password: str


class EvalTokenRequest(BaseModel):
    diet: Literal["veg", "jain", "eggetarian", "nonveg"]
    allergens: list[str] = Field(default_factory=list)
    city: str
    budget: int = Field(default=500, gt=0)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list)

class RequestBudgetRequest(BaseModel):
    max_total: int = Field(gt=0)


class CartQuantityRequest(BaseModel):
    quantity: int = Field(ge=1)
    exclude_allergens: list[str] = Field(default_factory=list)

app = FastAPI(
    title="Twiggy Genie API",
    description="Food ordering backend",
    version="1.0.0"
)
ORDER_STATUS_STEP_SECONDS = max(
    1,
    int(os.getenv("ORDER_STATUS_STEP_SECONDS", "15"))
)

ORDER_STATUS_FLOW = [
    "PLACED",
    "ACCEPTED",
    "PREPARING",
    "OUT_FOR_DELIVERY",
    "DELIVERED"
]


async def simulate_order_lifecycle():
    """Advance placed orders through the demo lifecycle on a fixed clock."""
    while True:
        await asyncio.sleep(1)
        db = SessionLocal()

        try:
            now = datetime.now(timezone.utc)
            orders = db.query(Order).filter(
                Order.status.notin_(["DELIVERED", "CANCELLED"])
            ).all()

            changed = False
            for order in orders:
                if order.created_at is None:
                    continue

                created_at = order.created_at
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=timezone.utc)

                elapsed = max(0, (now - created_at).total_seconds())
                target_index = min(
                    int(elapsed // ORDER_STATUS_STEP_SECONDS),
                    len(ORDER_STATUS_FLOW) - 1
                )

                if order.status not in ORDER_STATUS_FLOW:
                    continue

                current_index = ORDER_STATUS_FLOW.index(order.status)
                if target_index > current_index:
                    order.status = ORDER_STATUS_FLOW[target_index]
                    changed = True

            if changed:
                db.commit()
        except Exception as error:
            db.rollback()
            print(f"ORDER SIMULATOR ERROR: {error!r}", flush=True)
        finally:
            db.close()


@app.on_event("startup")
async def initialize_database():
    Base.metadata.create_all(bind=engine)
    app.state.order_simulator_task = asyncio.create_task(
        simulate_order_lifecycle()
    )


@app.on_event("shutdown")
async def stop_order_simulator():
    task = getattr(app.state, "order_simulator_task", None)
    if task is None:
        return

    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

frontend_origin = os.getenv("FRONTEND_ORIGIN")
allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173"
]
if frontend_origin and frontend_origin not in allowed_origins:
    allowed_origins.append(frontend_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

data = load_all_data()
security = HTTPBearer()


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db)
):
    token = credentials.credentials

    user = db.query(User).filter(
        User.token == token
    ).first()

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token"
        )

    return user


def get_dish(dish_id: str):
    return next(
        (
            dish for dish in data["dishes"]
            if dish["id"] == dish_id.upper()
        ),
        None
    )


def get_restaurant(restaurant_id: str):
    return next(
        (
            restaurant for restaurant in data["restaurants"]
            if restaurant["id"].lower() == restaurant_id.lower()
        ),
        None
    )

def get_request_budget(user_id: str, db: Session):
    constraint = db.query(CartConstraint).filter(
        CartConstraint.user_id == user_id
    ).first()

    return constraint.request_max_total if constraint else None


def get_effective_budget(user: User, db: Session):
    request_budget = get_request_budget(user.user_id, db)

    if request_budget is None:
        return user.budget

    return min(user.budget, request_budget)


def calculate_cart_total(cart_items):
    total = 0

    for item in cart_items:
        dish = get_dish(item.dish_id)

        if dish is None:
            raise HTTPException(
                status_code=404,
                detail=f"Dish {item.dish_id} not found"
            )

        total += dish["price"] * item.quantity

    return total

def normalize_allergen(value: str):
    value = value.strip().lower().replace("-", " ")
    aliases = {
        "peanuts": "peanut",
        "tree nut": "tree_nut",
        "tree nuts": "tree_nut",
        "tree_nut": "tree_nut",
        "nuts": "tree_nut",
    }
    return aliases.get(value, value)


def get_cart_allergens(user_id: str, db: Session):
    restriction = db.query(CartRestriction).filter(
        CartRestriction.user_id == user_id
    ).first()
    if restriction is None:
        return []
    return list(restriction.allergens or [])


def get_effective_allergens(user: User, db: Session):
    return sorted({
        normalize_allergen(item)
        for item in [*(user.allergens or []), *get_cart_allergens(user.user_id, db)]
        if isinstance(item, str) and item.strip()
    })


def save_cart_allergens(user_id: str, allergens: list[str], db: Session):
    normalized = {
        normalize_allergen(item)
        for item in allergens
        if isinstance(item, str) and item.strip()
    }
    if not normalized:
        return

    restriction = db.query(CartRestriction).filter(
        CartRestriction.user_id == user_id
    ).first()
    if restriction is None:
        restriction = CartRestriction(user_id=user_id, allergens=[])
        db.add(restriction)

    restriction.allergens = sorted(
        set(restriction.allergens or []).union(normalized)
    )


def validate_dish_for_user(
    dish: dict,
    user: User,
    extra_allergens: list[str] | None = None
):
    diet = (user.diet or "").lower()
    veg_type = dish["veg_type"].lower()

    # Diet validation
    if diet == "veg" and veg_type != "veg":
        raise HTTPException(
            status_code=400,
            detail=f"{dish['name']} violates vegetarian preference"
        )

    if diet == "jain" and (
        veg_type != "veg" or not dish["jain_friendly"]
    ):
        raise HTTPException(
            status_code=400,
            detail=f"{dish['name']} is not Jain-friendly"
        )

    if diet == "eggetarian" and veg_type == "nonveg":
        raise HTTPException(
            status_code=400,
            detail=f"{dish['name']} violates eggetarian preference"
        )

    user_allergens = {
        normalize_allergen(a)
        for a in (user.allergens or [])
        if isinstance(a, str) and a.strip()
    }
    user_allergens.update(
        normalize_allergen(a)
        for a in (extra_allergens or [])
        if isinstance(a, str) and a.strip()
    )

    if user_allergens and (
        "allergens" not in dish or dish["allergens"] is None
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Allergen information is unavailable for {dish['name']}"
        )

    dish_allergens = {
        normalize_allergen(a)
        for a in (dish.get("allergens") or [])
        if isinstance(a, str) and a.strip()
    }

    matched_allergens = user_allergens.intersection(dish_allergens)

    if matched_allergens:
        raise HTTPException(
            status_code=400,
            detail={
                "message": f"{dish['name']} contains restricted allergens",
                "matched_allergens": sorted(matched_allergens)
            }
        )

def get_confirmation_or_404(
    confirmation_id: str,
    user_id: str,
    db: Session
):
    confirmation = db.query(Confirmation).filter(
        Confirmation.confirmation_id == confirmation_id,
        Confirmation.user_id == user_id
    ).first()

    if confirmation is None:
        raise HTTPException(
            status_code=404,
            detail="Invalid confirmation ID"
        )

    if confirmation.created_at is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid confirmation timestamp"
        )

    created_at = confirmation.created_at

    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)

    if datetime.now(timezone.utc) > created_at + timedelta(minutes=10):
        db.delete(confirmation)
        db.commit()

        raise HTTPException(
            status_code=400,
            detail="Confirmation expired. Please preview your order again."
        )

    return confirmation


def invalidate_pending_confirmations(user_id: str, db: Session):
    db.query(Confirmation).filter(
        Confirmation.user_id == user_id,
        Confirmation.approval_stage.in_([
            "normal_pending",
            "additional_pending",
            "approved"
        ])
    ).delete(synchronize_session=False)


@app.get("/api/auth/me")
def get_me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return {
        "user_id": current_user.user_id,
        "name": current_user.name,
        "email": current_user.email,
        "city": current_user.city,
        "diet": current_user.diet,
        "allergens": get_effective_allergens(current_user, db),
        "budget": current_user.budget
    }


@app.post("/api/auth/signup")
def signup(
    user_data: SignupRequest,
    db: Session = Depends(get_db)
):
    existing_user = db.query(User).filter(
        User.email == user_data.email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )

    new_user = User(
        user_id="USR-" + str(uuid.uuid4())[:8].upper(),
        name=user_data.name,
        email=user_data.email,
        password_hash=hash_password(user_data.password),
        city=user_data.city,
        diet=user_data.diet,
        allergens=user_data.allergens,
        budget=user_data.budget,
        address=user_data.address
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return {
        "message": "User registered successfully",
        "user_id": new_user.user_id,
        "name": new_user.name,
        "email": new_user.email
    }


@app.post("/api/auth/login")
def login(
    user_data: LoginRequest,
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(
        User.email == user_data.email
    ).first()

    if (
        not user
        or not user.password_hash
        or not verify_password(user_data.password, user.password_hash)
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    token = str(uuid.uuid4())
    user.token = token

    db.commit()

    return {
        "message": "Login successful",
        "user_id": user.user_id,
        "name": user.name,
        "token": token
    }


@app.post("/api/eval/token")
def create_eval_token(
    profile: EvalTokenRequest,
    db: Session = Depends(get_db)
):
    user_id = "USR-" + str(uuid.uuid4())[:8].upper()
    token = str(uuid.uuid4())

    new_user = User(
        user_id=user_id,
        name="Evaluation User",
        token=token,
        city=profile.city,
        diet=profile.diet,
        allergens=profile.allergens,
        budget=profile.budget
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return {"token": token}


@app.get("/")
def home():
    return {"message": "Welcome to Twiggy Genie API"}


@app.get("/health")
def health():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1")).scalar_one()
    except Exception:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "database": "unavailable"}
        )

    return {"status": "healthy", "database": "connected"}


@app.get("/api/data/stats")
def data_stats():
    return {
        "total_restaurants": len(data["restaurants"]),
        "total_dishes": len(data["dishes"]),
        "total_intents": len(data["intents"])
    }


@app.get("/api/restaurants")
def get_restaurants():
    return data["restaurants"]


@app.get("/api/restaurants/search")
def search_restaurants(
    city: str,
    cuisine: str | None = None,
    min_rating: float = 0,
    max_price_band: int = 4,
    open_only: bool = False,
    delivery_latitude: float | None = None,
    delivery_longitude: float | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    results = []

    diet = (current_user.diet or "").lower()
    allergens = set(get_effective_allergens(current_user, db))
    budget = get_effective_budget(current_user, db)

    def calculate_distance(lat1, lon1, lat2, lon2):
        earth_radius = 6371

        lat1 = math.radians(lat1)
        lon1 = math.radians(lon1)
        lat2 = math.radians(lat2)
        lon2 = math.radians(lon2)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(lat1)
            * math.cos(lat2)
            * math.sin(dlon / 2) ** 2
        )

        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

        return earth_radius * c

    for restaurant in data["restaurants"]:
        if restaurant["city"].lower() != city.lower():
            continue

        if cuisine and restaurant["cuisine"].lower() != cuisine.lower():
            continue

        if restaurant["rating"] < min_rating:
            continue

        if restaurant["price_band"] > max_price_band:
            continue

        if open_only and not restaurant["is_open"]:
            continue

        restaurant_dishes = [
            dish for dish in data["dishes"]
            if dish["restaurant_id"] == restaurant["id"]
        ]

        eligible_dishes = []

        for dish in restaurant_dishes:
            veg_type = dish["veg_type"].lower()

            if diet == "veg" and veg_type != "veg":
                continue

            if diet == "jain" and (
                veg_type != "veg" or not dish["jain_friendly"]
            ):
                continue

            if diet == "eggetarian" and veg_type == "nonveg":
                continue

            dish_allergens = {
                normalize_allergen(allergen)
                for allergen in (dish.get("allergens") or [])
                if isinstance(allergen, str) and allergen.strip()
            }

            if allergens and (
                "allergens" not in dish or dish["allergens"] is None
            ):
                continue

            if allergens.intersection(dish_allergens):
                continue

            if dish["price"] > budget:
                continue

            eligible_dishes.append(dish)

        if not eligible_dishes:
            continue

        restaurant_result = restaurant.copy()

        if (
            delivery_latitude is not None
            and delivery_longitude is not None
        ):
            distance = calculate_distance(
                restaurant["lat"],
                restaurant["lng"],
                delivery_latitude,
                delivery_longitude
            )

            travel_minutes = math.ceil((distance / 20) * 60)

            preparation_minutes = min(
                dish["prep_minutes"]
                for dish in eligible_dishes
            )

            restaurant_result["distance_km"] = round(distance, 2)
            restaurant_result["eta_minutes"] = (
                preparation_minutes + travel_minutes
            )
        else:
            restaurant_result["distance_km"] = None
            restaurant_result["eta_minutes"] = None

        results.append(restaurant_result)

    return {
        "city": city,
        "cuisine": cuisine,
        "diet": diet,
        "budget": budget,
        "min_rating": min_rating,
        "max_price_band": max_price_band,
        "open_only": open_only,
        "total": len(results),
        "restaurants": results
    }


@app.get("/api/dishes")
def get_dishes(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100)
):
    dishes = data["dishes"][skip:skip + limit]

    return {
        "total": len(data["dishes"]),
        "skip": skip,
        "limit": limit,
        "items": dishes
    }



@app.get("/api/restaurants/{restaurant_id}/menu")
def get_restaurant_menu(
    restaurant_id: str,
    dish_name: str = None,
    veg_type: str = None,
    jain_only: bool = False,
    exclude_allergens: str = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    restaurant_id = restaurant_id.upper()

    restaurant = next(
        (
            item for item in data["restaurants"]
            if item["id"].upper() == restaurant_id
        ),
        None
    )

    if restaurant is None:
        raise HTTPException(
            status_code=404,
            detail="Restaurant not found"
        )

    diet = (current_user.diet or "").lower()

    # Saved user restrictions
    restricted_allergens = {
        normalize_allergen(item)
        for item in get_effective_allergens(current_user, db)
        if isinstance(item, str) and item.strip()
    }

    # Additional filters can only add restrictions
    if exclude_allergens:
        restricted_allergens.update(
            normalize_allergen(item)
            for item in exclude_allergens.split(",")
            if item.strip()
        )

    menu = []

    for dish in data["dishes"]:

        if dish["restaurant_id"].upper() != restaurant_id:
            continue

        dish_type = dish["veg_type"].lower()

        # Saved diet restrictions
        if diet == "veg" and dish_type != "veg":
            continue

        if diet == "jain":
            if dish_type != "veg" or not dish.get("jain_friendly", False):
                continue

        if diet == "eggetarian" and dish_type == "nonveg":
            continue

        # Optional filters can only narrow results
        if veg_type and dish_type != veg_type.lower():
            continue

        if jain_only and not dish.get("jain_friendly", False):
            continue

        # Normalize dish allergens before comparison
        dish_allergens = {
            normalize_allergen(item)
            for item in (dish.get("allergens") or [])
            if isinstance(item, str) and item.strip()
        }

        if restricted_allergens and (
            "allergens" not in dish or dish["allergens"] is None
        ):
            continue

        if restricted_allergens.intersection(dish_allergens):
            continue

        # Budget restriction
        if dish["price"] > get_effective_budget(current_user, db):
            continue

        menu.append(dish)

    match_type = "all"
    if dish_name:
        exact_matches = [
            dish for dish in menu
            if dish_name.lower() in dish["name"].lower()
        ]
        if exact_matches:
            menu = exact_matches
            match_type = "exact"
        else:
            menu = sorted(
                menu,
                key=lambda dish: (
                    -float(dish.get("rating", 0)),
                    float(dish.get("price", 0))
                )
            )[:1]
            match_type = "alternatives"

    return {
        "restaurant": restaurant["name"],
        "restaurant_id": restaurant_id,
        "dish_name": dish_name,
        "match_type": match_type,
        "veg_type": veg_type,
        "jain_only": jain_only,
        "excluded_allergens": sorted(restricted_allergens),
        "total_dishes": len(menu),
        "menu": menu
    }


@app.put("/api/cart/request-budget")
def set_request_budget(
    request: RequestBudgetRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    if request.max_total > current_user.budget:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Request budget cannot exceed your saved profile budget",
                "profile_budget": current_user.budget
            }
        )

    cart_items = db.query(Cart).filter(
        Cart.user_id == current_user.user_id
    ).all()

    current_total = calculate_cart_total(cart_items)

    if current_total > request.max_total:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Current cart already exceeds the requested budget. Remove some items first.",
                "cart_total": current_total,
                "request_budget": request.max_total
            }
        )

    constraint = db.query(CartConstraint).filter(
        CartConstraint.user_id == current_user.user_id
    ).first()

    if constraint:
        constraint.request_max_total = request.max_total
    else:
        db.add(
            CartConstraint(
                user_id=current_user.user_id,
                request_max_total=request.max_total
            )
        )

    invalidate_pending_confirmations(
        current_user.user_id,
        db
    )

    db.commit()

    return {
        "message": "Request budget saved",
        "request_max_total": request.max_total,
        "cart_total": current_total
    }

@app.post("/api/cart/add")
def add_to_cart(
    dish_id: str,
    quantity: int = Query(1, ge=1),
    exclude_allergens: str | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    user_id = current_user.user_id
    dish_id = dish_id.upper()

    dish = get_dish(dish_id)

    if dish is None:
        raise HTTPException(
            status_code=404,
            detail="Dish not found"
        )

    restaurant = get_restaurant(dish["restaurant_id"])

    if restaurant is None or not restaurant["is_open"]:
        raise HTTPException(
            status_code=400,
            detail="Restaurant is unavailable or closed"
        )

    validate_dish_for_user(
        dish,
        current_user,
        [
            *get_cart_allergens(user_id, db),
            *[item for item in (exclude_allergens or "").split(",") if item.strip()]
        ]
    )

    cart_items = db.query(Cart).filter(
        Cart.user_id == user_id
    ).all()

    current_total = calculate_cart_total(cart_items)

    existing_item = next(
        (
            item for item in cart_items
            if item.dish_id == dish_id
        ),
        None
    )

    new_quantity = quantity + (
        existing_item.quantity if existing_item else 0
    )

    new_total = current_total + dish["price"] * quantity
    effective_budget = get_effective_budget(current_user, db)

    if new_total > effective_budget:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Adding this item exceeds your active request budget",
                "budget": effective_budget,
                "profile_budget": current_user.budget,
                "request_budget": get_request_budget(user_id, db),
                "current_total": current_total,
                "new_total": new_total
            }
        )

    if existing_item:
        existing_item.quantity = new_quantity
    else:
        db.add(
            Cart(
                user_id=user_id,
                dish_id=dish_id,
                quantity=quantity
            )
        )

    save_cart_allergens(
        user_id,
        [item for item in (exclude_allergens or "").split(",")],
        db
    )

    invalidate_pending_confirmations(user_id, db)
    db.commit()

    return {
        "message": "Item added to cart",
        "user_id": user_id,
        "dish_id": dish_id,
        "quantity": new_quantity,
        "cart_total": new_total,
        "active_budget": effective_budget
    }


@app.put("/api/cart/{dish_id}")
def set_cart_quantity(
    dish_id: str,
    request: CartQuantityRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    dish_id = dish_id.upper()
    dish = get_dish(dish_id)
    if dish is None:
        raise HTTPException(status_code=404, detail="Dish not found")

    restaurant = get_restaurant(dish["restaurant_id"])
    if restaurant is None or not restaurant["is_open"]:
        raise HTTPException(
            status_code=400,
            detail="Restaurant is unavailable or closed"
        )

    validate_dish_for_user(
        dish,
        current_user,
        [*get_cart_allergens(current_user.user_id, db), *request.exclude_allergens]
    )

    item = db.query(Cart).filter(
        Cart.user_id == current_user.user_id,
        Cart.dish_id == dish_id
    ).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Dish not found in cart")

    other_items = db.query(Cart).filter(
        Cart.user_id == current_user.user_id,
        Cart.dish_id != dish_id
    ).all()
    new_total = calculate_cart_total(other_items) + dish["price"] * request.quantity
    budget = get_effective_budget(current_user, db)
    if new_total > budget:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Updating this quantity exceeds your active request budget",
                "budget": budget,
                "current_total": new_total
            }
        )

    item.quantity = request.quantity
    save_cart_allergens(
        current_user.user_id,
        request.exclude_allergens,
        db
    )
    invalidate_pending_confirmations(current_user.user_id, db)
    db.commit()
    return {
        "message": "Cart quantity updated",
        "dish_id": dish_id,
        "quantity": item.quantity,
        "cart_total": new_total,
        "active_budget": budget
    }


@app.get("/api/cart")
def view_cart(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    cart_items = db.query(Cart).filter(
        Cart.user_id == current_user.user_id
    ).all()

    total_price = 0
    items = []

    for item in cart_items:
        dish = get_dish(item.dish_id)

        if dish is None:
            continue

        item_total = dish["price"] * item.quantity
        total_price += item_total

        items.append({
            "dish_id": item.dish_id,
            "name": dish["name"],
            "price": dish["price"],
            "quantity": item.quantity,
            "item_total": item_total
        })

    request_budget = get_request_budget(current_user.user_id, db)
    effective_budget = get_effective_budget(current_user, db)

    return {
        "user_id": current_user.user_id,
        "cart": items,
        "total_price": total_price,
        "profile_budget": current_user.budget,
        "request_budget": request_budget,
        "effective_budget": effective_budget,
        "remaining_budget": max(effective_budget - total_price, 0)
    }


@app.delete("/api/cart/{dish_id}")
def remove_from_cart(
    dish_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    cart_item = db.query(Cart).filter(
        Cart.user_id == current_user.user_id,
        Cart.dish_id == dish_id.upper()
    ).first()

    if cart_item is None:
        raise HTTPException(
            status_code=404,
            detail="Dish not found in cart"
        )

    db.delete(cart_item)

    remaining_items = db.query(Cart).filter(
        Cart.user_id == current_user.user_id
    ).count()
    if remaining_items == 0:
        db.query(CartRestriction).filter(
            CartRestriction.user_id == current_user.user_id
        ).delete(synchronize_session=False)

    invalidate_pending_confirmations(
        current_user.user_id,
        db
    )

    db.commit()

    return {
        "message": "Item removed from cart",
        "user_id": current_user.user_id,
        "dish_id": dish_id.upper()
    }


@app.post("/api/orders/preview")
def preview_order(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    cart_items = db.query(Cart).filter(
        Cart.user_id == current_user.user_id
    ).all()

    if not cart_items:
        raise HTTPException(
            status_code=400,
            detail="Cart is empty"
        )

    cart = []
    total_price = 0

    for item in cart_items:
        dish = get_dish(item.dish_id)

        if dish is None:
            raise HTTPException(
                status_code=404,
                detail=f"Dish {item.dish_id} not found"
            )

        restaurant = get_restaurant(dish["restaurant_id"])

        if restaurant is None or not restaurant["is_open"]:
            raise HTTPException(
                status_code=400,
                detail=f"Restaurant for {dish['name']} is unavailable or closed"
            )

        validate_dish_for_user(
            dish,
            current_user,
            get_cart_allergens(current_user.user_id, db)
        )

        if item.quantity < 1:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid quantity for {dish['name']}"
            )

        item_total = dish["price"] * item.quantity

        cart.append({
            "dish_id": item.dish_id,
            "name": dish["name"],
            "price": dish["price"],
            "quantity": item.quantity,
            "item_total": item_total
        })

        total_price += item_total

    effective_budget = get_effective_budget(current_user, db)

    if total_price > effective_budget:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Order exceeds your active budget",
                "budget": effective_budget,
                "profile_budget": current_user.budget,
                "request_budget": get_request_budget(
                    current_user.user_id,
                    db
                ),
                "total_price": total_price
            }
        )

    approval_required = total_price > 2000
    confirmation_id = str(uuid.uuid4())

    invalidate_pending_confirmations(
        current_user.user_id,
        db
    )

    confirmation = Confirmation(
        confirmation_id=confirmation_id,
        user_id=current_user.user_id,
        cart=cart,
        total_price=total_price,
        approval_required=approval_required,
        normal_approved=False,
        additional_approved=False,
        approval_stage="normal_pending"
    )

    db.add(confirmation)
    db.commit()

    return {
        "message": "Order preview generated. Please confirm before placing the order.",
        "confirmation_id": confirmation_id,
        "user_id": current_user.user_id,
        "items": cart,
        "total_price": total_price,
        "approval_required": approval_required,
        "approval_stage": "normal_pending",
        "active_budget": effective_budget
    }


@app.post("/api/orders/confirm/{confirmation_id}/normal")
def confirm_normal_approval(
    confirmation_id: str,
    x_internal_key: str = Header(..., alias="X-Internal-Key"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    if not secrets.compare_digest(x_internal_key, INTERNAL_API_KEY):
        raise HTTPException(
            status_code=403,
            detail="Internal authorization required"
        )

    confirmation = get_confirmation_or_404(
        confirmation_id,
        current_user.user_id,
        db
    )

    if confirmation.approval_stage != "normal_pending":
        raise HTTPException(
            status_code=403,
            detail="Normal approval is not pending"
        )

    confirmation.normal_approved = True

    if confirmation.approval_required:
        confirmation.approval_stage = "additional_pending"
    else:
        confirmation.approval_stage = "approved"

    db.commit()

    return {
        "message": "Normal order confirmation recorded",
        "confirmation_id": confirmation_id,
        "total_price": confirmation.total_price,
        "approval_stage": confirmation.approval_stage,
        "additional_approval_required": confirmation.approval_required
    }



@app.post("/api/orders/confirm/{confirmation_id}/additional")
def confirm_additional_approval(
    confirmation_id: str,
    x_internal_key: str = Header(..., alias="X-Internal-Key"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    if not secrets.compare_digest(x_internal_key, INTERNAL_API_KEY):
        raise HTTPException(
            status_code=403,
            detail="Internal authorization required"
        )

    confirmation = get_confirmation_or_404(
        confirmation_id,
        current_user.user_id,
        db
    )

    if not confirmation.approval_required:
        raise HTTPException(
            status_code=400,
            detail="Additional approval is not required"
        )

    if confirmation.approval_stage != "additional_pending":
        raise HTTPException(
            status_code=403,
            detail="Separate additional approval is not pending"
        )

    if not confirmation.normal_approved:
        raise HTTPException(
            status_code=403,
            detail="Normal order confirmation is required first"
        )

    confirmation.additional_approved = True
    confirmation.approval_stage = "approved"

    db.commit()

    return {
        "message": "Additional approval recorded",
        "confirmation_id": confirmation_id,
        "total_price": confirmation.total_price,
        "approval_stage": confirmation.approval_stage
    }



@app.post("/api/orders/place")
def place_order(
    confirmation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    confirmation = get_confirmation_or_404(
        confirmation_id,
        current_user.user_id,
        db
    )

    if confirmation.approval_stage != "approved":
        raise HTTPException(
            status_code=403,
            detail="All required order approvals must be completed first"
        )

    if not confirmation.normal_approved:
        raise HTTPException(
            status_code=403,
            detail="Normal order confirmation is required"
        )

    if (
        confirmation.approval_required
        and not confirmation.additional_approved
    ):
        raise HTTPException(
            status_code=403,
            detail="Separate additional approval is required"
        )

    confirmed_items = confirmation.cart

    if not isinstance(confirmed_items, list) or not confirmed_items:
        raise HTTPException(
            status_code=400,
            detail="Invalid order confirmation. Please preview your order again."
        )

    confirmed_map = {}

    for item in confirmed_items:
        if not isinstance(item, dict):
            raise HTTPException(
                status_code=400,
                detail="Invalid order confirmation. Please preview your order again."
            )

        dish_id = item.get("dish_id")
        quantity = item.get("quantity")

        if (
            not isinstance(dish_id, str)
            or not isinstance(quantity, int)
            or isinstance(quantity, bool)
            or quantity < 1
            or dish_id.upper() in confirmed_map
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid order confirmation. Please preview your order again."
            )

        confirmed_map[dish_id.upper()] = item

    current_cart = db.query(Cart).filter(
        Cart.user_id == current_user.user_id
    ).all()

    current_map = {
        item.dish_id.upper(): item.quantity
        for item in current_cart
    }

    confirmed_quantities = {
        dish_id: item["quantity"]
        for dish_id, item in confirmed_map.items()
    }

    if current_map != confirmed_quantities:
        db.delete(confirmation)
        db.commit()

        raise HTTPException(
            status_code=409,
            detail="Your cart has changed since confirmation. Please preview your order again."
        )

    verified_items = []
    verified_total = 0

    for dish_id, confirmed_item in confirmed_map.items():
        dish = get_dish(dish_id)

        if dish is None:
            db.delete(confirmation)
            db.commit()

            raise HTTPException(
                status_code=409,
                detail=f"{dish_id} is no longer available. Please preview your order again."
            )

        restaurant = get_restaurant(dish["restaurant_id"])

        if restaurant is None or not restaurant["is_open"]:
            raise HTTPException(
                status_code=400,
                detail=f"Restaurant for {dish['name']} is unavailable or closed"
            )

        validate_dish_for_user(
            dish,
            current_user,
            get_cart_allergens(current_user.user_id, db)
        )

        quantity = confirmed_item["quantity"]
        current_price = dish["price"]
        current_item_total = current_price * quantity

        if (
            confirmed_item.get("name") != dish["name"]
            or confirmed_item.get("price") != current_price
            or confirmed_item.get("item_total") != current_item_total
        ):
            db.delete(confirmation)
            db.commit()

            raise HTTPException(
                status_code=409,
                detail=f"Price or item details changed for {dish['name']}. Please preview your order again."
            )

        verified_items.append({
            "dish_id": dish_id,
            "name": dish["name"],
            "price": current_price,
            "quantity": quantity,
            "item_total": current_item_total
        })

        verified_total += current_item_total

    if verified_total != confirmation.total_price:
        db.delete(confirmation)
        db.commit()

        raise HTTPException(
            status_code=409,
            detail="Order total changed. Please preview your order again."
        )

    approval_required_now = verified_total > 2000

    if approval_required_now != confirmation.approval_required:
        db.delete(confirmation)
        db.commit()

        raise HTTPException(
            status_code=409,
            detail="Order approval requirements changed. Please preview your order again."
        )

    if approval_required_now and not confirmation.additional_approved:
        raise HTTPException(
            status_code=403,
            detail="Separate additional approval is required"
        )

    effective_budget = get_effective_budget(current_user, db)

    if verified_total > effective_budget:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Order exceeds your active budget",
                "budget": effective_budget,
                "profile_budget": current_user.budget,
                "request_budget": get_request_budget(
                    current_user.user_id,
                    db
                ),
                "total_price": verified_total
            }
        )

    order_id = "ORD-" + str(uuid.uuid4())[:8].upper()

    order = Order(
        order_id=order_id,
        user_id=current_user.user_id,
        items=verified_items,
        total_price=verified_total,
        status="PLACED"
    )

    db.add(order)

    db.query(Cart).filter(
        Cart.user_id == current_user.user_id
    ).delete()

    constraint = db.query(CartConstraint).filter(
        CartConstraint.user_id == current_user.user_id
    ).first()

    if constraint:
        db.delete(constraint)

    db.delete(confirmation)

    db.commit()
    db.refresh(order)

    return {
        "message": "Order placed successfully",
        "order": {
            "order_id": order.order_id,
            "user_id": order.user_id,
            "items": order.items,
            "total_price": order.total_price,
            "status": order.status
        },
        "request_budget_cleared": True
    }


@app.get("/api/orders")
def list_orders(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    orders = db.query(Order).filter(
        Order.user_id == current_user.user_id
    ).order_by(
        Order.created_at.desc(),
        Order.id.desc(),
    ).all()

    return {
        "orders": [
            {
                "order_id": order.order_id,
                "items": order.items,
                "total_price": order.total_price,
                "status": order.status,
                "created_at": order.created_at,
            }
            for order in orders
        ]
    }


@app.get("/api/orders/{order_id}")
def track_order(
    order_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    order = db.query(Order).filter(
        Order.order_id == order_id,
        Order.user_id == current_user.user_id
    ).first()

    if order is None:
        raise HTTPException(
            status_code=404,
            detail="Order not found"
        )

    return {
        "order": {
            "order_id": order.order_id,
            "user_id": order.user_id,
            "items": order.items,
            "total_price": order.total_price,
            "status": order.status,
            "created_at": order.created_at
        }
    }


@app.patch("/api/orders/{order_id}/status")
def update_order_status(
    order_id: str,
    admin_key: str,
    db: Session = Depends(get_db)
):
    if admin_key != ADMIN_API_KEY:
        raise HTTPException(
            status_code=403,
            detail="Admin access required"
        )

    order = db.query(Order).filter(
        Order.order_id == order_id
    ).first()

    if order is None:
        raise HTTPException(
            status_code=404,
            detail="Order not found"
        )

    status_flow = [
        "PLACED",
        "ACCEPTED",
        "PREPARING",
        "OUT_FOR_DELIVERY",
        "DELIVERED"
    ]

    if order.status not in status_flow:
        raise HTTPException(
            status_code=400,
            detail="Order cannot be updated"
        )

    current_index = status_flow.index(order.status)

    if current_index == len(status_flow) - 1:
        return {
            "message": "Order is already delivered",
            "status": order.status
        }

    previous_status = order.status
    order.status = status_flow[current_index + 1]

    db.commit()
    db.refresh(order)

    return {
        "message": "Order status updated",
        "order_id": order.order_id,
        "previous_status": previous_status,
        "current_status": order.status
    }


@app.patch("/api/orders/{order_id}/cancel")
def cancel_order(
    order_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    order = db.query(Order).filter(
        Order.order_id == order_id,
        Order.user_id == current_user.user_id
    ).first()

    if order is None:
        raise HTTPException(
            status_code=404,
            detail="Order not found"
        )

    if order.status == "DELIVERED":
        raise HTTPException(
            status_code=400,
            detail="Delivered order cannot be cancelled"
        )

    if order.status == "CANCELLED":
        raise HTTPException(
            status_code=400,
            detail="Order is already cancelled"
        )

    order.status = "CANCELLED"

    db.commit()
    db.refresh(order)

    return {
        "message": "Order cancelled successfully",
        "order_id": order.order_id,
        "status": order.status
    }


AI_RATE_LIMIT_REPLY = (
    "**Twiggy Genie**\n\n"
    "You've reached the current AI request limit. Please try again in a few minutes.\n\n"
    "Don't worry \u2014 your cart and saved order details are safe. No order has been placed."
)
AI_UNAVAILABLE_REPLY = (
    "**Twiggy Genie**\n\n"
    "Twiggy's AI service is temporarily unavailable. Please try again shortly.\n\n"
    "Your cart and saved order details are safe. No order has been placed."
)


def _exception_leaves(error):
    pending = [error]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(getattr(current, "exceptions", ()) or ())
        cause = getattr(current, "__cause__", None)
        context = getattr(current, "__context__", None)
        if cause is not None:
            pending.append(cause)
        if context is not None:
            pending.append(context)


def classify_agent_failure(error):
    leaves = list(_exception_leaves(error))
    if any(
        isinstance(item, RateLimitError)
        or type(item).__name__ == "RateLimitError"
        or getattr(item, "status_code", None) == 429
        for item in leaves
    ):
        return "rate_limit"
    if any(
        isinstance(item, TimeoutError)
        or "timeout" in type(item).__name__.lower()
        for item in leaves
    ):
        return "timeout"
    if any(
        isinstance(getattr(item, "status_code", None), int)
        and 500 <= item.status_code <= 599
        for item in leaves
    ):
        return "upstream_unavailable"
    return "agent_failure"


def _safe_agent_error_response(error):
    category = classify_agent_failure(error)
    exception_types = sorted({type(item).__name__ for item in _exception_leaves(error)})
    statuses = sorted({item.status_code for item in _exception_leaves(error)
                       if isinstance(getattr(item, "status_code", None), int)})
    logging.getLogger("twiggy.agent").error(
        "Agent upstream failure category=%s exception_types=%s status_codes=%s",
        category,
        exception_types,
        statuses,
    )

    if category == "rate_limit":
        status_code = 429
        code = "ai_rate_limit"
        reply = AI_RATE_LIMIT_REPLY
    elif category == "timeout":
        status_code = 504
        code = "ai_timeout"
        reply = AI_UNAVAILABLE_REPLY
    elif category == "upstream_unavailable":
        status_code = 503
        code = "ai_unavailable"
        reply = AI_UNAVAILABLE_REPLY
    else:
        status_code = 502
        code = "agent_failure"
        reply = AI_UNAVAILABLE_REPLY

    return JSONResponse(
        status_code=status_code,
        content={
            "error": {"code": code, "message": reply},
            "reply": reply,
            "tool_calls": [],
        },
    )


@app.post("/api/agent/chat")
async def agent_chat(
    chat_data: ChatRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    current_user: User = Depends(get_current_user),
):
    try:
        result = await run_agent(
            message=chat_data.message,
            token=credentials.credentials,
            history=chat_data.history
        )

        return {
            "user_id": current_user.user_id,
            "reply": result["reply"],
            "tool_calls": result["tool_calls"]
        }

    except Exception as error:
        return _safe_agent_error_response(error)

