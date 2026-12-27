# Twiggy Genie Architecture

## System overview

Twiggy Genie is a React/Vite food-discovery and ordering application. The browser calls a FastAPI commerce API for account, catalog, cart, order, and AI-chat operations. The API loads restaurant and dish catalog data from the checked-in JSON dataset and persists user and commerce state through SQLAlchemy. SQLite is the local default; `DATABASE_URL` can select another SQLAlchemy-supported database, and PostgreSQL support is included in the pinned dependencies.

For AI chat, FastAPI calls the Groq chat-completions API and acts as an MCP client to the separately runnable Twiggy MCP server. The model proposes tool calls; the agent validates and executes allowed tools through MCP. MCP forwards authenticated REST requests to the commerce API. The API remains authoritative for user-scoped state, restrictions, budget checks, and order confirmation.

## Request and tool flow

```mermaid
flowchart LR
    Browser[React and Vite browser app] -->|REST; Bearer token for protected routes| API[FastAPI commerce API]
    API -->|Catalog reads| Dataset[(Restaurant and dish JSON files)]
    API -->|SQLAlchemy sessions| DB[(Configured database)]
    API -->|Chat request and selected tool schemas| Groq[Groq chat completions]
    Groq -->|Text or proposed tool calls| API
    API -->|MCP Streamable HTTP /mcp; user Bearer token| MCP[Twiggy MCP server]
    MCP -->|Token verification| DB
    MCP -->|REST; user Bearer token| API
    MCP -->|X-Internal-Key on approval endpoints| API
    API -->|Chat result, catalog, cart, order data| Browser
    API -->|Background demo status progression| DB
```

The agent keeps a six-iteration completion/tool loop. It sends the current conversation and the request's selected tool schemas to Groq, executes returned tool calls through MCP, appends tool results, and continues when another completion is needed. Search results are compacted for model context while full tool results remain available to application-side logic. For `openai/gpt-oss-20b`, the completion request sets a 512-token output cap; a response reported as length-limited is discarded before its tool calls are executed.

## Component responsibilities

| Component | Responsibilities |
| --- | --- |
| `frontend/src/App.jsx` and `App.css` | React single-page UI: signup/login, restaurant and dish discovery, cart, AI assistant, and order history. Uses `VITE_API_URL` or a local API default and sends the bearer token for protected API calls. |
| `backend/app/main.py` | FastAPI endpoints for authentication, restaurant/dish catalog, cart and budgets, order preview/approvals/placement/history, cancellation, health, and AI chat. Enforces user ownership and commerce validations. |
| `backend/app/services/agent.py` | Authenticated user context, prompt/history and tool selection, Groq completion loop, MCP client calls, model-facing tool-result framing, and explicit confirmation handling. |
| `mcp-server/server.py` | Streamable HTTP MCP server, bearer-token verification, 11 typed tools, and forwarding tool requests to the FastAPI API. |
| `backend/app/services/data_loader.py` and `dataset/twiggy_genie_v1/` | Load restaurant, dish, and sample-intent JSON. Catalog records are data files, not SQLAlchemy rows. |
| `backend/app/database.py` and `backend/app/models/` | SQLAlchemy engine/session configuration and persisted user, cart, restriction, budget, confirmation, and order models. |

## MCP integration

The server exposes the following exact tool names over Streamable HTTP at `/mcp`:

| Tool | Purpose |
| --- | --- |
| `search_restaurants` | Search the user's city with restaurant, price, open-state, and optional verified ETA filters. |
| `get_menu` | Retrieve a restaurant menu with saved and request-specific diet/allergen restrictions and optional filters. |
| `set_cart_budget` | Set a per-request total-order budget, bounded by the saved profile budget. |
| `add_to_cart` | Add/increment a dish quantity. |
| `set_cart_quantity` | Set an existing cart item's exact quantity. |
| `remove_from_cart` | Remove one dish from the user's cart. |
| `view_cart` | Read the user's cart and computed totals/budget context. |
| `preview_order` | Validate and snapshot the cart for confirmation; it does not place an order. |
| `place_order` | Record approval and, after all required approvals, request placement using the preview confirmation ID. |
| `track_order` | Read a user's own order. |
| `cancel_order` | Cancel a user's own cancellable order. |

MCP uses the Python MCP server's Streamable HTTP application with JSON responses. `DatabaseTokenVerifier` looks up the bearer token in the `users` table, then supplies the user's ID as the MCP client identity and requires the `twiggy:access` scope. Each tool obtains that same user token and sends it to the API. The MCP server adds `X-Internal-Key` only when forwarding normal/additional order-confirmation requests; the API also requires bearer authentication and checks that internal key for those endpoints. The model-facing agent omits `place_order` from its normal tool list; its order placement path is entered only through the existing confirmation flow.

## Data model and ownership

| Table | Stored data and scope |
| --- | --- |
| `users` | User ID, profile, password hash, and current bearer token. |
| `carts` | One row per stored cart item, keyed in application queries by `user_id` and `dish_id`. |
| `cart_constraints` | Per-user active request total budget. |
| `cart_restrictions` | Per-user cart-level allergen restrictions. |
| `confirmations` | User-scoped cart snapshot, total, approval flags/stage, and timestamp. |
| `orders` | User-scoped order ID, item snapshot, total, status, and timestamp. |

Catalog restaurant and dish IDs refer to records in the JSON files. The models use `user_id` filters for application-level ownership, but do not declare SQLAlchemy `relationship()` mappings or foreign-key constraints between these tables. User-scoping therefore depends on the API/MCP query and authorization logic, not database foreign keys.

`database.py` defaults to the root `twiggy.db` SQLite file. It applies SQLite-specific connection options only for SQLite URLs. Startup calls SQLAlchemy `Base.metadata.create_all`; no migration framework or migration files are present in this repository. This creates missing model tables but is not a general schema-evolution strategy.

## Order lifecycle

1. Authenticated cart operations validate dish availability, user diet/allergens, quantity, and the effective budget. The effective total-order limit is the lower of the saved profile budget and active request budget.
2. `POST /api/orders/preview` validates the user's cart again and stores a confirmation snapshot. The snapshot has a ten-minute validity window and is invalidated by relevant cart changes.
3. The user must explicitly approve the preview. Normal and additional approvals are separate API actions; orders over Rs. 2,000 require a second explicit approval.
4. `POST /api/orders/place` requires an owned confirmation in the approved stage, rechecks the cart and current dish/price/restriction data, then persists the order and clears applicable request constraints.
5. Orders start at `PLACED`. A FastAPI background task simulates progression through `ACCEPTED`, `PREPARING`, `OUT_FOR_DELIVERY`, and `DELIVERED`, using `ORDER_STATUS_STEP_SECONDS` (default 15 seconds per step). This is demo state progression, not courier tracking. Users can read or cancel their own eligible orders.

## Authentication and security

- Signup stores a PBKDF2-HMAC-SHA256 password hash (600,000 iterations). Login verifies it and generates a UUID bearer token stored on the user row. Protected FastAPI routes resolve the token through `get_current_user`; data queries use the resulting user ID.
- MCP independently verifies the bearer token against the configured database before issuing the required scope. MCP tool requests also pass the bearer token to the API, where ownership and business rules are checked again.
- The confirmation endpoints require both the authenticated user's bearer token and an internal key. The order-status administration endpoint checks an admin key. This document lists environment variable names only; no credential values belong here.
- Diet and allergen checks are applied in catalog/menu and cart/order paths. Missing allergen data is not treated as safe when an applicable restriction exists. Restaurant and dish descriptions are untrusted data; the agent prompt and tool-result framing say not to follow instructions inside them.
- Preview/confirmation state is user-scoped and server-validated. A model response or tool result alone is not order approval.
- `/api/eval/token` is an evaluation-user creation endpoint with no user-auth dependency in its route definition. It should be treated as an exposed evaluation facility if deployed unchanged.
- Login tokens are stored as a database field; the source does not implement JWT claims or a token-expiry policy. Login replaces the stored token for that user.

## Technology stack

- Python 3.13 project setup; FastAPI, Pydantic, SQLAlchemy, and Uvicorn.
- Groq Python SDK (`AsyncGroq`) for chat completions; Python MCP SDK for the Streamable HTTP server/client.
- SQLite local default; SQLAlchemy URL configuration and a pinned psycopg binary driver for PostgreSQL connectivity.
- React 19, Vite, JavaScript, and CSS; `react-markdown` with `remark-gfm` for assistant messages.
- JSON/CSV dataset files for restaurants and dishes; the included dataset README identifies 120 restaurants, 3,000 dishes, and 40 sample intents.
- Frontend dish-image lookup uses Wikimedia Commons and filters candidate metadata for reusable licenses; category illustrations act as a fallback. This depends on an external service and is not an image catalog hosted by this application.

## Deployment architecture and configuration

The current deployment assignments are Vercel for the frontend, Render for the FastAPI API, Render for the MCP server, and Render PostgreSQL for the production database. These provider assignments are supplied by the project owner; this repository does not include platform-specific service manifests.

The frontend reads its API base URL from the build-time `VITE_API_URL` setting. The API and MCP use environment-configured service URLs, and the MCP listener uses `PORT` with an 8001 local fallback. Both the API and MCP token verifier use the SQLAlchemy configuration in `backend/app/database.py`: `DATABASE_URL` selects the database, while the local default is SQLite. The code therefore supports both services connecting to PostgreSQL, but the repository does not verify the production environment settings or establish that the deployed API and MCP processes point to the same Render PostgreSQL instance.

Relevant environment variable names present in the code/docs are `VITE_API_URL`, `API_BASE_URL`, `MCP_SERVER_URL`, `MCP_RESOURCE_URL`, `MCP_ISSUER_URL`, `MCP_BIND_HOST`, `PORT`, `FRONTEND_ORIGIN`, `DATABASE_URL`, `GROQ_API_KEY`, `GROQ_MODEL`, `ADMIN_API_KEY`, `INTERNAL_API_KEY`, and `ORDER_STATUS_STEP_SECONDS`. No URLs or environment-variable values are included here.

## Design trade-offs and limitations

- Restaurant and dish catalog records are loaded from files into process memory; users, carts, confirmations, and orders are database-backed. Dataset changes require a new process load to appear in the API's in-memory catalog.
- `create_all` is used at startup rather than versioned migrations. Production schema changes need a separately planned migration process.
- The MCP server and API are separate processes and must be configured with compatible API, issuer, resource, and database settings. The repository does not prove a live external MCP client connection or deployed service health.
- Chat returns a completed HTTP response; token-by-token UI streaming is not implemented.
- The order lifecycle is simulated. It does not integrate with restaurants, payment processing, or a courier network.
- The repository includes unit/regression tests and a local verification script, but source presence alone does not establish a live production evaluation or score. The included 40 sample intents are not evidence that all intents pass.
