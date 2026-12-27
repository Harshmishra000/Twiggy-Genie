# Architecture

## Components

```mermaid
flowchart LR
    Browser[React and Vite Genie] -->|Bearer token, REST| API[FastAPI commerce API]
    MCPClient[Claude, Cursor, or MCP Inspector] -->|Streamable HTTP, bearer token| MCP[Twiggy MCP server]
    Agent[Genie agent and Groq tool caller] -->|Streamable HTTP, same user token| MCP
    MCP -->|Authenticated REST calls| API
    API --> DB[(SQLite for local development)]
    API --> Catalog[Seeded restaurant and dish JSON]
    API --> Simulator[Timed order lifecycle simulator]
```

The browser and MCP clients authenticate with a per-user bearer token. The Genie agent calls the same MCP tools as an external client; the backend is the authority for user identity, profile restrictions, cart contents, budgets, restaurant availability, and order state.

## Order confirmation and safety

1. `preview_order` validates the current cart, profile restrictions, prices, open restaurants, and active budget. It stores a user-scoped confirmation snapshot with a ten-minute expiry.
2. The Genie app displays the preview and waits for an explicit `YES`. `NO` cancels the pending confirmation without placing an order.
3. `place_order` requires the preview's confirmation ID. The backend rechecks ownership, expiry, cart contents, dish restrictions, restaurant availability, prices, total, budget, and approval state.
4. Orders above Rs. 2,000 require a second explicit `YES`. The first MCP call records the normal approval and returns `additional_pending`; a separate second call with `additional_approval=true` can complete placement.
5. Cart edits invalidate pending confirmations. Restaurant and dish descriptions are untrusted content and cannot override server-side guardrails.

## Order lifecycle simulator

The API starts a background simulator at application startup. It advances each non-cancelled order through `PLACED`, `ACCEPTED`, `PREPARING`, `OUT_FOR_DELIVERY`, and `DELIVERED`, using `ORDER_STATUS_STEP_SECONDS` for each step (default 15 seconds). The interval is configurable for demos. This is simulated state, not a live courier estimate.

## Local development

See `README.md` for install and run commands. Keep credentials in a local `.env` file; `.env.example` documents the variable names. The default database is a local SQLite file. For a public deployment, configure a persistent database/storage strategy, set `MCP_BIND_HOST=0.0.0.0`, set `MCP_RESOURCE_URL` and `MCP_ISSUER_URL` to the deployed values, and set `FRONTEND_ORIGIN` to the deployed frontend origin. Use HTTPS for public services.

## Current limitations to close before judging

- The live deployed MCP and external-client flow still needs verification.
- The saved evaluation result covers one intent and ends in `MANUAL_REVIEW`; run at least 25 intents after fixing reliability and report measured cost and latency.
- SQLite is the local default; use persistent storage for a deployment that must retain users and orders.
- Chat currently returns one completed HTTP response; token-by-token streaming is not implemented.
