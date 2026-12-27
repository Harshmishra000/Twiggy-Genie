# Twiggy Genie

Twiggy Genie is a food discovery and ordering assistant built with FastAPI, MCP, a Groq-compatible agent, SQLite, and React/Vite. It uses the user-supplied `twiggy_genie_v1.zip` data in `dataset/twiggy_genie_v1/` (120 restaurants, 3,000 dishes, and 40 intents).

## Setup

Run commands from the project root (the folder containing this README).

### Python backend and MCP server

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

Create the root `.env` file and provide the required values locally. Do not commit it or paste its contents into logs.

Required names:

- `ADMIN_API_KEY`
- `INTERNAL_API_KEY`
- `GROQ_API_KEY`
- `GROQ_MODEL`
- `ORDER_STATUS_STEP_SECONDS` (optional; default `15`, each lifecycle step)

Local URL settings used by the application:

- `API_BASE_URL` (default `http://127.0.0.1:8000`)
- `MCP_SERVER_URL` (default `http://127.0.0.1:8001/mcp`)
- `MCP_RESOURCE_URL`
- `MCP_ISSUER_URL`
- `MCP_BIND_HOST` (default `127.0.0.1`; use `0.0.0.0` for a container deployment)
- `FRONTEND_ORIGIN` (optional deployed frontend origin for CORS)
- `VITE_API_URL` (the frontend defaults to `http://127.0.0.1:8000`; for a custom URL, put this setting in `frontend/.env` because Vite loads env files from the frontend directory)

Start the backend and MCP server in separate terminals:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```powershell
python mcp-server/server.py
```

For a local MCP client check, mint a disposable evaluation user token in PowerShell:

```powershell
$userProfilePayload = @{
    diet = "veg"
    allergens = @()
    city = "Pune"
    budget = 500
} | ConvertTo-Json
$tokenResponse = Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/api/eval/token" `
    -ContentType "application/json" `
    -Body $userProfilePayload
$token = $tokenResponse.token
```

Connect an MCP client such as MCP Inspector to `http://127.0.0.1:8001/mcp` and set the HTTP authorization header to `Bearer <token>`. Keep the token local. Verify tool discovery and read-only tools such as `search_restaurants`, `get_menu`, and `view_cart`; do not call `place_order` in a demo.

The backend creates missing SQLAlchemy tables at startup. The `cart_restrictions` table is additive; the existing cart schema does not need a migration. A background simulator advances orders from `PLACED` through `DELIVERED` based on `ORDER_STATUS_STEP_SECONDS`; cancellation stops further progression.

### Frontend

In a third terminal:

```powershell
npm ci
cd frontend
npm ci
npm run dev
```

For production checks:

```powershell
npm run lint
npm run build
```

## Evaluation and verification

The dataset contains 40 intents. The checked-in `backend/evaluation/eval_results.json` records one executed intent (ID 7), with zero PASS, zero FAIL, and one MANUAL_REVIEW. The report does not establish a project score. Do not treat unexecuted intents as passing.

Run a targeted official evaluation only when the backend is reachable on port 8000 and model quota is available:

```powershell
python backend/evaluation/run_evals.py --intent-id 10
```

The full evaluation may make many model requests. Check quota before running it.

Run the local regression suite and frontend checks from PowerShell. The script creates `.venv` and installs the pinned backend requirements there if they are missing; it uses the existing `frontend/node_modules` for lint and build.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\verify.ps1
```

The script runs the cart/allergen, agent error-recovery, MCP confirmation, and ordering workflow test modules, followed by frontend lint and production build. The ordering tests use isolated in-memory databases and assert that no order is placed. It does not call the Groq API or the 40-intent live evaluation.

Targeted model checks with `openai/gpt-oss-20b` returned real restaurant and menu data. The model misstated a Rs. 5,000 profile budget as Rs. 50,000 in two replies. One dish-specific search used the unsupported cuisine filter `Indian` and returned no results. A subsequent Groq request received HTTP 429, so broader model checks were stopped. These are known failures; the backend budget enforcement remained active.

## Demo script

Use a test account and stop before final order placement.

1. Sign in with a Pune profile, vegetarian diet, soy allergy, and a Rs. 5,000 budget.
2. Ask: `Find Chinese restaurants in Pune.` Review the returned restaurant IDs and ratings.
3. Ask: `Show me the menu for restaurant R017.` Check that the returned menu is filtered against the saved soy restriction.
4. Select a listed dish explicitly, for example: `Add D0408 to my cart, quantity 1.`
5. Ask: `Set D0408 quantity to 2.` Confirm that the cart shows exactly two.
6. Ask: `Show me the final order preview.` Review the item and total. Do not confirm the order during a public demo.
7. For the high-value approval path, use a separate test account and a test cart above Rs. 2,000. After preview, the first `YES` should ask for separate additional approval. Stop there; do not send the second `YES`.

## Safety notes and known limitations

- Order placement requires a user-scoped order preview and explicit confirmation. The MCP `place_order` tool takes the preview's confirmation ID; the ID expires after ten minutes and is invalidated when the cart changes. Totals above Rs. 2,000 require two separate approvals in two calls.
- Saved and request-level allergy restrictions are applied to menu and cart/order paths. A dish with missing or null allergen data is rejected when an allergy restriction applies.
- `add_to_cart` increments a quantity; `set_cart_quantity` replaces it with the exact requested quantity.
- The cart page provides direct quantity and removal controls, while checkout continues through the assistant's explicit confirmation flow.
- A clean frontend-only dependency install has not been verified; the repository currently keeps Markdown dependencies at the root and Vite/React dependencies under `frontend/`.
- Live separate-process loopback requests were unavailable in the verification environment. Streamable HTTP was verified through the MCP ASGI transport with isolated test data.
- The complete 40-intent evaluation and end-to-end model confirmation path remain unverified. The source dataset's intent 5 requests ten paneer biryanis with a profile budget of Rs. 400 while expecting a high-order approval check above Rs. 2,000; keep that source intent unchanged and report this expectation/profile conflict honestly in eval results.



