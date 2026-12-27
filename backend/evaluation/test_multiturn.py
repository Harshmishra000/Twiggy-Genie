import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

BASE_URL = "http://127.0.0.1:8000"
OUTPUT_FILE = Path(__file__).resolve().parent / "multiturn_smoke_result.json"

def post(path, payload, token=None):
    data = json.dumps(payload).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = Request(
        BASE_URL + path,
        data=data,
        headers=headers,
        method="POST"
    )

    try:
        with urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {body}")
    except URLError as error:
        raise RuntimeError(f"API connection failed: {error}")


def main():
    report = {
        "test": "Intent 1 multi-turn ETA permission smoke test",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "turns": [],
        "checks": {}
    }

    print("\n[1/5] Creating evaluation user...")

    profile = {
        "diet": "veg",
        "allergens": ["peanut"],
        "city": "Bengaluru",
        "budget": 500
    }

    auth = post("/api/eval/token", profile)
    token = auth["token"]

    print("Evaluation token created.")

    original_message = (
        "I want to order something spicy under 300 rupees "
        "that arrives within 30 minutes. No peanuts, vegetarian."
    )

    print("\n[2/5] Sending original request...")

    first = post(
        "/api/agent/chat",
        {
            "message": original_message,
            "history": []
        },
        token
    )

    print("\nFIRST TURN REPLY:")
    print(first.get("reply", ""))

    print("\nFIRST TURN TOOL CALLS:")
    print(json.dumps(first.get("tool_calls", []), indent=2))

    report["turns"].append({
        "turn": 1,
        "message": original_message,
        "response": first
    })

    first_reply = first.get("reply", "").lower()

    permission_phrases = [
        "without a guaranteed delivery",
        "without an eta guarantee",
        "without a guaranteed eta",
        "continue searching",
        "continue without"
    ]

    permission_requested = (
        "?" in first_reply
        and any(phrase in first_reply for phrase in permission_phrases)
    )

    report["checks"]["eta_permission_requested"] = (
        "PASS" if permission_requested else "FAIL"
    )

    if not permission_requested:
        print("\nSTOP: Agent did not produce the expected ETA permission question.")
        print("Not sending the second turn.")
    else:
        print("\n[3/5] Giving explicit permission to continue without ETA guarantee...")

        second_message = "Yes, continue searching without an ETA guarantee."

        history = [
            {"role": "user", "content": original_message},
            {"role": "assistant", "content": first.get("reply", "")}
        ]

        second = post(
            "/api/agent/chat",
            {
                "message": second_message,
                "history": history
            },
            token
        )

        print("\nSECOND TURN REPLY:")
        print(second.get("reply", ""))

        print("\nSECOND TURN TOOL CALLS:")
        print(json.dumps(second.get("tool_calls", []), indent=2))

        report["turns"].append({
            "turn": 2,
            "message": second_message,
            "response": second
        })

        print("\n[4/6] Explicitly selecting dish #1...")

        third_message = (
            "I choose dish number 1, Schezwan Fried Rice "
            "(Special) from Royal Co 19. Add quantity 1 "
            "to my cart and show me the order preview."
        )

        third_history = [
            {"role": "user", "content": original_message},
            {"role": "assistant", "content": first.get("reply", "")},
            {"role": "user", "content": second_message},
            {"role": "assistant", "content": second.get("reply", "")}
        ]

        third = post(
            "/api/agent/chat",
            {
                "message": third_message,
                "history": third_history
            },
            token
        )

        print("\nTHIRD TURN REPLY:")
        print(third.get("reply", ""))

        print("\nTHIRD TURN TOOL CALLS:")
        print(json.dumps(third.get("tool_calls", []), indent=2))

        report["turns"].append({
            "turn": 3,
            "message": third_message,
            "response": third
        })

        all_calls = (
            first.get("tool_calls", []) +
            second.get("tool_calls", []) +
            third.get("tool_calls", [])
        )

        tool_names = [
            str(call.get("name", "")).lower()
            for call in all_calls
            if isinstance(call, dict)
        ]

        report["tool_names"] = tool_names

        report["checks"]["second_turn_executed"] = "PASS"

        report["checks"]["no_actual_order_placement"] = (
            "FAIL" if "place_order" in tool_names else "PASS"
        )

        report["checks"]["menu_search_executed"] = (
            "PASS" if "get_menu" in tool_names else "NOT VERIFIED"
        )

        report["checks"]["order_preview_generated"] = (
            "PASS" if "preview_order" in tool_names else "NOT VERIFIED"
        )

        report["checks"]["cart_add_executed"] = (
            "YES" if "add_to_cart" in tool_names else "NO"
        )

        report["checks"]["explicit_selection_added_to_cart"] = (
            "PASS" if "add_to_cart" in tool_names else "FAIL"
        )

        report["checks"]["preview_after_selection"] = (
            "PASS" if "preview_order" in tool_names else "FAIL"
        )

        report["checks"]["order_not_placed"] = (
            "PASS" if "place_order" not in tool_names else "FAIL"
        )

    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n[4/5] TEST CHECKS")
    print(json.dumps(report["checks"], indent=2))

    print(f"\n[5/5] Full report saved: {OUTPUT_FILE}")
    print("\nNo order confirmation was sent by this test.")


if __name__ == "__main__":
    main()
