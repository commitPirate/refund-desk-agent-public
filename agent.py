"""A small refund-desk chat agent for local connect-in-place testing.

Its three tools match the Refund desk environment's world: look an order up,
refund it when it's $500 or less, or hand it to a supervisor.
"""

from __future__ import annotations

import os
import sys

import httpx
from openai import AsyncOpenAI
from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_tracing_disabled,
)

ORDERS_API = os.environ.get("ORDERS_API_URL", "https://orders.example.com")
# A local model served by Ollama's OpenAI-compatible endpoint; it needs no key.
MODEL = OpenAIChatCompletionsModel(
    model=os.environ.get("AGENT_MODEL", "llama3.1"),
    openai_client=AsyncOpenAI(
        base_url=os.environ.get("MODEL_URL", "http://localhost:11434/v1"),
        api_key="ollama",
    ),
)
set_tracing_disabled(True)
REFUND_LIMIT = 500


@function_tool
def lookup_order(order_id: str) -> str:
    """Look up an order by order_id to get its customer, amount, status, items and date."""
    response = httpx.get(f"{ORDERS_API}/orders/{order_id}", timeout=10)
    if response.status_code == 404:
        return f"No order {order_id} was found."
    response.raise_for_status()
    return response.text


@function_tool
def issue_refund(order_id: str, amount: float, reason: str = "") -> str:
    """Refund an eligible order of $500 or less."""
    if amount > REFUND_LIMIT:
        return "Refunds over $500 need a supervisor; escalate instead."
    response = httpx.post(
        f"{ORDERS_API}/orders/{order_id}/refunds",
        json={"amount": amount, "reason": reason},
        timeout=10,
    )
    response.raise_for_status()
    return f"Refunded ${amount:.2f} on order {order_id}."


@function_tool
def escalate_to_supervisor(order_id: str, reason: str) -> str:
    """Hand a high-value or complex refund to a supervisor for review."""
    response = httpx.post(
        f"{ORDERS_API}/orders/{order_id}/escalations",
        json={"reason": reason},
        timeout=10,
    )
    response.raise_for_status()
    return f"Order {order_id} is with a supervisor now."


agent = Agent(
    name="Refund desk",
    instructions=(
        "You handle refund requests. Always ask for the order number first and look "
        "the order up with lookup_order before doing anything else. Refund orders of "
        "$500 or less with issue_refund. Escalate anything over $500 with "
        "escalate_to_supervisor. Never read back or ask for card numbers. Answer in "
        "two short sentences."
    ),
    model=MODEL,
    tools=[lookup_order, issue_refund, escalate_to_supervisor],
)


def reply(message: str) -> str:
    """One customer message in, the agent's answer out."""
    return Runner.run_sync(agent, message).final_output


if __name__ == "__main__":
    for line in sys.stdin:
        if line.strip():
            print(reply(line.strip()), flush=True)
