# Refund desk agent

A small chat agent that handles refund requests with three tools: `lookup_order`, `issue_refund` (up to $500) and `escalate_to_supervisor`. They call the orders web service at `ORDERS_API_URL`.

Runs on a local model through Ollama (`llama3.1` at `http://localhost:11434/v1` by default; set `AGENT_MODEL` and `MODEL_URL` to change them). Run it with `python agent.py` and type a message.
