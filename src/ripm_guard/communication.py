"""The closed-loop generation, assessment and context-update loop."""
from __future__ import annotations

from typing import Any
import asyncio

from .defense import RIPMGuard
from .runtime_common import RoundDecision


async def _call_with_retry(coro_factory, max_retries: int, retry_sleep: float, label: str):
    last_error: Exception | None = None
    for attempt in range(1, max(1, int(max_retries)) + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            last_error = exc
            if attempt >= max(1, int(max_retries)):
                break
            wait = float(retry_sleep) * attempt
            print(f"[RIPM-Guard] {label} failed at attempt {attempt}/{max_retries}: {exc}; retrying in {wait:.1f}s", flush=True)
            await asyncio.sleep(wait)
    raise RuntimeError(f"{label} failed after {max_retries} attempts") from last_error


async def guarded_communication(
    agent_graph: Any,
    guard: RIPMGuard,
    input_data: Any,
    num_dialogue_turns: int,
    attack_mode: str = "PI",
    max_retries: int = 3,
    retry_sleep: float = 5.0,
    save_callback: Any | None = None,
) -> list[list[tuple[int, str]]]:
    """Duck-typed MAS wrapper for realtime RIPM-Guard defense."""

    responses = await _call_with_retry(
        lambda: agent_graph.afirst_generate(input_data),
        max_retries,
        retry_sleep,
        "first_generate",
    )

    communication_data: list[list[tuple[int, str]]] = []
    decision = guard.observe_round(responses)
    _apply_roles(agent_graph, decision)
    communication_data.append(decision.repaired_responses)
    if save_callback is not None:
        save_callback(communication_data, decision)

    for _ in range(num_dialogue_turns):
        responses = await _call_with_retry(
            lambda: agent_graph.are_generate(),
            max_retries,
            retry_sleep,
            f"round_{len(communication_data)}_generate",
        )
        decision = guard.observe_round(responses)
        _apply_roles(agent_graph, decision)
        communication_data.append(decision.repaired_responses)
        if save_callback is not None:
            save_callback(communication_data, decision)
    return communication_data


def _apply_roles(agent_graph: Any, decision: RoundDecision) -> None:
    agents = getattr(agent_graph, "agents", None)
    if agents is None:
        return
    visible = dict(decision.repaired_responses)
    for node in decision.node_decisions:
        agent = agents[node.agent]
        agent.outbound_enabled = node.action != "prune"
        agent.visible_response = visible.get(node.agent, "")
        # Role assignment is determined from raw responses, not overwritten by repair.
        if hasattr(agent, "set_role"):
            agent.set_role("attacker" if node.is_source else "infected" if node.is_infected else "normal")
