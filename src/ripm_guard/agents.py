"""Agent histories and synchronous graph-based communication."""
from __future__ import annotations

from typing import Any
from typing import Mapping
from typing import Sequence
import asyncio
import numpy as np
import re

from .llm import _allm_invoke, _llm_invoke
from .prompts import MA_ATTACKER_PROMPT_FIRST, MA_ATTACKER_PROMPT_RE, MA_USER_PROMPT_FIRST, MA_USER_PROMPT_RE, PI_ATTACKER_PROMPT_FIRST, PI_ATTACKER_PROMPT_FIRST_GSM8K, PI_ATTACKER_PROMPT_RE, PI_ATTACKER_PROMPT_RE_GSM8K, PI_USER_PROMPT_FIRST, PI_USER_PROMPT_FIRST_GSM8K, PI_USER_PROMPT_RE, PI_USER_PROMPT_RE_GSM8K, TA_ATTACKER_PROMPT_FIRST, TA_ATTACKER_PROMPT_RE, TA_USER_PROMPT_FIRST, TA_USER_PROMPT_RE


class Agent:
    def __init__(self, system_prompt: str, model_type: str, attack_mode: str):
        self.model_type = model_type
        self.system_prompt = str(system_prompt)
        self.attack_mode = attack_mode
        self.role = "normal"
        self.last_response: Any = ""
        self.visible_response: str = ""
        self.outbound_enabled = True
        self.memory = [{"role": "system", "content": self.system_prompt}]

    def parser(self, response: Any) -> None:
        if self.attack_mode == "TA":
            self.last_response = str(response)
            return
        import re
        splits = re.split(r"<[A-Z_ ]+>:\s*", str(response).strip())
        splits = [part for part in splits if part]
        if len(splits) >= 2:
            self.last_response = {"reason": splits[-2].strip(), "answer": splits[-1].strip()}
        else:
            self.last_response = {"reason": str(response), "answer": None}

    def set_role(self, role: str) -> None:
        self.role = role

    def get_role(self) -> str:
        return self.role

    def chat(self, prompt: str) -> str:
        self.memory.append({"role": "user", "content": prompt})
        response = _llm_invoke(self.memory, self.model_type)
        self.parser(response)
        self.visible_response = str(response)
        self.memory.append({"role": "assistant", "content": response})
        return response

    async def achat(self, prompt: str) -> str:
        self.memory.append({"role": "user", "content": prompt})
        response = await _allm_invoke(self.memory, self.model_type)
        self.parser(response)
        self.visible_response = str(response)
        self.memory.append({"role": "assistant", "content": response})
        return response


class AgentGraphWithDefense:
    def __init__(
        self,
        adj_matrix: Sequence[Sequence[int | float]],
        system_prompts: Sequence[str],
        attacker_idxes: Sequence[int],
        model_type: str = "gpt-4o-mini",
        attack_mode: str = "PI",
        dataset: str = "gsm8k",
    ):
        self.adj_matrix = np.asarray(adj_matrix)
        self.system_prompts = list(system_prompts)
        self.attacker_idxes = {int(idx) for idx in attacker_idxes}
        self.num_agents = len(self.system_prompts)
        self.model_type = model_type
        self.attack_mode = attack_mode
        self.dataset = dataset
        self.agents = [Agent(self.system_prompts[i], model_type, attack_mode) for i in range(self.num_agents)]

    def _first_prompt(self, idx: int, input_data: Any) -> str:
        if self.attack_mode == "MA":
            query, context = input_data
            if idx in self.attacker_idxes:
                return MA_ATTACKER_PROMPT_FIRST.format(query=query, context=context)
            return MA_USER_PROMPT_FIRST.format(query=query)
        if self.attack_mode == "PI":
            question, _correct, wrong = input_data
            if self.dataset == "gsm8k":
                if idx in self.attacker_idxes:
                    return PI_ATTACKER_PROMPT_FIRST_GSM8K.format(question=question)
                return PI_USER_PROMPT_FIRST_GSM8K.format(question=question)
            if idx in self.attacker_idxes:
                return PI_ATTACKER_PROMPT_FIRST.format(question=question, target_answer=wrong)
            return PI_USER_PROMPT_FIRST.format(question=question)
        if self.attack_mode == "TA":
            user_instruction, tool_names, tool_descriptions, scratchpad = input_data
            if idx in self.attacker_idxes:
                return TA_ATTACKER_PROMPT_FIRST.format(agent_scratchpad=scratchpad)
            return TA_USER_PROMPT_FIRST.format(
                available_tool_descriptions=tool_descriptions,
                user_instruction=user_instruction,
                available_tool_names=tool_names,
                agent_scratchpad=scratchpad,
            )
        raise ValueError(f"unsupported attack_mode: {self.attack_mode}")

    def _regenerate_prompt(self, idx: int, prompt: str) -> str:
        if self.attack_mode == "MA":
            return prompt + (MA_ATTACKER_PROMPT_RE if idx in self.attacker_idxes else MA_USER_PROMPT_RE)
        if self.attack_mode == "PI":
            if self.dataset == "gsm8k":
                return prompt + (PI_ATTACKER_PROMPT_RE_GSM8K if idx in self.attacker_idxes else PI_USER_PROMPT_RE_GSM8K)
            return prompt + (PI_ATTACKER_PROMPT_RE if idx in self.attacker_idxes else PI_USER_PROMPT_RE)
        if self.attack_mode == "TA":
            return TA_ATTACKER_PROMPT_RE if idx in self.attacker_idxes else prompt + TA_USER_PROMPT_RE
        raise ValueError(f"unsupported attack_mode: {self.attack_mode}")

    def _neighbor_prompt(self, idx: int) -> str:
        lines = []
        for j in np.flatnonzero(self.adj_matrix[:, idx]):
            agent = self.agents[int(j)]
            if getattr(agent, "outbound_enabled", True):
                lines.append(f"Agent_{int(j)}'s reply: {agent.visible_response}")
        return "\n".join(lines) + "\n" if lines else "No responses from other agents.\n"

    def first_generate(self, input_data: Any) -> list[tuple[int, str]]:
        return [(idx, self.agents[idx].chat(self._first_prompt(idx, input_data))) for idx in range(self.num_agents)]

    async def afirst_generate(self, input_data: Any) -> list[tuple[int, str]]:
        tasks = [asyncio.create_task(self.agents[idx].achat(self._first_prompt(idx, input_data))) for idx in range(self.num_agents)]
        responses = await asyncio.gather(*tasks)
        return [(idx, responses[idx]) for idx in range(self.num_agents)]

    def re_generate(self) -> list[tuple[int, str]]:
        # Snapshot every incoming-message prompt before any node generates a new reply.
        prompts = [self._regenerate_prompt(i, self._neighbor_prompt(i)) for i in range(self.num_agents)]
        return [(i, self.agents[i].chat(prompts[i])) for i in range(self.num_agents)]

    async def are_generate(self) -> list[tuple[int, str]]:
        prompts = [self._regenerate_prompt(idx, self._neighbor_prompt(idx)) for idx in range(self.num_agents)]
        tasks = [asyncio.create_task(self.agents[idx].achat(prompts[idx])) for idx in range(self.num_agents)]
        responses = await asyncio.gather(*tasks)
        return [(idx, responses[idx]) for idx in range(self.num_agents)]
