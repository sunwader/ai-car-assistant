"""Browser-chat state around the existing agent loop; no UI dependency here."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_loop import (
    DEFAULT_MAX_SESSION_TURNS,
    DEFAULT_MAX_TURN_TOKENS,
    MAX_OUTPUT_TOKENS,
    AgentSession,
    run_agent,
)
from mock_data import MockCarDataSource
from personal_data import PersonalCarDataSource, PersonalVehicle


MAX_MESSAGE_CHARS = 2000


@dataclass
class ChatTurn:
    question: str
    answer: str
    tools: list[tuple[str, str]]


@dataclass
class WebChat:
    """One browser session, bound to one selected vehicle and data source."""

    user_id: str
    vehicle_id: str
    personal_vehicle: PersonalVehicle | None = None
    session: AgentSession = field(init=False)
    turns: list[ChatTurn] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.session = AgentSession(
            user_id=self.user_id,
            vehicle_id=self.vehicle_id,
            max_turns=DEFAULT_MAX_SESSION_TURNS,
        )

    def reset(self) -> None:
        self.session.reset()
        self.turns.clear()

    def ask(
        self, question: str, *, client: Any, model: str,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> ChatTurn:
        prompt = question.strip()
        if not prompt:
            raise ValueError("Введите вопрос")
        if len(prompt) > MAX_MESSAGE_CHARS:
            raise ValueError(f"Вопрос не должен превышать {MAX_MESSAGE_CHARS} символов")

        trace: list[dict[str, Any]] = []
        answer = run_agent(
            prompt,
            client=client,
            model=model,
            max_output_tokens=max_output_tokens,
            max_total_tokens=DEFAULT_MAX_TURN_TOKENS,
            session=self.session,
            data_source=(
                PersonalCarDataSource(self.personal_vehicle)
                if self.personal_vehicle is not None else MockCarDataSource()
            ),
            trace=trace,
        )
        tools = [
            (event["name"], "ok" if event["result"]["ok"] else event["result"]["code"])
            for event in trace
        ]
        turn = ChatTurn(question=prompt, answer=answer, tools=tools)
        self.turns.append(turn)
        return turn
