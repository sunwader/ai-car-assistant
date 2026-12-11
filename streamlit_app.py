"""A browser interface for the AI Car Assistant demo."""

from __future__ import annotations

import logging

import streamlit as st

from agent_loop import (
    AgentLoopError,
    AgentLoopLimitError,
    AgentOutputTruncatedError,
    AgentProviderError,
    AgentSessionLimitError,
)
from demo_offline import SCENARIOS, run_scenario
from model_provider import ProviderConfigError, create_provider_client, resolve_provider
from web_chat import MAX_MESSAGE_CHARS, WebChat


LOGGER = logging.getLogger("ai_car_assistant.web")
VEHICLES = {
    "Opel Corsa D · 2007": ("42", "1"),
    "Demo Motors City · 2010": ("43", "2"),
}
TOOL_LABELS = {
    "get_car_profile": "Профиль автомобиля",
    "search_parts_catalog": "Каталог деталей",
    "get_part_prices": "Предложения и цены",
}


def _show_tools(tools: list[tuple[str, str]]) -> None:
    if not tools:
        return
    with st.expander("Что проверил помощник"):
        for name, result in tools:
            label = TOOL_LABELS.get(name, name)
            st.write(f"{label}: {result}")


def main() -> None:
    st.set_page_config(page_title="AI Car Assistant", page_icon="🚗", layout="centered")
    st.title("AI Car Assistant")
    st.caption("Вопросы об автомобиле и запчастях — в обычном чате")
    st.warning(
        "Это прототип: автомобили, каталог и цены демонстрационные. "
        "Совместимость деталей проверяйте по VIN, цены — у продавца."
    )

    with st.sidebar:
        st.header("Автомобиль")
        vehicle_label = st.selectbox(
            "Выберите демо-автомобиль", tuple(VEHICLES), key="vehicle"
        )
        user_id, vehicle_id = VEHICLES[vehicle_label]
        if (
            "web_chat" not in st.session_state
            or (st.session_state.web_chat.user_id, st.session_state.web_chat.vehicle_id)
            != (user_id, vehicle_id)
        ):
            st.session_state.web_chat = WebChat(user_id, vehicle_id)
            st.session_state.pop("demo_result", None)
        chat: WebChat = st.session_state.web_chat
        st.caption("Смена автомобиля начинает новый диалог.")
        if st.button("Новый диалог", use_container_width=True, key="reset_chat"):
            chat.reset()
        st.caption(f"Ходов в диалоге: {chat.session.turns_completed}/{chat.session.max_turns}")

    try:
        provider = resolve_provider()
        configuration_error = None
    except ProviderConfigError as exc:
        provider = None
        configuration_error = str(exc)
    provider_identity = (provider.name, provider.model) if provider else None
    if st.session_state.get("provider_identity") != provider_identity:
        chat.reset()
        st.session_state.provider_identity = provider_identity
    has_key = provider is not None
    if not has_key:
        st.info(
            f"Живой чат пока не подключён: {configuration_error}. "
            "Ниже можно посмотреть офлайн-демо без ключа."
        )
    else:
        st.caption(f"Провайдер: {provider.name} · модель: {provider.model}")

    for turn in chat.turns:
        with st.chat_message("user"):
            st.write(turn.question)
        with st.chat_message("assistant"):
            st.write(turn.answer)
            _show_tools(turn.tools)

    at_limit = chat.session.turns_completed >= chat.session.max_turns
    if at_limit:
        st.info("Лимит диалога достигнут. Нажмите «Новый диалог», чтобы продолжить.")
    prompt = st.chat_input(
        "Например: подбери передние тормозные колодки",
        max_chars=MAX_MESSAGE_CHARS,
        disabled=not has_key or at_limit,
        key="chat_prompt",
    )
    if prompt:
        with st.spinner("Проверяю данные..."):
            try:
                client = create_provider_client(provider)
                chat.ask(
                    prompt,
                    client=client,
                    model=provider.model,
                    max_output_tokens=provider.max_output_tokens,
                )
            except AgentSessionLimitError:
                st.error("Лимит диалога достигнут. Начните новый диалог.")
            except AgentProviderError as exc:
                LOGGER.warning("provider_failed code=%s status=%s", exc.code, exc.status_code)
                st.error(f"Ошибка сервиса модели ({exc.code}). Проверьте настройки или повторите позже.")
            except AgentLoopLimitError:
                LOGGER.exception("agent_loop_limit")
                st.error("Помощник не завершил ответ за отведённые шаги (loop_limit). Попробуйте ещё раз.")
            except AgentOutputTruncatedError:
                LOGGER.exception("agent_output_truncated")
                st.error("Модель обрезала ответ (output_limit). Попробуйте ещё раз.")
            except (AgentLoopError, ValueError) as exc:
                LOGGER.exception("agent_request_failed")
                st.error(
                    "Не удалось обработать ответ модели "
                    f"({type(exc).__name__}). Попробуйте ещё раз."
                )
            except Exception:
                LOGGER.exception("unexpected_web_error")
                st.error("Произошла ошибка. Попробуйте позже.")
            else:
                st.rerun()

    with st.expander("Посмотреть офлайн-демо", expanded=not has_key):
        st.caption(
            "В этих примерах решения модели и итоговые формулировки заданы заранее; "
            "сами инструменты выполняются по-настоящему. Все примеры относятся "
            "к Opel Corsa D."
        )
        scenario = st.selectbox(
            "Сценарий", tuple(SCENARIOS),
            key="scenario",
            format_func=lambda name: {
                "success": "Успешный подбор",
                "empty_catalog": "Пустой каталог",
                "price_outage": "Источник цен недоступен",
                "stale_price": "Устаревшая цена",
            }[name],
        )
        if st.button("Показать пример", key="run_demo"):
            answer, trace = run_scenario(scenario)
            st.session_state.demo_result = (
                scenario,
                answer,
                [(event["name"], "ok" if event["result"]["ok"] else event["result"]["code"])
                 for event in trace],
            )
        if "demo_result" in st.session_state:
            name, answer, tools = st.session_state.demo_result
            st.write(f"**Запрос:** {SCENARIOS[name].prompt}")
            st.write(f"**Ответ:** {answer}")
            for tool_name, result in tools:
                st.write(f"{TOOL_LABELS.get(tool_name, tool_name)}: {result}")


if __name__ == "__main__":
    main()
