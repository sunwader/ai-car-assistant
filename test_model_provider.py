"""Provider selection must never silently use a paid model or the wrong key."""

import unittest
import os
from unittest.mock import patch

import httpx
from anthropic import Anthropic

from agent_loop import main as agent_main, run_agent
from model_provider import (
    OPENROUTER_BASE_URL,
    ProviderConfigError,
    create_provider_client,
    resolve_provider,
    validate_judge_model,
)
from mock_data import MockCarDataSource


class ModelProviderTests(unittest.TestCase):
    def test_openrouter_is_default_and_does_not_fall_back_to_anthropic(self) -> None:
        env = {"ANTHROPIC_API_KEY": "paid-key"}
        with self.assertRaisesRegex(ProviderConfigError, "OPENROUTER_API_KEY"):
            resolve_provider(environment=env)

    def test_cli_with_only_anthropic_key_does_not_make_paid_call(self) -> None:
        with patch.dict(os.environ, {
            "AI_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "",
            "ANTHROPIC_API_KEY": "paid-test",
        }):
            with patch("model_provider.create_provider_client") as factory:
                result = agent_main(["Какая у меня машина?"])
        self.assertEqual(result, 1)
        factory.assert_not_called()

    def test_openrouter_model_must_be_free(self) -> None:
        env = {"OPENROUTER_API_KEY": "sk-or-test"}
        config = resolve_provider(environment=env)
        self.assertEqual(config.model, "openrouter/free")
        self.assertEqual(config.max_output_tokens, 4096)
        self.assertNotIn("sk-or-test", repr(config))
        with self.assertRaisesRegex(ProviderConfigError, "must be"):
            resolve_provider(model="anthropic/claude-sonnet-4", environment=env)
        with self.assertRaisesRegex(ProviderConfigError, "judge model"):
            validate_judge_model(config, "anthropic/claude-sonnet-4")

    def test_explicit_anthropic_uses_only_anthropic_key(self) -> None:
        config = resolve_provider(
            "anthropic", environment={
                "ANTHROPIC_API_KEY": "anthropic-test",
                "OPENROUTER_API_KEY": "sk-or-test",
            },
        )
        self.assertEqual(config.name, "anthropic")
        self.assertEqual(config.max_output_tokens, 1024)
        with patch("anthropic.Anthropic") as factory:
            create_provider_client(config, 30)
        factory.assert_called_once_with(
            api_key="anthropic-test", timeout=30, max_retries=0
        )

    def test_openrouter_uses_bearer_auth_and_anthropic_messages_path(self) -> None:
        seen: list[httpx.Request] = []

        def respond(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={
                "id": "msg_test", "type": "message", "role": "assistant",
                "model": "openrouter/free", "content": [{"type": "text", "text": "OK"}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            })

        with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
            client = Anthropic(
                auth_token="sk-or-test", base_url=OPENROUTER_BASE_URL,
                http_client=http_client, max_retries=0,
            )
            response = client.messages.create(
                model="openrouter/free", max_tokens=10,
                messages=[{"role": "user", "content": "Hi"}],
            )
        self.assertEqual(response.content[0].text, "OK")
        self.assertEqual(len(seen), 1)
        self.assertEqual(str(seen[0].url), "https://openrouter.ai/api/v1/messages")
        self.assertEqual(seen[0].headers["Authorization"], "Bearer sk-or-test")
        self.assertNotIn("x-api-key", seen[0].headers)

    def test_openrouter_factory_has_no_retries(self) -> None:
        config = resolve_provider(environment={"OPENROUTER_API_KEY": "sk-or-test"})
        with patch("anthropic.Anthropic") as factory:
            create_provider_client(config, 20)
        factory.assert_called_once_with(
            auth_token="sk-or-test", base_url=OPENROUTER_BASE_URL,
            timeout=20, max_retries=0,
        )

    def test_anthropic_format_tool_round_trip_without_network(self) -> None:
        requests: list[httpx.Request] = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            first = len(requests) == 1
            content = ([{
                "type": "tool_use", "id": "toolu_profile", "name": "get_car_profile",
                "input": {"user_id": "42", "vehicle_id": "1"},
            }] if first else [{
                "type": "text", "text": "Демо-профиль: Opel Corsa D, 2007 год."
            }])
            return httpx.Response(200, json={
                "id": f"msg_{len(requests)}", "type": "message", "role": "assistant",
                "model": "openrouter/free", "content": content,
                "stop_reason": "tool_use" if first else "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 30, "output_tokens": 20},
            })

        trace = []
        with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
            client = Anthropic(
                auth_token="sk-or-test", base_url=OPENROUTER_BASE_URL,
                http_client=http_client, max_retries=0,
            )
            answer = run_agent(
                "Какая у меня машина?", client=client, model="openrouter/free",
                user_id="42", vehicle_id="1", data_source=MockCarDataSource(),
                trace=trace, max_total_tokens=1000,
            )
        self.assertIn("Opel Corsa D", answer)
        self.assertEqual(len(requests), 2)
        self.assertEqual([event["name"] for event in trace], ["get_car_profile"])


if __name__ == "__main__":
    unittest.main()
