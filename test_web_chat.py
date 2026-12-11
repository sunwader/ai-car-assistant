"""The web adapter must preserve the agent's session and error semantics."""

import unittest
from unittest.mock import patch

from web_chat import MAX_MESSAGE_CHARS, WebChat


class WebChatTests(unittest.TestCase):
    def test_completed_turn_is_saved_with_tool_outcomes(self) -> None:
        chat = WebChat("42", "1")

        def fake_run_agent(prompt, **kwargs):
            self.assertEqual(prompt, "Передние колодки")
            self.assertIs(kwargs["session"], chat.session)
            self.assertEqual(kwargs["max_output_tokens"], 4096)
            kwargs["trace"].append({
                "name": "search_parts_catalog", "result": {"ok": True}
            })
            return "Демо-ответ"

        with patch("web_chat.run_agent", side_effect=fake_run_agent):
            turn = chat.ask(
                "  Передние колодки  ", client=object(), model="openrouter/free",
                max_output_tokens=4096,
            )
        self.assertEqual(turn.tools, [("search_parts_catalog", "ok")])
        self.assertEqual(chat.turns, [turn])

    def test_failed_turn_is_not_shown_as_completed(self) -> None:
        chat = WebChat("42", "1")
        with patch("web_chat.run_agent", side_effect=RuntimeError("failure")):
            with self.assertRaises(RuntimeError):
                chat.ask("Колодки", client=object(), model="openrouter/free")
        self.assertEqual(chat.turns, [])

    def test_reset_clears_transcript_and_agent_history(self) -> None:
        chat = WebChat("42", "1")
        with patch("web_chat.run_agent", return_value="Демо-ответ"):
            chat.ask("Колодки", client=object(), model="openrouter/free")
        chat.session._commit([{"role": "user", "content": "Колодки"}])
        chat.reset()
        self.assertEqual(chat.turns, [])
        self.assertEqual(chat.session.turns_completed, 0)

    def test_rejects_empty_and_oversized_questions(self) -> None:
        chat = WebChat("42", "1")
        with self.assertRaises(ValueError):
            chat.ask("   ", client=object(), model="openrouter/free")
        with self.assertRaises(ValueError):
            chat.ask("x" * (MAX_MESSAGE_CHARS + 1), client=object(), model="openrouter/free")


if __name__ == "__main__":
    unittest.main()
