"""Smoke checks for the no-key browser experience."""

import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class StreamlitAppTests(unittest.TestCase):
    def test_offline_demo_works_without_api_key(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}):
            app = AppTest.from_file("streamlit_app.py").run()
            self.assertFalse(app.exception)
            self.assertTrue(app.chat_input(key="chat_prompt").disabled)
            app.button(key="run_demo").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.demo_result[0], "success")
        self.assertIn("Демо-каталог", app.session_state.demo_result[1])

    def test_vehicle_switch_resets_chat_context(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}):
            app = AppTest.from_file("streamlit_app.py").run()
            original_chat = app.session_state.web_chat
            app.selectbox(key="vehicle").select("Demo Motors City · 2010").run()
        self.assertFalse(app.exception)
        self.assertIsNot(app.session_state.web_chat, original_chat)
        self.assertEqual(app.session_state.web_chat.vehicle_id, "2")


if __name__ == "__main__":
    unittest.main()
