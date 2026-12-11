"""Smoke checks for the no-key browser experience."""

import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class StreamlitAppTests(unittest.TestCase):
    def test_offline_demo_works_without_api_key(self) -> None:
        with patch.dict(os.environ, {"AI_PROVIDER": "openrouter", "OPENROUTER_API_KEY": ""}):
            app = AppTest.from_file("streamlit_app.py", default_timeout=15).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.chat_input(key="chat_prompt").disabled)
            app.button(key="run_demo").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.demo_result[0], "success")
        self.assertIn("Демо-каталог", app.session_state.demo_result[1])

    def test_vehicle_switch_resets_chat_context(self) -> None:
        with patch.dict(os.environ, {"AI_PROVIDER": "openrouter", "OPENROUTER_API_KEY": ""}):
            app = AppTest.from_file("streamlit_app.py", default_timeout=15).run()
            original_chat = app.session_state.web_chat
            app.selectbox(key="vehicle").select("Demo Motors City · 2010").run()
        self.assertFalse(app.exception)
        self.assertIsNot(app.session_state.web_chat, original_chat)
        self.assertEqual(app.session_state.web_chat.vehicle_id, "2")

    def test_free_provider_key_enables_chat_without_calling_api(self) -> None:
        with patch.dict(os.environ, {
            "AI_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "sk-or-test",
            "OPENROUTER_MODEL": "openrouter/free",
        }):
            app = AppTest.from_file("streamlit_app.py", default_timeout=15).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.chat_input(key="chat_prompt").disabled)
        self.assertEqual(app.session_state.provider_identity, ("openrouter", "openrouter/free"))

    def test_personal_vehicle_form_enables_chat_and_resets_on_edit(self) -> None:
        with patch.dict(os.environ, {
            "AI_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "sk-or-test",
            "OPENROUTER_MODEL": "openrouter/free",
        }):
            app = AppTest.from_file("streamlit_app.py", default_timeout=15).run()
            app.selectbox(key="vehicle").select("Мой автомобиль").run()
            self.assertTrue(app.chat_input(key="chat_prompt").disabled)
            app.text_input(key="manufacturer").set_value("Ford")
            app.text_input(key="model").set_value("Focus")
            app.text_input(key="year").set_value("2012")
            app.text_input(key="engine").set_value("1.6")
            app.button(key="save_personal_vehicle").click().run()
            self.assertFalse(app.chat_input(key="chat_prompt").disabled)
            first_chat = app.session_state.web_chat
            self.assertEqual(first_chat.personal_vehicle.manufacturer, "Ford")
            app.text_input(key="model").set_value("Fiesta")
            app.button(key="save_personal_vehicle").click().run()
        self.assertFalse(app.exception)
        self.assertIsNot(app.session_state.web_chat, first_chat)
        self.assertEqual(app.session_state.web_chat.personal_vehicle.model, "Fiesta")


if __name__ == "__main__":
    unittest.main()
