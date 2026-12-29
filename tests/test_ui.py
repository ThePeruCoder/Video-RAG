import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.video_fixtures import SHORT, MockVideoCase


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class VideoWorkspaceTests(MockVideoCase):
    def test_video_results(self):
        self.services["extract_action_items"].return_value = "No action items found."
        self.services["extract_key_decisions"].return_value = "No key points found."
        self.services["extract_questions"].return_value = "Who owns the next step?"
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.text_input[0].set_value(SHORT)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        rendered = " ".join(m.value for m in app.markdown)
        self.assertNotIn("No action items found.", rendered)
        self.assertNotIn("No key points found.", rendered)
        self.assertIn("Who owns the next step?", rendered)
        self.assertIn("00:20", app.button(key="suggest_video_1").label)
        app.radio(key="workspace").set_value("Document").run()
        self.assertIsNone(app.get("file_uploader")[0].value)
        app.radio(key="workspace").set_value("Video").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("video")), 1)

    def test_embed_seek(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        app.text_input[0].set_value(SHORT)
        next(button for button in app.button if button.label == "Analyse video").click().run()
        self.assertEqual(app.session_state["pipeline_steps"]["youtube"], "done")
        self.assertFalse(app.exception)
        self.assertEqual(app.get("video")[0].proto.url, "https://www.youtube.com/embed/x2jRs7Qqai8")
        for key, seconds in [("seg_1", 62), ("vis_0", 20), ("seg_0", 0)]:
            app.button(key=key).click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.get("video")[0].proto.start_time, seconds)
            self.assertTrue(any('class="seg-text selected-moment"' in m.value for m in app.markdown))
            self.assertTrue(any("Selected timestamp" in m.value for m in app.markdown))


class EmptyWorkspaceTests(unittest.TestCase):
    def test_empty_modes_and_themes(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
        self.assertEqual(app.selectbox(key="ui_theme").value, "System")
        for theme in ("System", "Light", "Dark", "System"):
            app.selectbox(key="ui_theme").set_value(theme).run()
            css = next(m.value for m in app.markdown if ":root{" in m.value)
            self.assertEqual("prefers-color-scheme: dark" in css, theme == "System")
            self.assertEqual("color-scheme:dark" in css, theme != "Light")
            self.assertEqual("color-scheme:light" in css, theme != "Dark")
            for mode in ("Video", "Document"):
                app.radio[0].set_value(mode).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.button[0].label, f"Analyse {mode.lower()}")
                if mode == "Video":
                    self.assertEqual(app.text_input[0].value, "")
                else:
                    self.assertIsNone(app.get("file_uploader")[0].value)
                    self.assertEqual(app.get("file_uploader")[0].proto.max_upload_size_mb, 20)
