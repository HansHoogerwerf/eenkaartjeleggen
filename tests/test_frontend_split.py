import unittest
from pathlib import Path


class TestFrontendSplit(unittest.TestCase):
    def test_index_uses_split_game_scripts(self):
        html = Path("templates/index.html").read_text(encoding="utf-8")
        self.assertIn('/static/game_state.js', html)
        self.assertIn('/static/game_render.js', html)
        self.assertIn('/static/game_app.js', html)
        self.assertNotIn('/static/game.js"></script>', html)
        self.assertIn('id="lobby-ai-picker"', html)
        self.assertIn('id="lobby-ai-display"', html)
        self.assertNotIn('data-strength="expert_v2"', html)
        # Public AI opponents are the model players (opus56 is the default).
        self.assertIn('data-strength="opus"', html)
        self.assertIn('data-strength="neural"', html)
        self.assertIn('class="btn-declare ai-btn active" data-strength="opus56"', html)
        self.assertNotIn('data-strength="mythos"', html)

    def test_split_files_exist(self):
        self.assertTrue(Path("static/game_state.js").exists())
        self.assertTrue(Path("static/game_render.js").exists())
        self.assertTrue(Path("static/game_app.js").exists())


if __name__ == "__main__":
    unittest.main()
