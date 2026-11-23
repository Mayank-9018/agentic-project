"""Tests for configuration and environment settings."""
import unittest
from src.config import Settings, get_settings


class ConfigTests(unittest.TestCase):
    """Test configuration defaults and credential checks."""

    def test_defaults(self):
        settings = Settings()
        self.assertEqual(settings.gemini_model_id, "gemini-2.0-flash-lite")
        self.assertFalse(settings.is_gemini_configured())
        self.assertFalse(settings.enable_observability)
        self.assertEqual(settings.default_schedule_rule, "Forward ASAP")

    def test_cached_settings(self):
        s1 = get_settings()
        s2 = get_settings()
        self.assertIs(s1, s2)


if __name__ == "__main__":
    unittest.main()
