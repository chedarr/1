import re
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
REPORT = LAB / "reports" / "lab1_battery_codecore.html"

RESOURCE_PATTERNS = [
    re.compile(r'<script[^>]+src\s*=\s*["\']https?://', re.I),
    re.compile(r'<link[^>]+href\s*=\s*["\']https?://', re.I),
    re.compile(r'<img[^>]+src\s*=\s*["\']https?://', re.I),
    re.compile(r'@import\s+url\(\s*["\']?https?://', re.I),
    re.compile(r'url\(\s*["\']?https?://', re.I),
    re.compile(r'<iframe[^>]+src\s*=\s*["\']https?://', re.I),
]

class ArtifactTests(unittest.TestCase):
    def test_report_exists(self):
        self.assertTrue(REPORT.exists(), f"missing report: {REPORT}")

    def test_report_is_self_contained(self):
        text = REPORT.read_text(encoding="utf-8", errors="replace")
        self.assertIn("<html", text.lower())
        self.assertIn("<body", text.lower())
        self.assertGreater(REPORT.stat().st_size, 50_000)
        for pattern in RESOURCE_PATTERNS:
            self.assertIsNone(pattern.search(text), f"external resource in {REPORT}")

    def test_readme_exists(self):
        self.assertTrue((LAB / "README.md").exists())

if __name__ == "__main__":
    unittest.main()
