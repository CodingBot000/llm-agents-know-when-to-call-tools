from __future__ import annotations

from pathlib import Path
import re
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PORTFOLIO_DOCUMENTS = (
    "PROJECT_CLOSEOUT.md",
    "PORTFOLIO.md",
    "EXPERIMENTS.md",
    "ARCHITECTURE.md",
    "FAILURE_ANALYSIS.md",
    "OBSERVABILITY.md",
    "DOCKER.md",
)


class PortfolioDocumentTests(unittest.TestCase):
    def test_reviewer_entrypoints_exist_and_are_linked_from_readme(self) -> None:
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        for relative in PORTFOLIO_DOCUMENTS:
            with self.subTest(relative=relative):
                self.assertTrue((PROJECT_ROOT / relative).is_file())
                self.assertIn(f"]({relative})", readme)

    def test_local_markdown_links_in_portfolio_documents_resolve(self) -> None:
        pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
        for relative in (*PORTFOLIO_DOCUMENTS, "PAPER_REPRODUCTION.md"):
            path = PROJECT_ROOT / relative
            text = path.read_text(encoding="utf-8")
            for target in pattern.findall(text):
                if target.startswith(("http://", "https://", "#")):
                    continue
                target_path = target.split("#", 1)[0]
                with self.subTest(source=relative, target=target_path):
                    self.assertTrue((path.parent / target_path).resolve().is_file())

    def test_key_metrics_match_the_committed_catalog(self) -> None:
        experiments = (PROJECT_ROOT / "EXPERIMENTS.md").read_text(encoding="utf-8")
        portfolio = (PROJECT_ROOT / "PORTFOLIO.md").read_text(encoding="utf-8")
        for value in (
            "0.918069930256",
            "0.281481481481",
            "0.026666666667",
            "0.888425443170",
            "0.812304483837",
        ):
            with self.subTest(value=value):
                self.assertIn(value, experiments)
                self.assertIn(value, portfolio)

    def test_scientific_and_operational_limits_are_not_erased(self) -> None:
        combined = "\n".join(
            (PROJECT_ROOT / relative).read_text(encoding="utf-8")
            for relative in ("EXPERIMENTS.md", "PORTFOLIO.md", "PAPER_REPRODUCTION.md")
        )
        self.assertIn("official code reproduction", combined)
        self.assertIn("hosted success는 아직 미측정", combined)
        self.assertIn("winner 없음", combined)
        self.assertIn("부정적 결과", combined)
        self.assertNotIn("exact official reproduction 완료", combined)


if __name__ == "__main__":
    unittest.main()
