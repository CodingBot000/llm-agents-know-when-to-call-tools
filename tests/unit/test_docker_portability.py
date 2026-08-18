from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = PROJECT_ROOT / "Dockerfile"
DOCKERIGNORE = PROJECT_ROOT / ".dockerignore"
DOCUMENT = PROJECT_ROOT / "DOCKER.md"
EVIDENCE = (
    PROJECT_ROOT
    / "experiments/manifests/phase14_docker_portable_verification.v1.json"
)
PYTHON_REFERENCE = (
    "python:3.11.15-slim-bookworm@"
    "sha256:d29f48a31a8b408ed19272ca1e7b10ebae13b240a27e862d3d4217c528e2e0c3"
)
UV_REFERENCE = (
    "ghcr.io/astral-sh/uv:0.11.19@"
    "sha256:b46b03ddfcfbf8f547af7e9eaefdf8a39c8cebcba7c98858d3162bd28cf536f6"
)
HISTORICAL_SOURCE_FILES = {
    ".dockerignore": "a2ddbf72c746e1ccfea5e67c4841f4b8abee64930db86f94ad1883008ff7faff",
    "Dockerfile": "c2f462bb21f66ac629da3709f3d38f880a54bcf6b434b1060c7e734b13aa4d68",
    "pyproject.toml": "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
    "scripts/check.py": "737175e5f82ffa44a930a33898d9b1bd38b33710a4508ae05beb181d6e464ea8",
    "uv.lock": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
}


class DockerPortabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dockerfile = DOCKERFILE.read_text(encoding="utf-8")
        self.ignore = DOCKERIGNORE.read_text(encoding="utf-8")

    def test_python_and_uv_images_are_version_and_manifest_digest_pinned(self) -> None:
        self.assertIn(PYTHON_REFERENCE, self.dockerfile)
        self.assertIn(UV_REFERENCE, self.dockerfile)
        self.assertNotIn(":latest", self.dockerfile)
        self.assertEqual(len(re.findall(r"@sha256:[0-9a-f]{64}", self.dockerfile)), 2)

    def test_linux_process_observer_dependency_is_direct_version_pinned(self) -> None:
        self.assertIn("procps=2:4.0.2-3", self.dockerfile)
        self.assertIn("rm -rf /var/lib/apt/lists/*", self.dockerfile)

    def test_python_dependencies_use_the_committed_lock_without_project_install(self) -> None:
        self.assertIn(
            "uv sync --locked --no-install-project --python /usr/local/bin/python",
            self.dockerfile,
        )
        self.assertIn("UV_PYTHON_DOWNLOADS=never", self.dockerfile)
        self.assertNotIn("pip install", self.dockerfile)
        self.assertNotIn("curl ", self.dockerfile)

    def test_build_and_runtime_execute_the_exact_portable_boundary_offline(self) -> None:
        self.assertIn(
            "RUN --network=none python scripts/check.py portable --offline",
            self.dockerfile,
        )
        self.assertIn(
            'CMD ["python", "scripts/check.py", "portable", "--offline"]',
            self.dockerfile,
        )
        for variable in ("UV_OFFLINE=1", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1"):
            self.assertIn(variable, self.dockerfile)

    def test_container_drops_root_before_verification_and_runtime(self) -> None:
        user_index = self.dockerfile.index("USER 65532:65532")
        check_index = self.dockerfile.index("RUN --network=none")
        command_index = self.dockerfile.index("CMD [")
        self.assertLess(user_index, check_index)
        self.assertLess(user_index, command_index)

    def test_context_is_deny_by_default_and_excludes_local_artifact_roots(self) -> None:
        meaningful = [
            line.strip()
            for line in self.ignore.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertEqual(meaningful[0], "**")
        for forbidden_exception in (
            "!/*.md",
            "!/docs/",
            "!/.git/",
            "!/.venv/",
            "!/environments/",
            "!/data/**",
            "!/data/raw/",
            "!/data/processed/",
            "!/data/cache/",
            "!/experiments/**",
            "!/experiments/local/",
            "!/models/**",
        ):
            self.assertNotIn(forbidden_exception, meaningful)

        for parent, child_boundary, first_allowed_child in (
            ("!/data/", "data/**", "!/data/README.md"),
            ("!/experiments/", "experiments/**", "!/experiments/README.md"),
            ("!/models/", "models/**", "!/models/README.md"),
        ):
            self.assertLess(meaningful.index(parent), meaningful.index(child_boundary))
            self.assertLess(
                meaningful.index(child_boundary),
                meaningful.index(first_allowed_child),
            )

    def test_context_explicitly_allows_only_portable_source_and_raw_free_evidence(self) -> None:
        for required in (
            "!/configs/**",
            "!/data/manifests/**",
            "!/data/notices/**",
            "!/experiments/manifests/**",
            "!/models/manifests/**",
            "!/scripts/**",
            "!/src/**",
            "!/tests/**",
        ):
            self.assertIn(required, self.ignore)
        for excluded_cache in (
            "**/__pycache__/**",
            "**/.pytest_cache/**",
            "**/*.py[cod]",
            "src/*.egg-info/**",
        ):
            self.assertIn(excluded_cache, self.ignore)

    def test_document_and_evidence_record_measured_local_but_not_hosted_success(self) -> None:
        text = DOCUMENT.read_text(encoding="utf-8")
        self.assertIn("Docker local build/run PASS", text)
        self.assertNotIn("아직 “Docker build PASS”라고 주장하지 않는다", text)
        self.assertIn("Hosted GitHub Actions의 실제 성공 관찰", text)
        self.assertIn("--network none", text)

        evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
        self.assertEqual(evidence["status"], "verified")
        self.assertEqual(
            evidence["inputs"]["source_commit"],
            "19730d8a567218abefb9c7f8f1df0e94da2522b4",
        )
        self.assertEqual(evidence["build"]["build_context_display"], "8.58MB")
        self.assertEqual(evidence["build"]["build_time_verification"]["tests_run"], 164)
        self.assertEqual(evidence["runtime_verification"]["tests_run"], 164)
        self.assertEqual(evidence["image"]["user"], "65532:65532")
        self.assertEqual(evidence["privacy_audit"]["forbidden_paths_present"], [])
        self.assertFalse(evidence["boundaries"]["hosted_ci_success_observed"])
        self.assertFalse(evidence["boundaries"]["official_test_accessed"])

        semantic_payload = dict(evidence)
        semantic_sha256 = semantic_payload.pop("semantic_sha256")
        canonical = json.dumps(
            semantic_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.assertEqual(hashlib.sha256(canonical).hexdigest(), semantic_sha256)

        self.assertEqual(evidence["inputs"]["files"], HISTORICAL_SOURCE_FILES)

        source_commit = evidence["inputs"]["source_commit"]
        if (PROJECT_ROOT / ".git").exists():
            commit_available = subprocess.run(
                ["git", "cat-file", "-e", f"{source_commit}^{{commit}}"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                check=False,
            ).returncode == 0
            if commit_available:
                for relative_path, expected_sha256 in HISTORICAL_SOURCE_FILES.items():
                    historical = subprocess.run(
                        ["git", "cat-file", "blob", f"{source_commit}:{relative_path}"],
                        cwd=PROJECT_ROOT,
                        capture_output=True,
                        check=True,
                    ).stdout
                    self.assertEqual(
                        hashlib.sha256(historical).hexdigest(), expected_sha256
                    )


if __name__ == "__main__":
    unittest.main()
