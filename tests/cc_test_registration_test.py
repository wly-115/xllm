# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License").
"""Check source-based CTest registration without compiling a test binary."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path


class CcTestRegistrationTest(unittest.TestCase):
    def test_large_multiline_source_registers_all_cases(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            source_dir = Path(directory)
            build_dir = source_dir / "build"
            (source_dir / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.26)\n"
                "project(registration LANGUAGES CXX)\n"
                "enable_testing()\n"
                "set(BUILD_TESTING ON)\n"
                "include(GoogleTest)\n"
                f'include("{repo_root / "cmake/cc_test.cmake"}")\n'
                "add_custom_target(all_tests)\n"
                "cc_test(NAME example_test SRCS example.cpp CPU_ONLY RUN_SERIAL)\n",
                encoding="utf-8",
            )
            # Large helpers before the first declaration must not slow scanning.
            (source_dir / "example.cpp").write_text(
                "// helper implementation padding\n" * 13000
                + "TEST(Plain, Works) {}\n"
                + "TEST_F(\n Fixture,\n Multiline\n) {}\n"
                + "TEST_P(Parameters, Works) {}\n"
                + "TYPED_TEST(Types, Works) {}\n"
                + "TYPED_TEST_P(TypeParameters, Works) {}\n",
                encoding="utf-8",
            )
            configured = subprocess.run(
                ["cmake", "-S", str(source_dir), "-B", str(build_dir)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(configured.returncode, 0, configured.stdout + configured.stderr)
            listed = subprocess.run(
                ["ctest", "--test-dir", str(build_dir), "--show-only=json-v1"],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            tests = json.loads(listed.stdout)["tests"]
            self.assertEqual(
                {test["name"] for test in tests},
                {
                    "Plain.Works",
                    "Fixture.Multiline",
                    "*/Parameters.Works/*",
                    "Types/*.Works",
                    "*/TypeParameters/*.Works",
                },
            )
            for test in tests:
                properties = {prop["name"]: prop["value"] for prop in test["properties"]}
                self.assertIn("cpu", properties["LABELS"])
                self.assertIn("target:example_test", properties["LABELS"])
                self.assertTrue(properties["RUN_SERIAL"])
                self.assertEqual(properties["TIMEOUT"], 300)


if __name__ == "__main__":
    unittest.main()
