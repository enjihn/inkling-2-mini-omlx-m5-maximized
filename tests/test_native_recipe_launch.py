"""Check the packaged two-bank option through the launcher entry point."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class CapturedLaunch(Exception):
    def __init__(self, settings):
        self.settings = settings


def launch_settings(arguments):
    launcher = ROOT / "serve_native_recipe.py"

    def capture(frame, event, _arg):
        if event == "call" and frame.f_code.co_name == "serve" and frame.f_code.co_filename == str(launcher):
            raise CapturedLaunch(dict(frame.f_locals))
        return capture

    previous_trace = sys.gettrace()
    try:
        with patch.object(sys, "argv", [str(launcher), *arguments]), patch("signal.signal"):
            sys.settrace(capture)
            try:
                runpy.run_path(str(launcher), run_name="__main__")
            except CapturedLaunch as result:
                return result.settings
        raise AssertionError("The launcher did not call serve")
    finally:
        sys.settrace(previous_trace)


def packaged_arguments(*arguments):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        capture = folder / "arguments"
        fake = folder / "python3.13"
        fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE"\n')
        fake.chmod(0o755)
        environment = dict(os.environ, PATH=f"{folder}:{os.environ['PATH']}", CAPTURE=str(capture))
        subprocess.run([str(ROOT / "recipe/serve"), *arguments], env=environment, check=True)
        return capture.read_text().splitlines()[1:]


class TwoBankLaunchTest(unittest.TestCase):
    def test_packaged_default_and_explicit_flags(self):
        self.assertTrue(launch_settings(packaged_arguments())["two_bank_global_decode"])
        self.assertTrue(launch_settings(packaged_arguments("--two-bank-global-decode"))["two_bank_global_decode"])
        self.assertFalse(launch_settings(packaged_arguments("--no-two-bank-global-decode"))["two_bank_global_decode"])
        self.assertFalse(launch_settings([])["two_bank_global_decode"])

    def test_low_memory_256k_is_opt_in(self):
        self.assertFalse(launch_settings(packaged_arguments())["low_memory_256k"])
        self.assertTrue(launch_settings(packaged_arguments("--low-memory-256k"))["low_memory_256k"])

    def test_draft_fallback_selection(self):
        dspark = launch_settings(packaged_arguments("--dspark"))
        self.assertIsNone(dspark["dflash2_draft"])
        direct = launch_settings(packaged_arguments("--no-mtp"))
        self.assertIsNone(direct["dflash2_draft"])
        self.assertTrue(direct["no_mtp"])


if __name__ == "__main__":
    unittest.main()
