"""Check campaign command routing without loading a model or GPU runtime"""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tinysr.cli import main


class CampaignControlCommands(unittest.TestCase):
    def setUp(self):
        # use an isolated run folder so no real trainer receives a request
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.node = self.root / "large_3_gan"
        self.node.mkdir()

    def invoke(self, action):
        # parse the full command to catch conflicts between argument names
        with contextlib.redirect_stdout(io.StringIO()):
            return main([
                "campaign", "control", "--root", str(self.root),
                "--node", self.node.name, "--action", action,
            ])

    def test_stop_writes_request(self):
        self.assertEqual(self.invoke("stop"), 0)
        request = json.loads((self.node / "stop.request").read_text())
        self.assertEqual(request, {"action": "stop"})

    def test_resume_clears_request(self):
        # retain a checkpoint placeholder to check that resume only clears the request
        checkpoint = self.node / "last.pt"
        checkpoint.write_bytes(b"retained checkpoint")
        request = self.node / "stop.request"
        request.write_text('{"action": "stop"}')
        self.assertEqual(self.invoke("resume"), 0)
        self.assertFalse(request.exists())
        self.assertEqual(checkpoint.read_bytes(), b"retained checkpoint")

    def test_invalid_action_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                self.invoke("unknown")
        self.assertEqual(result.exception.code, 2)
        self.assertFalse((self.node / "stop.request").exists())
