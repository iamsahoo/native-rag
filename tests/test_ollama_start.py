import os
import tempfile
import unittest

from native_rag.ollama_start import StartConfig, start_with


class StartTest(unittest.TestCase):
    def test_enables_brew_launch_agent(self):
        with tempfile.TemporaryDirectory() as prefix, tempfile.TemporaryDirectory() as home:
            with open(os.path.join(prefix, "sh.brew.ollama.plist"), "w") as fh:
                fh.write("<plist/>")
            cmds = []

            def spawn():
                self.fail("should not spawn serve")

            start_with(
                StartConfig(
                    brew_prefix=lambda: prefix,
                    home=home,
                    launchctl=lambda *args: cmds.append(" ".join(args)),
                    spawn_serve=spawn,
                )
            )
            dest = os.path.join(home, "Library", "LaunchAgents", "sh.brew.ollama.plist")
            with open(dest) as fh:
                self.assertEqual(fh.read(), "<plist/>")
            uid = str(os.getuid())
            self.assertEqual(len(cmds), 2)
            self.assertIn("bootout gui/" + uid, cmds[0])
            self.assertIn("bootstrap gui/" + uid, cmds[1])

    def test_falls_back_to_serve_when_no_plist(self):
        spawned = []

        def no_brew():
            raise RuntimeError("no brew")

        start_with(
            StartConfig(
                brew_prefix=no_brew,
                home="",
                launchctl=lambda *a: None,
                spawn_serve=lambda: spawned.append(True),
            )
        )
        self.assertEqual(spawned, [True])

    def test_falls_back_to_serve_when_launchctl_fails(self):
        spawned = []
        with tempfile.TemporaryDirectory() as prefix, tempfile.TemporaryDirectory() as home:
            with open(os.path.join(prefix, "x.plist"), "w") as fh:
                fh.write("<plist/>")

            def boom(*args):
                raise RuntimeError("launchctl failed")

            start_with(
                StartConfig(
                    brew_prefix=lambda: prefix,
                    home=home,
                    launchctl=boom,
                    spawn_serve=lambda: spawned.append(True),
                )
            )
        self.assertEqual(spawned, [True])


if __name__ == "__main__":
    unittest.main()
