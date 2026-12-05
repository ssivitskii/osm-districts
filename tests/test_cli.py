import subprocess
import sys


def test_cli_help():
    for cmd in ([], ["run"], ["cluster"], ["train"], ["evaluate"]):
        r = subprocess.run([sys.executable, "-m", "osm_districts", *cmd, "--help"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
