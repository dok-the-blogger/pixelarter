"""Binary transport over a preconfigured SSH alias."""

import re
import subprocess
import threading

from . import wire


def exchange(host, command, stream, reply, timeout, limit):
    """Send only to a known SSH host, never run remote output as a script."""
    wire.check(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", host), "invalid SSH alias")
    argv = [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oClearAllForwardings=yes",
        "-oForwardAgent=no",
        "-oConnectTimeout=20",
        "-oServerAliveInterval=15",
        "-oServerAliveCountMax=3",
        host,
        command,
    ]
    # A regular file as stdin also prevents stdout back-pressure during upload.
    stream.seek(0)
    with subprocess.Popen(argv, stdin=stream, stdout=subprocess.PIPE) as proc:
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
        try:
            size = 0
            while block := proc.stdout.read(1 << 20):
                size += len(block)
                wire.check(size <= limit, "oversized result")
                reply.write(block)
            if proc.wait():
                raise RuntimeError("SSH worker failed")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
