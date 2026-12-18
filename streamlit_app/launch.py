"""Windows launcher for the local NeuroBreast AI app."""

import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import psutil

APP = Path(__file__).resolve().with_name("app.py")
HOST = "127.0.0.1"


def running_port():
    for proc in psutil.process_iter(["name", "cmdline"]):
        args = proc.info["cmdline"] or []
        if "streamlit" not in args or "run" not in args:
            continue
        try:
            script = Path(proc.cwd()) / args[args.index("run") + 1]
            if script.resolve() == APP:
                for conn in proc.net_connections("tcp4"):
                    if conn.status == psutil.CONN_LISTEN and conn.laddr.ip == HOST:
                        return conn.laddr.port
        except (psutil.Error, OSError, IndexError):
            continue
    return None


def main():
    port = running_port()
    child = None
    if port is None:
        with socket.socket() as probe:
            try:
                probe.bind((HOST, 8501))
            except OSError:
                probe.bind((HOST, 0))
            port = probe.getsockname()[1]
        child = subprocess.Popen(
            [sys.executable, "-B", "-m", "streamlit", "run", APP.name,
             "--server.headless=true", f"--server.address={HOST}", f"--server.port={port}"],
            cwd=APP.parent,
        )
        print("Keep this window open while using the app.", flush=True)
    url = f"http://{HOST}:{port}"
    print(f"NeuroBreast AI   {url}", flush=True)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if child and child.poll() is not None:
            return 1
        if child and not any(
            c.status == psutil.CONN_LISTEN and c.laddr.port == port
            for c in psutil.Process(child.pid).net_connections("tcp4")
        ):
            time.sleep(0.5)
            continue
        try:
            with urlopen(url + "/_stcore/health", timeout=10) as response:
                if response.read().strip() == b"ok":
                    break
        except OSError:
            pass
        time.sleep(0.3)
    else:
        if child:
            child.terminate()
        print("Timed out waiting for Streamlit.")
        return 1
    try:
        os.startfile(url)
    except OSError:
        print(f"Open this address in your browser manually: {url}")
        if not child:
            input("Press Enter to close.")
    return child.wait() if child else 0


if __name__ == "__main__":
    sys.exit(main())
