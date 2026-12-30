"""Run a local llama.cpp llama-server on 127.0.0.1 and measure it."""
import json
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never leave this machine


class EngineError(RuntimeError):
    pass


def peak_rss(pid):
    """(bytes, method). Linux/Windows report the true peak; elsewhere it is sampled."""
    status = Path(f"/proc/{pid}/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024, "peak"
    try:
        import psutil
    except ImportError:
        raise EngineError("memory measurement needs: pip install -r requirements/eval.txt") from None
    info = psutil.Process(pid).memory_info()
    peak = getattr(info, "peak_wset", None)
    return (peak, "peak") if peak else (info.rss, "sampled")


def is_loopback(ip):
    return ip in ("127.0.0.1", "::1") or ip.startswith("127.") or ip.startswith("::ffff:127.")


def offline_status(pid):
    """Does the server process hold any network connection that is not on this machine?"""
    try:
        import psutil
    except ImportError:
        return {"checked": False, "reason": "psutil not installed"}
    try:
        outside = set()
        for conn in psutil.Process(pid).net_connections(kind="inet"):
            for address in (conn.laddr, conn.raddr):
                if address and not is_loopback(address.ip):
                    outside.add(f"{address.ip}:{address.port}")
        return {"checked": True, "non_loopback": sorted(outside)}
    except (psutil.Error, AttributeError) as e:
        return {"checked": False, "reason": str(e) or type(e).__name__}


class Server:
    def __init__(self, command, model, context, threads, timeout=180):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.args = [*command, "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                     "-c", str(context), "-t", str(threads), "-ngl", "0", "-np", "1"]
        self.timeout = timeout
        self.memory, self.method = 0, None

    def __enter__(self):
        self.log = tempfile.TemporaryFile()
        start = time.perf_counter()
        try:
            self.process = subprocess.Popen(self.args, stdout=self.log, stderr=subprocess.STDOUT)
        except OSError as e:
            self.log.close()
            raise EngineError(f"cannot start server: {e}") from None
        while time.perf_counter() - start < self.timeout:
            if self.process.poll() is not None:
                break
            try:
                HTTP.open(self.url + "/health", timeout=5).close()
                self.load_seconds = time.perf_counter() - start
                return self
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(0.2)
        self.log.seek(0)
        tail = self.log.read()[-1500:].decode(errors="replace")
        self.__exit__()
        raise EngineError(f"server did not become ready:\n{tail}")

    def complete(self, prompt, max_tokens, seed):
        body = {"prompt": prompt, "n_predict": max_tokens, "temperature": 0, "top_k": 1,
                "seed": seed, "stop": ["\n"], "cache_prompt": False}
        request = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        start = time.perf_counter()
        try:
            with HTTP.open(request, timeout=self.timeout) as response:
                reply = json.load(response)
            text = reply["content"].strip()
        except (OSError, KeyError, ValueError) as e:
            raise EngineError(f"generation failed: {e}") from None
        memory, self.method = peak_rss(self.process.pid)
        self.memory = max(self.memory, memory)
        return {"text": text, "seconds": time.perf_counter() - start,
                "tokens": reply.get("tokens_predicted", 0), "timings": reply.get("timings", {})}

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()
