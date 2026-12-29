"""Run an isolated Kimi Code client with one model and only the case MCP service."""

from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from urllib.parse import urlsplit

from routes import OFFICIAL, read_config, select

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def relay(route, emit):
    """Give the child a random session credential and forward only matching model calls."""
    url = urlsplit(route.endpoint)
    session_key = secrets.token_urlsafe(24)
    paths = {url.path + "/chat/completions", url.path + "/responses"}

    class Request(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if not secrets.compare_digest(self.headers.get("Authorization", ""), "Bearer " + session_key):
                return self.send_error(401)
            if self.path not in paths:
                return self.send_error(404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 12_000_000:
                    return self.send_error(413)
                body = self.rfile.read(length)
                request = json.loads(body)
                if not isinstance(request, dict) or request.get("model") != route.model:
                    return self.send_error(400)
            except ValueError:
                return self.send_error(400)
            emit(request=route.model, stream=request.get("stream") is True)
            headers = {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + route.secret,
                "Accept-Encoding": "identity",
            }
            for header in ("Accept", "User-Agent"):
                if self.headers.get(header):
                    headers[header] = self.headers[header]
            client = HTTPSConnection if route.alias == OFFICIAL else HTTPConnection
            conn = client(url.hostname, url.port, timeout=520)
            sent = False
            try:
                conn.request("POST", self.path, body, headers)
                response = conn.getresponse()
                emit(status=response.status)
                self.send_response(response.status)
                for name in ("Content-Type", "Retry-After", "Content-Encoding", "Cache-Control"):
                    if response.getheader(name):
                        self.send_header(name, response.getheader(name))
                self.send_header("Connection", "close")
                self.end_headers()
                sent = True
                while block := response.read1(65536):
                    self.wfile.write(block)
                    self.wfile.flush()
            except Exception as exc:
                emit(relay_error=type(exc).__name__)
                if not sent:
                    self.send_error(502)
            finally:
                conn.close()

    with ThreadingHTTPServer(("127.0.0.1", 0), Request) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{url.path}", session_key
        finally:
            server.shutdown()
            thread.join()


def configure(home, work, case, route, endpoint, effort):
    caps = 'capabilities = ["thinking","tool_use"]'
    if route.alias == OFFICIAL:
        caps = 'capabilities = ["tool_use","image_in","always_thinking"]\nadaptive_thinking = true'
    config = f'''default_model = "{route.alias}"
[thinking]
enabled = true
effort = "{effort}"
[tools]
enabled = ["mcp__ariadne__*"]
[providers."{route.provider}"]
type = "kimi"
base_url = {json.dumps(endpoint)}
api_key_env = "ARIADNE_SESSION_TOKEN"
[models."{route.alias}"]
provider = "{route.provider}"
model = "{route.model}"
max_context_size = 131072
max_output_size = 16384
{caps}
support_efforts = {json.dumps(route.efforts)}
default_effort = "{effort}"
'''
    (home / "config.toml").write_text(config, encoding="utf-8")
    thread_vars = (
        "ARIADNE_CPU_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONUTF8",
    )
    env = dict.fromkeys(thread_vars, "1")
    env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    if "ARIADNE_SHELXT" in os.environ:
        env["ARIADNE_SHELXT"] = os.environ["ARIADNE_SHELXT"]
    tool = dict(
        command=sys.executable,
        args=[str(ROOT / "code/mcp.py"), "live", case],
        transport="stdio",
        cwd=str(work),
        enabled=True,
        deferred=False,
        toolTimeoutMs=7200000,
        env=env,
    )
    (home / "mcp.json").write_text(json.dumps({"mcpServers": {"ariadne": tool}}), encoding="utf-8")


def run(case):
    route = select(read_config(), os.environ["KIMI_ROUTE"], os.environ["KIMI_EFFORT"])
    effort = os.environ["KIMI_EFFORT"]
    cli = shutil.which(os.environ.get("KIMI_BINARY") or "kimi")
    if not cli:
        raise ValueError("Set KIMI_BINARY or install Kimi Code.")
    dest = ROOT / "run" / case
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "lock.json").is_file():
        raise ValueError("This job is frozen.")
    binding = {"route": route.alias, "model": route.model, "effort": effort}
    entry = dest / "client.json"
    if entry.exists():
        if json.loads(entry.read_text()) != binding:
            raise ValueError("Resume with the original model and effort, or prepare a new job.")
    else:
        with entry.open("x") as f:
            json.dump(binding, f)
    mutex = threading.Lock()

    def emit(**values):
        with mutex, (dest / "requests.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), **values}), file=f)

    with tempfile.TemporaryDirectory(prefix="ariadne-kc-") as tmp, relay(route, emit) as (endpoint, token):
        root = Path(tmp)
        home, work, skills = [root / s for s in ("home", "work", "skills")]
        for folder in (home, work, skills):
            folder.mkdir(mode=0o700)
        configure(home, work, case, route, endpoint, effort)
        env = {
            k: os.environ[k]
            for k in ("PATH", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT")
            if k in os.environ
        }
        env.update(
            HOME=tmp,
            USERPROFILE=tmp,
            KIMI_CODE_HOME=str(home),
            KIMI_CODE_NO_AUTO_UPDATE="1",
            KIMI_CODE_MODEL_CATALOG_REFRESH_ON_START="0",
            KIMI_CODE_INFINITE_RETRY="0",
            ARIADNE_SESSION_TOKEN=token,
            LANG="en_US.UTF-8",
            TMPDIR=tmp,
            TMP=tmp,
            TEMP=tmp,
            NO_COLOR="1",
            NO_PROXY="127.0.0.1,localhost",
        )
        cmd = [
            cli,
            "--skills-dir",
            str(skills),
            "--agent-file",
            str(ROOT / "code/agent.md"),
            "--model",
            route.alias,
            "--output-format",
            "stream-json",
            "--prompt",
            "--stdin",
        ]
        prompt = (ROOT / "code/live.txt").read_text(encoding="utf-8").strip() + " " + case
        if (dest / "calls.jsonl").exists():
            prompt += " Resume using survey and the remaining budget."
        emit(event="start", **binding)
        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=work,
            env=env,
            start_new_session=os.name != "nt",
        ) as proc:
            try:
                proc.communicate(prompt.encode(), timeout=int(os.environ.get("KC_LIMIT", "18000")))
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                emit(event="interrupted")
                with suppress(ProcessLookupError):
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                    else:
                        os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        proc.kill()
                    else:
                        with suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGKILL)
    locked = (dest / "lock.json").is_file()
    emit(event="end", exit=proc.returncode, committed=locked)
    return 0 if locked else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "live" or not re.fullmatch(r"B[0-9]{2}", sys.argv[2]):
        sys.exit("Invalid invocation.")
    try:
        sys.exit(run(sys.argv[2]))
    except (ValueError, OSError) as error:
        sys.exit(str(error))
