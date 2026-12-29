"""Provider and CLI isolation checks. No real account or model requests."""

import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets
import sys
import threading
import tomllib
from urllib.parse import urlsplit

import pytest

from test_protocols import KIT, run, guest_dataset
from ariadne_xtal.io import write_reflections, write_structure

sys.path.insert(0, str(KIT / "shared"))
from routes import OFFICIAL, ROUTES, select
from kimi import configure, relay


def configuration(alias, endpoint, secret):
    provider, model = alias.split("/", 1)
    return {
        "providers": {provider: {"type": "kimi", "base_url": endpoint, "api_key": secret}},
        "models": {alias: {"provider": provider, "model": model, "support_efforts": ["low", "high", "max"]}},
    }


def test_route_policy_and_private_configuration(tmp_path, monkeypatch):
    secret = secrets.token_hex(16)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    for alias in ROUTES:
        endpoint = "https://api.moonshot.cn/v1" if alias == OFFICIAL else "http://127.0.0.1:8080/v1"
        route = select(configuration(alias, endpoint, secret), alias, "max")
        assert secret not in repr(route)
        configure(tmp_path, tmp_path, "B01", route, "http://127.0.0.1:9999/v1", "max")
        raw = (tmp_path / "config.toml").read_text()
        model = tomllib.loads(raw)
        assert model["thinking"]["effort"] == "max"
        assert model["models"][alias]["model"] == route.model
        assert model["tools"]["enabled"] == ["mcp__ariadne__*"]
        assert secret not in raw + (tmp_path / "mcp.json").read_text()
    for bad in [
        "http://127.0.0.1.example.com:8080",
        "https://example.org",
        "http://notuser@127.0.0.1:9000",
        "http://127.0.0.1:9191?q=1",
    ]:
        with pytest.raises(ValueError):
            select(configuration(ROUTES[0], bad, secret), ROUTES[0])
    with pytest.raises(ValueError):
        select(configuration(OFFICIAL, "http://127.0.0.1:8080", secret), OFFICIAL)
    confused = configuration(ROUTES[0], "http://127.0.0.1:8080", secret)
    confused["models"][ROUTES[0]]["support_efforts"] = ["low"]
    with pytest.raises(ValueError, match="effort"):
        select(confused, ROUTES[0], "max")
    confused["models"][ROUTES[0]]["model"] = "other"
    with pytest.raises(ValueError, match="binding"):
        select(confused, ROUTES[0])


def test_relay_rejects_unexpected_calls():
    route = select(configuration(ROUTES[0], "http://127.0.0.1:1/v1", secrets.token_hex(16)), ROUTES[0])
    events = []
    with relay(route, lambda **kw: events.append(kw)) as (endpoint, token):
        bound = urlsplit(endpoint)
        for name, credential, model, expected in [
            ("responses", "wrong", route.model, 401),
            ("responses", token, "wrong", 400),
            ("unrelated", token, route.model, 404),
        ]:
            conn = http.client.HTTPConnection(bound.hostname, bound.port, timeout=3)
            conn.request(
                "POST",
                bound.path + "/" + name,
                json.dumps({"model": model}),
                {"Authorization": "Bearer " + credential},
            )
            assert conn.getresponse().status == expected
            conn.close()
    assert not events


@pytest.mark.skipif(
    not os.environ.get("ARIADNE_TEST_KIMI"),
    reason="Set ARIADNE_TEST_KIMI to a Kimi Code executable for loopback integration.",
)
@pytest.mark.parametrize("alias", ROUTES[:2])
def test_real_cli_against_scripted_local_provider(tmp_path, alias):
    # Exercise the installed client and real MCP server, without evaluating an LLM.
    home = tmp_path / "home"
    (home / ".kimi-code").mkdir(parents=True)
    job = tmp_path / "study"
    host, obs, settings, _ = guest_dataset()
    write_structure(host, tmp_path / "host.json")
    write_reflections(obs, tmp_path / "data.json")
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    run(
        "prepare-guest",
        "--host",
        tmp_path / "host.json",
        "--observations",
        tmp_path / "data.json",
        "--config",
        tmp_path / "settings.json",
        "--out",
        job,
    )
    secret = secrets.token_hex(21)
    model = alias.split("/", 1)[1]
    received = []
    script = [
        ("survey", {}),
        ("locate", dict(method="robust")),
        ("orientation", dict(method="robust", site=1, scattering="iam", u_iso=0.13)),
        (
            "finish",
            dict(trial="G1", conclusion="axis_only", evidence="Measured synthetic test with balanced ends."),
        ),
    ]

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.headers["Authorization"] != "Bearer " + secret or request["model"] != model:
                return self.send_error(403)
            index = len(received)
            names = [t["function"]["name"] for t in request["tools"]]
            received.append(names)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def chunk(delta, stop=None):
                row = dict(
                    id=f"local-{index}",
                    object="chat.completion.chunk",
                    model=model,
                    created=1,
                    choices=[dict(index=0, delta=delta, finish_reason=stop)],
                )
                self.wfile.write(("data: " + json.dumps(row) + "\n\n").encode())

            chunk({"role": "assistant", "content": ""})
            if index < len(script):
                action, params = script[index]
                function = dict(
                    name="mcp__ariadne__" + action, arguments=json.dumps({"case": "B01", **params})
                )
                chunk(
                    {
                        "tool_calls": [
                            dict(index=0, id="local" + str(index), type="function", function=function)
                        ]
                    }
                )
                chunk({}, "tool_calls")
            else:
                chunk({"content": "Scripted test complete."})
                chunk({}, "stop")
            self.wfile.write(b"data: [DONE]\n\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config = f'''[providers.magpie]
type="kimi"
base_url="http://127.0.0.1:{server.server_port}/v1"
api_key_env="LOCAL_TEST_KEY"
[models."{alias}"]
model="{model}"
provider="magpie"
support_efforts=["high","max"]
'''
        (home / ".kimi-code/config.toml").write_text(config)
        env = dict(
            KIMI_BINARY=os.environ["ARIADNE_TEST_KIMI"],
            HOME=str(home),
            USERPROFILE=str(home),
            LOCAL_TEST_KEY=secret,
        )
        try:
            run("run", job, "--route", alias, "--effort", "max", "--timeout", "90", extra=env)
        finally:
            server.shutdown()
            thread.join()
    assert len(received) >= 4
    for names in received:
        assert all(name.startswith("mcp__ariadne__") for name in names)
    status = json.loads(run("status", job))
    assert status["status"] == "candidate"
    assert status["actions"] == [t[0] for t in script]
    log = (job / "run/B01/requests.jsonl").read_text()
    assert secret not in log and "Scripted test" not in log and "messages" not in log
    assert json.loads(run("audit", job))["audit_R1"] < 1e-5
