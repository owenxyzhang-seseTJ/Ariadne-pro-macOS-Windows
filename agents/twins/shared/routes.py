"""Validate Kimi Code model names and provider bindings without printing secrets."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib
from urllib.parse import urlsplit

OFFICIAL = "Kimi For Coding/kimi-k3.1-pro"
ROUTES = (
    "magpie/kimi/kimi-k3.1-pro",
    "magpie/codex/gpt-6.3-astra",
    OFFICIAL,
    "magpie/agi-tongji-edu/Kimi-K3.1-Pro",
    "magpie/workbuddy/kimi-k3.1-pro",
    "magpie/workbuddy/kimi-k3.2-flash",
)
EFFORTS = ("max", "high", "low")


def read_config():
    path = Path.home() / ".kimi-code/config.toml"
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError:
        raise ValueError("Unable to parse the local Kimi Code configuration.") from None


@dataclass(frozen=True)
class Route:
    alias: str
    model: str
    endpoint: str
    efforts: tuple
    secret: str = field(repr=False)

    @property
    def provider(self):
        return self.alias.split("/", 1)[0]


def select(config, alias, effort=None):
    if alias not in ROUTES:
        raise ValueError("Unknown Kimi Code route.")
    name, model = alias.split("/", 1)
    spec = config.get("models", {}).get(alias, {})
    provider = config.get("providers", {}).get(name, {})
    if spec.get("model") != model or spec.get("provider", name) != name or provider.get("type") != "kimi":
        raise ValueError("Kimi Code model/provider binding unavailable. Check doctor.")
    endpoint = provider.get("base_url", "").rstrip("/")
    url = urlsplit(endpoint)
    if alias == OFFICIAL:
        if endpoint != "https://api.moonshot.cn/v1":
            raise ValueError("Expected the official Moonshot HTTPS provider.")
    elif (
        url.scheme != "http"
        or url.hostname != "127.0.0.1"
        or not url.port
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or any(c in endpoint for c in '\r\n\t"\\')
    ):
        raise ValueError("Magpie must be a loopback HTTP provider with an explicit port.")
    key = provider.get("api_key") or os.environ.get(provider.get("api_key_env", ""))
    if not isinstance(key, str) or not key.strip() or "\r" in key or "\n" in key:
        raise ValueError("Provider credential unavailable.")
    supported = spec.get("support_efforts", ["high"] if alias != OFFICIAL else EFFORTS)
    efforts = tuple(x for x in EFFORTS if x in supported)
    if not efforts or (effort and effort not in efforts):
        raise ValueError("Unsupported effort for this specific route. Check doctor.")
    return Route(alias, model, endpoint, efforts, key)


def available():
    config = read_config()
    result = {}
    for name in ROUTES:
        try:
            result[name] = select(config, name).efforts
        except ValueError:
            pass
    return result
