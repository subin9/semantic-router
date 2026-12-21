"""Point OpenClaw, Antigravity or Copilot CLI at a Router gateway, as `vllm-sr
connect openclaw`, `antigravity` and `copilot-cli` do.

Each calls the gateway's Chat Completions API. No file written here holds a key:
OpenClaw reads it from the variable its SecretRef names, and the Antigravity and
Copilot CLI shell files read the variable, or name the key command, when they
are loaded.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cli import harness_connect as hc

PROVIDER = hc.PROVIDER
NAME = "vLLM Semantic Router"

# --- OpenClaw ---------------------------------------------------------------------

OPENCLAW_OWNED = f"models/providers/{PROVIDER}"


def openclaw_state(env: dict[str, str]) -> Path:
    """OpenClaw's state directory, which holds its agents: $OPENCLAW_STATE_DIR,
    by default ~/.openclaw."""
    return Path(env.get("OPENCLAW_STATE_DIR") or Path.home() / ".openclaw")


def openclaw_config(env: dict[str, str]) -> Path:
    """The configuration file OpenClaw reads: $OPENCLAW_CONFIG_PATH, else
    openclaw.json in its state directory."""
    if env.get("OPENCLAW_CONFIG_PATH"):
        return Path(env["OPENCLAW_CONFIG_PATH"])
    return openclaw_state(env) / "openclaw.json"


def openclaw_provider(
    gateway: str,
    model: str,
    key_env: str | None,
    context_window: int | None,
    max_tokens: int,
) -> dict[str, Any]:
    """The provider entry on Chat Completions. The key is a SecretRef to the
    variable, resolved when OpenClaw calls; a listener without keys gets auth
    none, which sends no Authorization header. The model sends OpenClaw's
    session in prompt_cache_key, which Router Replay files its runs under."""
    entry: dict[str, Any] = {
        "id": model,
        "name": model,
        "maxTokens": max_tokens,
        "compat": {"supportsPromptCacheKey": True},
    }
    if context_window:
        entry["contextWindow"] = context_window
    provider: dict[str, Any] = {
        "name": NAME,
        "baseUrl": gateway.rstrip("/") + "/v1",
        "api": "openai-completions",
    }
    if key_env:
        provider["apiKey"] = {"source": "env", "provider": "default", "id": key_env}
    else:
        provider["auth"] = "none"
    return {**provider, "models": [entry]}


def openclaw_change(path: Path, entry: dict[str, Any]) -> hc.Change:
    return hc.Change(path, "json", {OPENCLAW_OWNED: entry})


def openclaw_refusal(config: Path, ref: str) -> str | None:
    """The setting that refuses ref as a model override, or None: a non-empty
    agents.defaults.modelPolicy.allow that names neither ref nor a wildcard
    covering it, or, in a configuration OpenClaw has not migrated to that
    policy, a non-empty agents.defaults.models (OpenClaw 2026.12)."""
    try:
        held = json.loads(hc.read(config) or "{}")
    except ValueError:
        return None
    defaults = (held.get("agents") or {}).get("defaults") or {}
    allow = (defaults.get("modelPolicy") or {}).get("allow") or []
    if allow:
        covered = any(
            ref == one or (one.endswith("*") and ref.startswith(one[:-1]))
            for one in allow
        )
        return None if covered else "agents.defaults.modelPolicy.allow"
    migrated = ((held.get("meta") or {}).get("migrations") or {}).get(
        "modelPolicyAllowlist"
    )
    legacy = defaults.get("models") or {}
    if legacy and not migrated and ref not in legacy:
        return "agents.defaults.models"
    return None


def openclaw_agent_overrides(state: Path, gateway: str) -> list[Path]:
    """Each agent's models.json in the state directory that names provider
    vllm-sr with another base URL: OpenClaw takes an agent's own base URL over
    the configuration's."""
    found = []
    for path in sorted(state.glob("agents/*/agent/models.json")):
        try:
            held = json.loads(hc.read(path) or "{}")
        except ValueError:
            continue
        provider = (held.get("providers") or {}).get(PROVIDER) or {}
        url = str(provider.get("baseUrl") or "")
        if url and url.rstrip("/") != gateway.rstrip("/") + "/v1":
            found.append(path)
    return found


# --- Antigravity and Copilot CLI ---------------------------------------------------

ENV_FILE = "vllm-sr.env"


@dataclass(frozen=True)
class EnvHarness:
    """A harness that reads its gateway only from its environment: connect
    writes the variables to a shell file in its home, to load where it starts,
    or sets them for one session (--launch)."""

    harness: str
    binary: str
    url: str  # the variable that names the gateway
    model: str  # the variable that names the entrypoint
    key: str  # the variable the key goes in
    headers: str  # the variable of extra request headers
    # the variable the harness runs a key command from, when it has one; else
    # the file runs the command for the key when it is loaded
    key_command: str | None
    # whether the harness needs the key variable set even without a key
    placeholder: bool

    def header_value(self, headers: dict[str, str]) -> str:
        """agy reads its extra headers as a JSON object, Copilot CLI and Cursor
        CLI as `Name: Value` lines."""
        if self.harness == "antigravity":
            return json.dumps(headers)
        return "\n".join(f"{name}: {value}" for name, value in headers.items())


AGY = EnvHarness(
    harness="antigravity",
    binary="agy",
    url="AGY_LLM_GATEWAY_URL",
    model="AGY_LLM_GATEWAY_TIER_PRO",
    key="AGY_LLM_GATEWAY_API_KEY",
    headers="AGY_LLM_GATEWAY_HEADERS",
    key_command=None,
    placeholder=True,
)
COPILOT = EnvHarness(
    harness="copilot-cli",
    binary="copilot",
    url="COPILOT_PROVIDER_BASE_URL",
    model="COPILOT_MODEL",
    key="COPILOT_PROVIDER_API_KEY",
    headers="COPILOT_PROVIDER_HEADERS",
    key_command="COPILOT_PROVIDER_API_KEY_COMMAND",
    placeholder=False,
)
# Cursor's CLI as agent-cli-local (cursor-agent-local), which calls a provider
# of your own itself and, in its authless mode, needs no Cursor sign-in or
# Cursor service (checked with 2026.12.15). Its key command runs in the file.
CURSOR = EnvHarness(
    harness="cursor",
    binary="cursor-agent-local",
    url="CURSOR_LOCAL_AGENT_BASE_URL",
    model="CURSOR_MODEL",
    key="CURSOR_LOCAL_AGENT_API_KEY",
    headers="CURSOR_LOCAL_AGENT_HEADERS",
    key_command=None,
    placeholder=False,
)
ENV_HARNESSES = {spec.harness: spec for spec in (AGY, COPILOT, CURSOR)}
TIERS = ("PRO", "FLASH", "FLASH_LITE")


def agy_home(env: dict[str, str]) -> Path:
    return Path(env.get("HOME") or Path.home()) / ".gemini" / "antigravity-cli"


def cursor_home(env: dict[str, str]) -> Path:
    """Cursor CLI's home, ~/.cursor, which also holds its chats."""
    return Path(env.get("HOME") or Path.home()) / ".cursor"


def cursor_settings(gateway: str, model: str) -> dict[str, str]:
    """Cursor CLI's local agent variables other than the key: the provider's
    base URL, which takes /v1, the model it asks for, and the authless mode, in
    which it signs in to no Cursor account and calls no Cursor service."""
    return {
        CURSOR.url: gateway.rstrip("/") + "/v1",
        CURSOR.model: model,
        "CURSOR_ENABLE_AUTHLESS": "1",
    }


def copilot_home(env: dict[str, str]) -> Path:
    """Copilot CLI's home: $COPILOT_HOME, by default ~/.copilot."""
    home = env.get("COPILOT_HOME") or Path(env.get("HOME") or Path.home()) / ".copilot"
    return Path(home)


def agy_settings(gateway: str, model: str) -> dict[str, str]:
    """agy's gateway variables other than the key. Its URL has no /v1, since agy
    adds /v1/chat/completions itself; a subagent asks for a tier, which goes to
    the model the session uses. Without AGY_LLM_GATEWAY_MODELS, agy lists the
    gateway's models and asks each for its full output."""
    return {
        AGY.url: gateway.rstrip("/"),
        "AGY_LLM_GATEWAY_WIRE_PROTOCOL": "openai",
        **{f"AGY_LLM_GATEWAY_TIER_{tier}": model for tier in TIERS},
    }


def copilot_settings(
    gateway: str, model: str, context_window: int | None, max_output: int
) -> dict[str, str]:
    """Copilot CLI's provider variables other than the key: Chat Completions on
    an OpenAI-compatible provider, whose base URL takes /v1, and the model's
    limits, since Copilot CLI assumes 128,000 prompt tokens for a model it does
    not know. Output gets at most a quarter of the window and the prompt the
    rest: Copilot CLI's opening request alone took 14,266 tokens (1.0.129,
    Qwen3-32B's tokenizer, on the Router's Replay), and it sends nothing when
    its system prompt and tools do not fit the prompt limit."""
    if context_window:
        max_output = min(max_output, context_window // 4)
    settings = {
        COPILOT.url: gateway.rstrip("/") + "/v1",
        "COPILOT_PROVIDER_TYPE": "openai",
        "COPILOT_PROVIDER_WIRE_API": "completions",
        COPILOT.model: model,
        "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS": str(max_output),
    }
    if context_window:
        prompt = context_window - max_output
        settings["COPILOT_PROVIDER_MAX_PROMPT_TOKENS"] = str(prompt)
    return settings


def env_text(
    spec: EnvHarness,
    settings: dict[str, str],
    key_env: str | None,
    key_command: str | None,
) -> str:
    """The shell file that sets the harness's gateway variables when it is
    loaded. It never holds the key: the key line reads the variable, or the
    harness runs the command (its own key command variable), or the file runs
    it when it is loaded, on lines of its own, so a comment in it ends there,
    and a failed command says so instead of leaving an empty key."""
    command = f"vllm-sr connect {spec.harness}"
    lines = [
        f"# {command}: {spec.binary}'s gateway settings. Load them in the shell",
        f"# that starts {spec.binary}; {command} --undo removes them.",
        *(f"export {name}={shlex.quote(value)}" for name, value in settings.items()),
    ]
    # a key or key command an earlier file left in the shell must not reach
    # this gateway
    lines.append(f"unset {' '.join(n for n in (spec.key, spec.key_command) if n)}")
    if key_command and spec.key_command:
        lines.append(f"export {spec.key_command}={shlex.quote(key_command)}")
    elif key_command:
        lines += [
            f'{spec.key}="$(\n{key_command}\n)" || echo "{ENV_FILE}: the key'
            f' command failed, so {spec.binary} has no gateway key" >&2',
            f"export {spec.key}",
        ]
    elif key_env:
        lines += [f'{spec.key}="${{{key_env}}}"', f"export {spec.key}"]
    elif spec.placeholder:
        lines.append(f"export {spec.key}={shlex.quote(hc.NO_KEY)}")
    return "\n".join(lines) + "\n"


def env_change(home: Path, text: str) -> hc.Change:
    return hc.Change(home / ENV_FILE, "file", {"file": text})


def env_written(spec: EnvHarness, text: str) -> dict[str, str]:
    """What an env file connect wrote sets: each exported variable with its
    value, and the key's source as key_env or key_command (never a key)."""
    found = {}
    # each value read from where it starts, so a quoted one spanning lines
    # reads whole
    for match in re.finditer(r"^export (\w+)=", text, re.M):
        lexer = shlex.shlex(text[match.end() :], posix=True)
        lexer.whitespace_split = True
        try:
            found[match.group(1)] = next(lexer)
        except (StopIteration, ValueError):
            continue
    if read := re.search(rf'^{spec.key}="\$\{{(\w+)\}}"$', text, re.M):
        found["key_env"] = read.group(1)
    if ran := re.search(rf'^{spec.key}="\$\(\n(.*)\n\)" \|\|', text, re.M | re.S):
        found["key_command"] = ran.group(1)
    if spec.key_command and spec.key_command in found:
        found["key_command"] = found.pop(spec.key_command)
    return found


# --- DeepSeek Harness ---------------------------------------------------------------

DSH_PATCH = "cordis.patch.yml"
# the entries connect adds to a profile's patch list: the provider, and the
# profile's default model, which dsh headless and a new session use
DSH_ENTRIES = ("llm-pi-ai", "agent-default-model")


def dsh_home(env: dict[str, str]) -> Path:
    """DeepSeek Harness's home: $DSH_HOME, by default ~/.dsh."""
    return Path(env.get("DSH_HOME") or Path(env.get("HOME") or Path.home()) / ".dsh")


def dsh_entries(
    gateway: str,
    model: str,
    key_env: str,
    context_window: int | None,
    max_output: int,
    headers: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """The patch entries: a pi-ai provider on Chat Completions, reading the key
    from the variable apiKeyEnv names when it calls, and the profile's default
    model. dsh refuses a provider without a key (0.3.0-rc.4), so apiKeyEnv is
    named for a listener without keys too, whose variable then holds any value.
    Output gets at most a quarter of the window, as for Copilot CLI: dsh's
    opening request took 6,060 tokens (0.3.0-rc.4, Qwen3-32B). With
    promptCacheKeyMode enabled dsh sends its session id in prompt_cache_key,
    which the Router keys the session on; by default it sends the key only to
    api.openai.com."""
    entry: dict[str, Any] = {"id": model}
    if context_window:
        entry["contextWindow"] = context_window
        max_output = min(max_output, context_window // 4)
    entry["maxTokens"] = max_output
    provider: dict[str, Any] = {
        "displayName": NAME,
        "api": "openai-completions",
        "baseURL": gateway.rstrip("/") + "/v1",
        "apiKeyEnv": key_env,
        "compat": {"promptCacheKeyMode": "enabled"},
    }
    if headers:
        provider["headers"] = headers
    provider["models"] = [entry]
    return [
        {"id": "llm-pi-ai", "config": {"providers": {PROVIDER: provider}}},
        {"id": "agent-default-model", "config": {"provider": PROVIDER, "model": model}},
    ]


class _TaggedLoader(yaml.SafeLoader):
    """Reads a dsh patch list, whose entries may hold `!!js` expressions."""


_TaggedLoader.add_multi_constructor("", lambda *_: "<tagged>")


def dsh_patch_ids(text: str) -> list[str]:
    """The ids of the entries a profile's patch list holds; raises ValueError
    when it is not a list."""
    held = yaml.load(text or "[]", Loader=_TaggedLoader)
    if held is None:
        return []
    if not isinstance(held, list):
        raise ValueError("it is not a YAML list of patch entries")
    return [str(e.get("id")) for e in held if isinstance(e, dict)]


def dsh_patch_text(old: str, entries: list[dict[str, Any]]) -> str:
    """old with entries added after the ones it holds, its comments kept: an
    empty `[]` list is replaced, a block list continued."""
    block = yaml.safe_dump(entries, sort_keys=False)
    lines = old.splitlines(keepends=True)
    body = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    empty = len(body) == 1 and yaml.load(body[0], Loader=_TaggedLoader) == []
    kept = "".join(ln for ln in lines if not (empty and ln is body[0]))
    if kept and not kept.endswith("\n"):
        kept += "\n"
    text = kept + block
    # what reads back as the same list with the entries after it, or nothing
    want = [*dsh_patch_ids(old), *(e["id"] for e in entries)]
    if dsh_patch_ids(text) != want:
        raise ValueError("its list is not one connect can add entries to")
    return text


def dsh_base(path: Path) -> str:
    """The patch list to add the entries to: as it was before connect wrote it,
    while it holds just what connect wrote, so a second run replaces them; else
    as it is now."""
    now = hc.read(path) or ""
    record = json.loads(hc.read(path.parent / hc.MANIFEST) or "{}")
    for item in record.get("files") or []:
        if (
            item.get("path") == str(path)
            and "file_before" in item
            and item.get("file_written") == hc._digest(now)
        ):
            return item["file_before"] or ""
    return now


def dsh_written(text: str) -> dict[str, Any]:
    """The provider and model a patch list connect wrote holds."""
    try:
        held = yaml.load(text or "[]", Loader=_TaggedLoader) or []
    except yaml.YAMLError:
        return {}
    entries = {e.get("id"): e.get("config") or {} for e in held if isinstance(e, dict)}
    provider = ((entries.get("llm-pi-ai") or {}).get("providers") or {}).get(PROVIDER)
    return {
        "provider": provider if isinstance(provider, dict) else {},
        "model": (entries.get("agent-default-model") or {}).get("model"),
    }


# --- connect status ---------------------------------------------------------------


def connections(manifest_dir: Path) -> list[dict[str, Any]]:
    """What the undo record in manifest_dir says connect set up for OpenClaw,
    Antigravity, Copilot CLI or DeepSeek Harness, and whether each file still
    holds it."""
    record = json.loads(hc.read(manifest_dir / hc.MANIFEST) or "{}")
    found = []
    for item in record.get("files") or []:
        keys = item.get("keys") or {}
        if OPENCLAW_OWNED in keys and item["kind"] == "json":
            found.append(_openclaw(keys[OPENCLAW_OWNED].get("written"), item))
        elif item["kind"] == "file":
            written = (keys.get("file") or {}).get("written")
            read = {ENV_FILE: _env_harness, DSH_PATCH: _dsh}.get(
                Path(item["path"]).name
            )
            found.append(_exact(read(written, item), written) if read else None)
    return [entry for entry in found if entry]


def _entry(harness, gateway, model, window, key_env, item, **more) -> dict:
    return {
        "harness": harness,
        "provider": PROVIDER,
        "gateway": gateway or None,
        "model": model,
        "context_window": window,
        "login": "gateway key" if key_env else "no key",
        "key_env": key_env,
        "key_command": None,
        "files": [hc.file_state(item)],
        **more,
    }


def _openclaw(written: Any, item: dict) -> dict | None:
    if not isinstance(written, dict):
        return None
    model = (written.get("models") or [{}])[0]
    key = written.get("apiKey")
    key_env = key.get("id") if isinstance(key, dict) else None
    return _entry(
        "openclaw",
        str(written.get("baseUrl") or "").removesuffix("/v1"),
        model.get("id"),
        model.get("contextWindow"),
        key_env,
        item,
    )


def _env_harness(written: Any, item: dict) -> dict | None:
    if not isinstance(written, str):
        return None
    spec = next(
        (s for s in ENV_HARNESSES.values() if f"export {s.url}=" in written), None
    )
    if spec is None:
        return None
    values = env_written(spec, written)
    window = None
    if spec is COPILOT and "COPILOT_PROVIDER_MAX_PROMPT_TOKENS" in values:
        window = sum(
            int(values[k])
            for k in (
                "COPILOT_PROVIDER_MAX_PROMPT_TOKENS",
                "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS",
            )
        )
    entry = _entry(
        spec.harness,
        values.get(spec.url, "").removesuffix("/v1"),
        values.get(spec.model),
        window,
        values.get("key_env"),
        item,
        settings={
            k: v for k, v in values.items() if k not in ("key_env", "key_command")
        },
    )
    if values.get("key_command"):
        entry.update(login="key command", key_command=values["key_command"])
    return entry


def _exact(entry: dict | None, written: Any) -> dict | None:
    """entry, with its file changed once it holds anything but what connect
    wrote: a line added after it can point the harness at another gateway."""
    if entry is None:
        return None
    state = entry["files"][0]
    if state["state"] == "as written" and hc.read(Path(state["path"])) != written:
        state["state"] = "changed"
    return entry


def _dsh(written: Any, item: dict) -> dict | None:
    if not isinstance(written, str):
        return None
    held = dsh_written(written)
    provider = held["provider"]
    model = (provider.get("models") or [{}])[0]
    return _entry(
        "deepseek-harness",
        str(provider.get("baseURL") or "").removesuffix("/v1"),
        held["model"] or model.get("id"),
        model.get("contextWindow"),
        provider.get("apiKeyEnv"),
        item,
        profile=Path(item["path"]).parent.name,
    )
