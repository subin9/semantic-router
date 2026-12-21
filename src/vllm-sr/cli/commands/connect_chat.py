"""`vllm-sr connect openclaw`, `antigravity`, `copilot-cli` and
`deepseek-harness`: route those agents' Chat Completions calls through a Router
gateway."""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from pathlib import Path

import click
import yaml

from cli import harness_chat as hch
from cli import harness_check as hk
from cli import harness_connect as hc
from cli import harness_router_check as rc
from cli import harness_session as hs
from cli.commands import connect as base
from cli.terminal import echo, warning

PROBE = {rc.PROBE_HEADER: rc.PROBE_VALUE}


def _chat_options(command):
    return base._options(command, launch_and_vsr=False)


def _gateway_key(harness, router_config, base_url, serve, model, key_env_name, dry_run):
    """The gateway and its configuration, started when nothing answers, and the
    key from key_env_name. Refuses a gateway that presents each client's own
    login upstream: none of these harnesses sends a login of its own."""
    env = dict(os.environ)
    gateway, doc = base._gateway(router_config, base_url)
    base._start_router(gateway, router_config, base_url, serve, dry_run)
    caller = rc.caller_provider(doc, model)
    if caller is not None:
        name = base.HARNESS_LOGINS[harness][0]
        raise click.ClickException(
            f"The gateway presents each client's own {caller} login upstream for"
            f" {model}, and {name} sends a gateway key, never a login, so every"
            " call would be refused. Point it at an entrypoint whose backends take"
            " the Router's own credentials."
        )
    token, from_env = hc.token_from(env, key_env_name)
    return env, gateway, doc, token, from_env


def _only_key_env(harness: str, key_command: str | None, why: str) -> None:
    if key_command:
        name = base.HARNESS_LOGINS[harness][0]
        raise click.UsageError(
            f"{name} {why}, so it takes --api-key-env, not --key-command."
        )


@click.command("openclaw")
@_chat_options
def openclaw(
    router_config,
    base_url,
    serve,
    model,
    api_key_env,
    dry_run,
    undo,
    context_window,
    yes,
    check,
    key_command,
):
    """Route OpenClaw's model calls through the gateway, as a provider in openclaw.json."""
    env = dict(os.environ)
    config = hch.openclaw_config(env)
    home = config.parent
    base._check_launch(False, (), undo, check=check)
    if undo:
        base._undo(home, dry_run)
        return
    _only_key_env(
        "openclaw",
        key_command,
        "runs a command for a key only as an exec secret provider, an absolute"
        " binary of your own that speaks its JSON protocol",
    )
    env, gateway, doc, token, from_env = _gateway_key(
        "openclaw", router_config, base_url, serve, model, api_key_env, dry_run
    )
    base._require_key(doc, base_url, from_env, api_key_env, False)
    key_env = api_key_env if from_env else None
    window, notes = base._context_window(doc, model, context_window)
    entry = hch.openclaw_provider(
        gateway, model, key_env, window, rc.output_limit(doc, model)
    )
    secrets = [token] if from_env else []
    change = hch.openclaw_change(config, entry)
    ref = f"{hch.PROVIDER}/{model}"
    written = base._run(
        "openclaw", [change], home, "", doc, dry_run, yes, notes, (), model
    )
    if written:
        if from_env:
            echo(
                f"OpenClaw reads the key from ${api_key_env} (a SecretRef); keep it"
                " set where OpenClaw and its Gateway start."
            )
        for found in hch.openclaw_agent_overrides(hch.openclaw_state(env), gateway):
            warning(
                f"{found} names {hch.PROVIDER} with another baseUrl, which that"
                " agent uses instead of the one written here. Remove it there."
            )
        if refusal := hch.openclaw_refusal(config, ref):
            warning(
                f"{refusal} in {config} does not allow {ref}, so OpenClaw refuses"
                f' it. Add "{hch.PROVIDER}/*" to agents.defaults.modelPolicy.allow.'
            )
        base._probe_or_say_why(gateway, "openclaw", model, token, doc)
    if check:
        _check_openclaw(entry, model, env, secrets, written)
    if not written:
        return
    echo(
        f"Start OpenClaw with: openclaw agent --local --model {ref} -m '<message>'."
        f" To make it the default: openclaw config set agents.defaults.model.primary"
        f" {ref}, then restart a running Gateway: openclaw gateway restart."
    )


def _check_openclaw(entry, model, env, secrets, written: bool) -> None:
    """Run one embedded OpenClaw turn with the provider, in a state directory of
    the check's own, so the turn joins none of your sessions and no Gateway
    takes it: its configuration holds the provider, marked as a check's, and
    a workspace in the check's directory."""
    checked = {**entry, "headers": PROBE}
    with tempfile.TemporaryDirectory(prefix="vllm-sr-check-") as state:
        config = Path(state) / "openclaw.json"

        def argv(_private: Path, work: Path) -> list[str]:
            held = {
                "models": {"providers": {hch.PROVIDER: checked}},
                "agents": {"defaults": {"workspace": str(work)}},
            }
            hc.write_private(config, json.dumps(held, indent=2))
            return hk.openclaw_argv(model)

        run_env = {
            **env,
            "OPENCLAW_STATE_DIR": state,
            "OPENCLAW_CONFIG_PATH": str(config),
        }
        base._check("openclaw", argv, run_env, secrets, written=written)


def _env_options(command):
    return base._options(command, launch_and_vsr=False, launch=True)


@click.command("antigravity")
@_env_options
def antigravity(**options):
    """Route Antigravity's (agy) model calls through the gateway.

    agy reads the gateway only from its environment: the variables go in a shell
    file to load where agy starts, or (--launch) to one session of it.
    """
    if options["context_window"]:
        raise click.UsageError(
            "agy has no setting for a gateway model's context window, so it takes"
            " no --context-window."
        )
    _connect_env(hch.AGY, **options)


@click.command("cursor")
@_env_options
def cursor(**options):
    """Route Cursor CLI's local agent (cursor-agent-local) through the gateway.

    In its authless mode Cursor's agent-cli-local calls a provider of your own
    and no Cursor service: its variables go in a shell file to load where it
    starts, or (--launch) to one session of it.
    """
    if options["context_window"]:
        raise click.UsageError(
            "Cursor CLI has no setting for a provider model's context window, so"
            " it takes no --context-window."
        )
    _connect_env(hch.CURSOR, **options)


@click.command("copilot-cli")
@_env_options
def copilot_cli(**options):
    """Route Copilot CLI's model calls through the gateway, as its BYOK provider.

    With the COPILOT_PROVIDER_* variables set, Copilot CLI uses that provider and
    no GitHub sign-in: they go in a shell file to load where copilot starts, or
    (--launch) to one session of it.
    """
    _connect_env(hch.COPILOT, **options)


def _connect_env(
    spec: hch.EnvHarness,
    router_config,
    base_url,
    serve,
    model,
    api_key_env,
    dry_run,
    undo,
    context_window,
    yes,
    check,
    launch,
    worktree,
    key_command,
    harness_args,
):
    """Write the harness's gateway variables to a shell file in its home, or
    start it once with them (--launch), and check it."""
    env = dict(os.environ)
    harness = spec.harness
    home = {
        hch.AGY: hch.agy_home,
        hch.COPILOT: hch.copilot_home,
        hch.CURSOR: hch.cursor_home,
    }[spec](env)
    where = base._check_launch(
        launch, harness_args, undo, check=check, worktree=worktree, harness=harness
    )
    if undo:
        base._undo(home, dry_run)
        return
    env, gateway, doc, token, from_env = _gateway_key(
        harness, router_config, base_url, serve, model, api_key_env, dry_run
    )
    if key_command:
        token, from_env = "", False
    else:
        base._require_key(doc, base_url, from_env, api_key_env, False)
    key = base._key(
        harness, key_command, None, env, where and where.here, check or not dry_run
    )
    key_env = api_key_env if from_env else None
    notes: list[str] = []
    if spec is hch.AGY:
        settings = hch.agy_settings(gateway, model)
    elif spec is hch.CURSOR:
        settings = hch.cursor_settings(gateway, model)
    else:
        window, notes = base._context_window(doc, model, context_window)
        settings = hch.copilot_settings(
            gateway, model, window, rc.output_limit(doc, model)
        )
    # what the harness has in its environment once the file is loaded: the key
    # itself, or (Copilot CLI) the command it runs for one
    loaded = dict(settings)
    if key_command and spec.key_command:
        loaded[spec.key_command] = key_command
    elif key or from_env:
        loaded[spec.key] = key or token
    elif spec.placeholder:
        loaded[spec.key] = hc.NO_KEY
    secrets = [token] if from_env else [key] if key else []
    # only the key this command resolves reaches the harness
    env = {k: v for k, v in env.items() if k not in (spec.key, spec.key_command)}
    if launch:
        session_id = hs.session_id()
        child = {
            **env,
            **loaded,
            spec.headers: spec.header_value({hs.SESSION_HEADER: session_id}),
        }
        base._launch(
            harness,
            [spec.binary, "--model", model, *harness_args],
            doc,
            gateway,
            model,
            key or token,
            notes,
            dry_run,
            None,
            where,
            child,
            session_id,
            [hs.SESSION_HEADER],
        )
    change = hch.env_change(home, hch.env_text(spec, settings, key_env, key_command))
    if not base._run(harness, [change], home, "", doc, dry_run, yes, notes, (), model):
        if check:
            _check_env(spec, model, env, loaded, secrets, False)
        return
    if key_command and spec.key_command:
        echo(
            f"{spec.binary} runs {key_command} for the key itself, before each request."
        )
    elif key_command:
        echo(
            f"The file runs {key_command} for the key each time it is loaded, and"
            f" {spec.binary} keeps what it printed for as long as it runs."
        )
    elif from_env:
        echo(
            f"The file reads the key from ${api_key_env} when it is loaded, so set"
            " it first."
        )
    base._probe_or_say_why(gateway, harness, model, key or token, doc)
    if check:
        _check_env(spec, model, env, loaded, secrets, True)
    path = shlex.quote(str(change.path))
    echo(
        f"{spec.binary} reads these only from the shell it starts in: run . {path}"
        " there, or add that line to your shell's startup file. Then start it with:"
        f" {spec.binary} --model {model}. Or start it once with them: vllm-sr"
        f" connect {harness} --launch."
    )


def _check_env(spec, model, env, loaded, secrets, written: bool) -> None:
    """Run the harness once with the variables the file sets (the key itself in
    place of its line), in a home of the check's own, so the session joins none
    of yours; the check's requests carry its mark."""
    with tempfile.TemporaryDirectory(prefix="vllm-sr-check-") as home:
        run_env = {**env, **loaded, spec.headers: spec.header_value(PROBE)}
        # agy and Cursor CLI keep their sessions under $HOME; Copilot CLI under
        # $COPILOT_HOME, and its key command may read $HOME
        run_env["COPILOT_HOME" if spec is hch.COPILOT else "HOME"] = home
        argv = {
            hch.AGY: hk.agy_argv,
            hch.COPILOT: hk.copilot_argv,
            hch.CURSOR: hk.cursor_argv,
        }[spec]
        base._check(spec.harness, lambda *_: argv(model), run_env, secrets, written)


@click.command("deepseek-harness")
@_env_options
@click.option(
    "--profile",
    "dsh_profile",
    default="web",
    show_default=True,
    help="The dsh profile whose patch list gets the provider and default model.",
)
def deepseek_harness(
    router_config,
    base_url,
    serve,
    model,
    api_key_env,
    dry_run,
    undo,
    context_window,
    yes,
    check,
    launch,
    worktree,
    key_command,
    harness_args,
    dsh_profile,
):
    """Route DeepSeek Harness's (dsh) model calls through the gateway.

    The provider and the profile's default model go in the profile's own patch
    list, or (--launch) in an overlay for one session of it.
    """
    env = dict(os.environ)
    harness = "deepseek-harness"
    home = hch.dsh_home(env) / "profiles" / dsh_profile
    path = home / hch.DSH_PATCH
    where = base._check_launch(
        launch, harness_args, undo, check=check, worktree=worktree, harness=harness
    )
    if undo:
        base._undo(home, dry_run)
        return
    _only_key_env(
        harness,
        key_command,
        "reads a key only from a variable (apiKeyEnv) or its own credential store",
    )
    env, gateway, doc, token, from_env = _gateway_key(
        harness, router_config, base_url, serve, model, api_key_env, dry_run
    )
    base._require_key(doc, base_url, from_env, api_key_env, False)
    window, notes = base._context_window(doc, model, context_window)
    limits = (window, rc.output_limit(doc, model))
    entries = hch.dsh_entries(gateway, model, api_key_env, *limits)
    secrets = [token] if from_env else []
    # dsh needs the variable set even when the listener takes no key
    env = env if from_env else {**env, api_key_env: hc.NO_KEY}
    if launch:
        session_id = hs.session_id()
        headers = {hs.SESSION_HEADER: session_id}
        with tempfile.TemporaryDirectory(prefix="vllm-sr-launch-") as own:
            overlay = Path(own) / "vllm-sr.patch.yml"
            launched = hch.dsh_entries(gateway, model, api_key_env, *limits, headers)
            hc.write_private(overlay, yaml.safe_dump(launched, sort_keys=False))
            base._launch(
                harness,
                ["dsh", dsh_profile, "--patch", str(overlay), *harness_args],
                doc,
                gateway,
                model,
                token,
                notes,
                dry_run,
                None,
                where,
                env,
                session_id,
                [hs.SESSION_HEADER],
            )
    if not home.is_dir():
        raise click.ClickException(
            f"dsh has not set up the profile {dsh_profile} ({home}): start it once"
            f" with dsh {dsh_profile}, or name another with --profile."
        )
    base_text = hch.dsh_base(path)
    try:
        taken = [i for i in hch.DSH_ENTRIES if i in hch.dsh_patch_ids(base_text)]
    except (ValueError, yaml.YAMLError) as exc:
        raise click.ClickException(f"{path}: {exc}. Nothing was written.") from exc
    if taken:
        raise click.ClickException(
            f"{path} has an entry of yours for {' and '.join(taken)}, and dsh"
            " takes each entry's config whole, so a second one would replace it."
            " Add the provider and model to it yourself:\n"
            + yaml.safe_dump(entries, sort_keys=False)
        )
    try:
        text = hch.dsh_patch_text(base_text, entries)
    except (ValueError, yaml.YAMLError) as exc:
        raise click.ClickException(
            f"{path}: {exc}. Nothing was written; add these entries yourself:\n"
            + yaml.safe_dump(entries, sort_keys=False)
        ) from exc
    change = hc.Change(path, "file", {"file": text})
    if not base._run(harness, [change], home, "", doc, dry_run, yes, notes, (), model):
        if check:
            _check_dsh(gateway, model, api_key_env, limits, env, secrets, False)
        return
    echo(
        f"dsh reads the key from ${api_key_env} (apiKeyEnv), so keep it set where"
        " dsh starts"
        + (
            "."
            if from_env
            else f"; this listener takes none, but dsh needs it set: export"
            f" {api_key_env}={hc.NO_KEY}."
        )
    )
    base._probe_or_say_why(gateway, harness, model, token, doc)
    if check:
        _check_dsh(gateway, model, api_key_env, limits, env, secrets, True)
    start = f"dsh {dsh_profile}"
    if not from_env:
        start = f"{api_key_env}={hc.NO_KEY} {start}"
    echo(
        f"Start it with: {start}. {model} is now that profile's default"
        " model; --undo puts back the one before."
    )


def _check_dsh(gateway, model, key_env, limits, env, secrets, written: bool) -> None:
    """Run dsh's headless profile once on the provider, from an overlay, in a
    home of the check's own, so the session joins none of yours; the check's
    requests carry its mark."""
    entries = hch.dsh_entries(gateway, model, key_env, *limits, PROBE)
    with tempfile.TemporaryDirectory(prefix="vllm-sr-check-") as own:
        overlay = Path(own) / "vllm-sr.patch.yml"
        hc.write_private(overlay, yaml.safe_dump(entries, sort_keys=False))
        run_env = {**env, "DSH_HOME": f"{own}/dsh"}
        base._check(
            "deepseek-harness",
            lambda *_: hk.dsh_argv(overlay),
            run_env,
            secrets,
            written,
        )
