"""MCP server exposing Forge Neo to an agent.

Design rule: the tools are faithful, not clever. `generate` sends exactly the
prompt it is given and never injects a LoRA on its own — discovery lives in
`loras`, and the decision to use one belongs to the agent that called it.
"""

from __future__ import annotations

import logging
import os
from typing import Any

# httpx logs one INFO line per request. Over stdio that lands in the client's
# MCP log as noise, one entry per API call, so keep it to real problems.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

try:  # SDK 2.x renamed FastMCP to MCPServer; both expose the same decorators
    from mcp.server import MCPServer as _ServerClass
except ImportError:  # pragma: no cover - depends on installed SDK
    from mcp.server.fastmcp import FastMCP as _ServerClass

from . import dialects, downloads, fetcher, identity, modules, ui_presets
from . import merge_studio as merge_studio_api
from .capabilities import probe
from .client import ForgeClient
from .config import Config
from .generate import build_payload, encode_init_image, resolve_output_dir, run_generation
from .history import HistoryIndex
from .loras import LoraIndex
from .profile import (
    _checkpoint_identity,
    _module_health,
    build_profile,
    resolve_dialect,
    switch_checkpoint,
)

mcp = _ServerClass("forgeneo")

_config = Config.from_env()
_client = ForgeClient(_config)
_history = HistoryIndex(_config.output_dir, limit=_config.history_limit)
_loras = LoraIndex(_client, _history)
_output_dir: str | None = None
_output_resolved = False


def _ensure_output_dir() -> str | None:
    """Resolve the output directory once, lazily, from the live instance."""
    global _output_dir, _output_resolved
    if _output_resolved:
        return _output_dir
    _output_resolved = True
    options = _client.options()
    if options.ok:
        _output_dir = resolve_output_dir(_client, options.value or {})
        if _output_dir and not _history.available:
            _history.set_output_dir(_output_dir)
    return _output_dir


@mcp.tool()
def capabilities() -> dict:
    """Report what this Forge instance offers: routes, counts, which metadata
    sources are available, and its UI presets (`presets`: each preset name with
    its architecture, and where that mapping came from). Call this first in a
    session."""
    return probe(_client, _history, _loras, _ensure_output_dir()).as_dict()


@mcp.tool()
def model_profile() -> dict:
    """Describe the currently loaded checkpoint: the UI preset (`preset`, as Forge
    names it) and its `architecture` (the model family, with how it was
    determined), whether it behaves as a turbo/distilled model, the sampling parameters that actually
    worked before, the expected prompt dialect, and whether its VAE and text
    encoder modules exist. Call before writing a prompt for an unfamiliar model."""
    _ensure_output_dir()
    result = build_profile(_client, _history)
    if isinstance(result, str):
        return {"ok": False, "error": result}
    return {"ok": True, **result.as_dict()}


@mcp.tool()
def prompt_dialect(confirm: str = "") -> dict:
    """How the loaded checkpoint expects to be prompted, with its quality tags.

    Returns the dialect (pony / illustrious / animagine / anima / sd15 /
    sdxl_base / natural), the quality prefix and negative baseline it needs, and
    where that conclusion came from. Quality tags are not decoration: an
    Illustrious prompt without them degrades, and a Flux prompt with them
    degrades too.

    When the dialect comes back unknown — `xl` covers Pony, Illustrious and
    stock SDXL, which share tensors and preset — ask the operator, then call
    again with `confirm` set to their answer. It is cached by file hash and
    never asked again."""
    _ensure_output_dir()
    options = _client.options()
    if not options.ok:
        return {"ok": False, "error": options.error}

    data = options.value or {}
    checkpoint = data.get("sd_model_checkpoint")
    ref, _ = ui_presets.active(_client, data)
    preset = ref.arch

    if confirm:
        key = confirm.strip().lower()
        if key not in dialects.BY_KEY:
            return {
                "ok": False,
                "error": f"unknown dialect '{confirm}'",
                "choices": sorted(dialects.BY_KEY),
            }
        sha, _ = _checkpoint_identity(_client, checkpoint)
        stored = identity.remember(sha or (checkpoint or ""), key)
        return {
            "ok": True,
            "confirmed": key,
            "cached": stored,
            **dialects.BY_KEY[key].as_dict(),
        }

    resolution = resolve_dialect(_client, _history, checkpoint, preset, _loras.all())
    return {
        "ok": True,
        "checkpoint": checkpoint,
        "architecture": preset,
        "preset": data.get("forge_preset"),
        **resolution.as_dict(),
    }


@mcp.tool()
def loras(query: str = "", base_model: str = "", kind: str = "", limit: int = 20, verbose: bool = False) -> dict:
    """Search available LoRAs by name, title, tags, trigger words or description.

    Only call this when the request actually calls for one (a named style,
    character, or concept) — most generations need no LoRA at all. `kind` can be
    "content" or "accelerator"; accelerators change the sampling regime rather
    than the image, so adopting one means adjusting steps and CFG together."""
    _ensure_output_dir()
    limit = max(1, min(int(limit), 50))
    matches = _loras.search(query=query, base_model=base_model or None, kind=kind or None, limit=limit)
    return {
        "ok": _loras.error is None,
        "error": _loras.error,
        "query": query,
        "returned": len(matches),
        "summary": _loras.summary(),
        "results": [entry.as_dict(verbose=verbose) for entry in matches],
    }


@mcp.tool()
def lora_info(name: str) -> dict:
    """Full detail for one LoRA, including description, tags, past usage and a
    ready-to-paste prompt fragment with its trigger words."""
    _ensure_output_dir()
    entry = _loras.get(name)
    if not entry:
        return {"ok": False, "error": f"no LoRA named '{name}'"}
    return {"ok": True, **entry.as_dict(verbose=True)}


@mcp.tool()
def models(action: str = "list", name: str = "", preset: str = "", query: str = "", limit: int = 30) -> dict:
    """List or load checkpoints. action: "list" | "load" | "refresh".

    Loading swaps the model for the whole instance, including any human using
    the web UI at the same time, and takes several seconds — only do it when the
    operator asked for that model. When the target belongs to a different
    architecture, its UI preset, VAE and text encoder are switched with it, since
    Forge would otherwise load it against whatever modules are selected now. The
    architecture is inferred from two signals and only acted on when they agree;
    pass `preset` to state it outright, as an architecture ("anima") or a UI
    preset name ("Anima", or one of the operator's own such as "Anima Fast") -
    both work on every Forge Neo version."""
    action = action.lower().strip()
    if action == "refresh":
        result = _client.post("/sdapi/v1/refresh-checkpoints", {})
        return {"ok": result.ok, "error": result.error}

    if action == "load":
        if not name:
            return {"ok": False, "error": "name is required to load a checkpoint"}
        return switch_checkpoint(_client, name, preset or None)

    if action != "list":
        return {"ok": False, "error": f"unknown action '{action}'"}

    result = _client.checkpoints()
    if not result.ok:
        return {"ok": False, "error": result.error}

    entries = result.value or []
    needle = query.lower().strip()
    filtered = [
        {"title": item.get("title"), "model_name": item.get("model_name")}
        for item in entries
        if not needle or needle in str(item.get("title", "")).lower()
    ]
    return {
        "ok": True,
        "total": len(entries),
        "returned": len(filtered[:limit]),
        "results": filtered[: max(1, min(int(limit), 100))],
    }


@mcp.tool()
def module_check(preset: str = "") -> dict:
    """Check the VAE and text encoders loaded for an architecture against what
    it actually needs, and list installed files that could fill any gap.

    `preset` is an architecture ("anima") or a UI preset name ("Anima", a user's
    "Anima Fast"); it defaults to the active preset. For the active preset the
    modules checked are the ones loaded now; for another, the ones Forge
    remembers for it. Worth calling after switching architecture or
    when output looks wrong for no obvious reason: Forge records the last
    selection made under a preset, so loading a checkpoint while another preset
    was active can leave the wrong modules attached. Where the reference does
    not state a VAE, it says so instead of guessing — a wrong VAE degrades
    output without raising an error."""
    options = _client.options()
    if not options.ok:
        return {"ok": False, "error": options.error}

    data = options.value or {}
    ref, arch, unresolved = _preset_architecture(data, preset)
    if unresolved:
        return unresolved
    selected = ui_presets.modules_for(data, ref)

    listing = _client.modules()
    if not listing.ok:
        return {"ok": False, "error": listing.error}

    report = modules.audit(arch, list(selected), list(listing.value or []))
    extra = _preset_fields(data, ref)
    if not report.get("known"):
        return {
            "ok": True,
            "architecture": arch,
            **extra,
            "known": False,
            "detail": "no module requirements recorded for this architecture",
            "currently_selected": [str(name).replace(chr(92), "/").split("/")[-1] for name in selected],
        }
    return {"ok": True, **report, **extra}


def _preset_architecture(data: dict, preset: str) -> tuple[ui_presets.PresetRef, str, dict | None]:
    """The preset a tool was asked about (or the selected one) and its architecture.

    Returns an error payload as the third item when a registry Forge's preset
    cannot be tied to any architecture. On an older Forge the preset is the
    architecture, so this is the old `(preset or forge_preset).strip()`, with
    registry-style names ("Moss-Image") translated to theirs.
    """
    ref, catalog = ui_presets.resolve_preset(_client, data, (preset or "").strip() or None)
    if not catalog.registry:
        arch = ref.arch or (preset or data.get("forge_preset") or "").strip()
        return ref, arch, None
    if not ref.name:
        return ref, "", None
    if not ref.arch:
        if catalog.is_complete:
            why = f"this instance has no UI preset called '{ref.name}'"
        else:
            why = (
                f"cannot tell which architecture the preset '{ref.name}' belongs to. Pass the "
                "architecture instead (e.g. 'anima'), or set FORGE_PATH_MAP so the preset files "
                "can be read"
            )
        return ref, "", {
            "ok": False,
            "preset": ref.name,
            "error": why,
            "known_presets": dict(catalog.archs) or dict(ui_presets.KNOWN_PRESET_ARCHS),
        }
    return ref, ref.arch, None


def _preset_fields(data: dict, ref: ui_presets.PresetRef) -> dict:
    """The preset name and how its architecture was found, for a registry Forge."""
    if not ui_presets.uses_registry(data):
        return {}
    return {"preset": ref.name, "architecture_source": ref.source}



@mcp.tool()
def module_download(preset: str = "", label: str = "", confirm: bool = False) -> dict:
    """Find, and optionally fetch, a VAE or text encoder the architecture needs.

    Called with no arguments it lists what the active preset is missing and
    where each file comes from, downloading nothing. `preset` picks another
    one: an architecture ("zit") or a UI preset name ("Z-Image-Turbo"). Downloading requires both a
    `label` naming one entry and `confirm=True`, and the operator has to agree
    first: these are multi-gigabyte files written into their models folder,
    often across a network share.

    Links come from the Forge Classic wiki's Download Models page. Where several
    builds exist — bf16, fp8_scaled, gguf — they are all offered, because which
    to take depends on the operator's hardware, not on a default worth hiding."""
    options = _client.options()
    if not options.ok:
        return {"ok": False, "error": options.error}

    data = options.value or {}
    ref, arch, unresolved = _preset_architecture(data, preset)
    if unresolved:
        return unresolved
    available = downloads.for_architecture(arch)
    if not available:
        return {"ok": True, "architecture": arch, "available": [], "detail": "no catalogue entry"}

    root = _forge_models_root(data)

    if not label:
        selected = ui_presets.modules_for(data, ref) if ui_presets.uses_registry(data) else None
        health = _module_health(_client, data, arch, selected)
        gaps = []
        for problem in health.get("problems", []):
            gaps.append(problem)
        return {
            "ok": True,
            "architecture": arch,
            **_preset_fields(data, ref),
            "current_state": "healthy" if health.get("healthy") else "incomplete",
            "problems": gaps,
            "available": [entry.as_dict() for entry in available],
            "forge_root": root,
            "how_to_download": (
                "ask the operator which build they want, then call again with that label and "
                "confirm=True"
            ),
        }

    chosen = next((entry for entry in available if entry.label.lower() == label.strip().lower()), None)
    if chosen is None:
        return {
            "ok": False,
            "error": f"no entry called '{label}' for {arch}",
            "choices": [entry.label for entry in available],
        }

    if not root:
        return {
            "ok": False,
            "error": (
                "cannot locate the Forge models folder from here. Set FORGE_PATH_MAP, or download "
                f"{chosen.direct_url} into {chosen.target_folder} manually"
            ),
        }

    if chosen.is_directory:
        return {
            "ok": True,
            "fetchable": False,
            "entry": chosen.as_dict(),
            "detail": (
                "this entry links a folder of builds rather than one file, so it cannot be "
                "fetched automatically. Open the page, choose the build that suits the hardware, "
                f"and save it into {chosen.target_folder}"
            ),
        }

    folder = os.path.join(root, *chosen.target_folder.split("/"))
    intent = fetcher.plan(chosen.direct_url, folder, chosen.filename)

    if not confirm:
        return {
            "ok": True,
            "would_download": chosen.as_dict(),
            "plan": intent.as_dict(),
            "confirmed": False,
            "detail": "nothing was downloaded; pass confirm=True once the operator agrees",
        }

    result = fetcher.fetch(chosen.direct_url, folder, chosen.filename)
    return {"architecture": arch, "label": chosen.label, **result}


def _forge_models_root(options: dict) -> str | None:
    """The locally reachable Forge root, derived from a module path.

    Returns the installation root, not the models folder: catalogue entries
    carry their own "models/VAE" style target, so returning the models folder
    here produced models/models/VAE.
    """
    lists = [
        value
        for key, value in options.items()
        if key.startswith("forge_additional_modules") and isinstance(value, list)
    ]
    # A registry Forge remembers each preset's modules in one dict instead.
    for record in (options.get(ui_presets.REGISTRY_OPTION) or {}).values():
        if isinstance(record, dict) and isinstance(record.get("modules"), list):
            lists.append(record["modules"])
    for value in lists:
        for item in value:
            normalised = str(item).replace(chr(92), "/")
            marker = normalised.lower().find("/models/")
            if marker == -1:
                continue
            local = _client.config.localise(normalised[:marker])
            if local and os.path.isdir(local):
                return local
    return None


@mcp.tool()
def generate(
    prompt: str,
    negative_prompt: str = "",
    steps: int | None = None,
    cfg_scale: float | None = None,
    sampler_name: str = "",
    scheduler: str = "",
    shift: float | None = None,
    width: int = 0,
    height: int = 0,
    seed: int = -1,
    batch_size: int = 1,
    init_image: str = "",
    denoising_strength: float = 0.7,
    use_profile_defaults: bool = True,
) -> dict:
    """Generate an image from an already-written prompt.

    The prompt is sent verbatim: include any `<lora:name:weight>` yourself. With
    use_profile_defaults on, missing sampling parameters are filled from what the
    loaded model actually used before, so leave them unset unless you mean to
    override. That includes `shift` (Forge's distilled_cfg_scale) and the
    dimensions: leaving them at 0 takes the architecture's own values instead of
    a generic default. Returns file paths when the output folder is readable.

    Pass `init_image` (a local file path) to run img2img instead, where
    `denoising_strength` controls how far the result may drift from it: around
    0.3 keeps the composition, 0.75 reinterprets it freely. Edit-style and video
    models expect values close to 1.0."""
    if not prompt.strip():
        return {"ok": False, "error": "prompt is empty"}

    mode = "img2img" if init_image else "txt2img"
    extra: dict[str, Any] = {}
    if init_image:
        encoded, error = encode_init_image(init_image)
        if error:
            return {"ok": False, "error": error}
        extra["init_images"] = [encoded]
        extra["denoising_strength"] = max(0.0, min(float(denoising_strength), 1.0))

    resolved: dict[str, Any] = {
        "steps": steps,
        "cfg_scale": cfg_scale,
        "sampler_name": sampler_name or None,
        "scheduler": scheduler or None,
        "distilled_cfg_scale": shift,
        "width": width or None,
        "height": height or None,
    }
    applied_from_profile: list[str] = []

    if use_profile_defaults and any(value is None for value in resolved.values()):
        _ensure_output_dir()
        profile = build_profile(_client, _history)
        if not isinstance(profile, str):
            for key, value in (
                ("steps", int(profile.steps) if profile.steps is not None else None),
                ("cfg_scale", profile.cfg),
                ("sampler_name", profile.sampler),
                ("scheduler", profile.scheduler),
                ("distilled_cfg_scale", profile.shift),
                ("width", profile.width),
                ("height", profile.height),
            ):
                if resolved[key] is None and value is not None:
                    resolved[key] = value
                    applied_from_profile.append(key)

    payload = build_payload(
        prompt=prompt,
        negative_prompt=negative_prompt,
        steps=resolved["steps"],
        cfg_scale=resolved["cfg_scale"],
        sampler_name=resolved["sampler_name"],
        scheduler=resolved["scheduler"],
        distilled_cfg_scale=resolved["distilled_cfg_scale"],
        width=resolved["width"] or 1024,
        height=resolved["height"] or 1024,
        seed=seed,
        batch_size=max(1, int(batch_size)),
        extra=extra or None,
    )

    _ensure_output_dir()
    options = _client.options()
    output_dir = resolve_output_dir(_client, options.value or {}, mode=mode) if options.ok else None
    result = run_generation(_client, payload, output_dir, mode=mode)
    response = result.as_dict()
    response["mode"] = mode
    if applied_from_profile:
        response["defaults_applied"] = applied_from_profile
    return response


@mcp.tool()
def merge_studio(action: str = "info", name: str = "", kind: str = "", primary: str = "", refresh: bool = False) -> dict:
    """Read from the Merge Studio extension: what it can do and what it would work on.

    action:
    - "info": merge modes, every option's key and label, and the fields each
      `merge_studio_run` action accepts. Read it before building a request.
    - "models": checkpoints, LoRAs, VAEs and modules by the names Merge Studio
      takes (`refresh=True` rescans the folders).
    - "inspect" + `name`: what the Inspector shows for a checkpoint, LoRA, text
      encoder or VAE: architecture, components, merge lineage, baked LoRAs.
      `kind` ("checkpoint", "lora", "module") narrows the search.
    - "components" + `primary`: for an AIO (save_mode "full"), the text encoder
      and VAE slots this checkpoint needs and which installed files fit each.
    - "recipes", or "recipe" + `name`: saved merge recipes.
    - "diagnose" + `name`: the Quant Format Doctor's check of a checkpoint.

    Needs Merge Studio 0.8.0+ in Forge and Forge running with --api."""
    return merge_studio_api.read(_client, action, name=name, kind=kind, primary=primary, refresh=refresh)


@mcp.tool()
def merge_studio_run(action: str, params: dict | None = None, confirm: bool = False) -> dict:
    """Start a Merge Studio job: "merge", "bake", "quantize", "extract_lora",
    "lora_merge" or "repair".

    `params` holds the action's fields, as listed by merge_studio("info") --
    for a merge, e.g. {"primary": "...", "secondary": "...", "mode":
    "weighted_sum", "multiplier": 0.3, "output_name": "my-mix"}, or
    {"recipe": "saved-name", "output_name": "..."} to run a saved recipe with
    any field overridden. Options take a key or the label the page shows.
    Unknown fields are refused, and an existing file is never replaced unless
    params has "overwrite": true.

    Every action writes a file into the operator's model folders and can take
    minutes, so only start one they asked for. Without `confirm=True` nothing
    starts: you get back what would be sent, and for extract_lora and
    lora_merge the plan (what would be extracted or merged, refusals,
    warnings). `params={"dry_run": true}` asks for that plan alone.

    With confirm the job is queued and its id returned at once; follow it with
    merge_studio_job. Jobs run one at a time and wait for any image generation
    in progress."""
    return merge_studio_api.run(_client, action, params, confirm=confirm)


@mcp.tool()
def merge_studio_job(job_id: str = "", action: str = "status", wait: int = 0) -> dict:
    """Follow or stop Merge Studio jobs. action: "status" | "list" | "cancel".

    "status" returns the job's state (queued, running, done, failed,
    cancelled), progress from 0 to 1, the current step, and once finished the
    result -- where the file was saved, its size, what was merged -- or the
    error. `wait` (seconds, up to 300) keeps checking until the job finishes or
    the time runs out; a checkpoint merge usually needs several calls.

    "cancel" stops a job: a queued one never runs, a running one stops at its
    next layer and saves nothing. A repair cannot be stopped, and neither can a
    merge that has started writing its file."""
    return merge_studio_api.job(_client, action, job_id=job_id, wait=wait)


@mcp.tool()
def progress(action: str = "status") -> dict:
    """Check or stop the current generation. action: "status" | "interrupt" | "skip"."""
    action = action.lower().strip()
    if action == "interrupt":
        result = _client.interrupt()
        return {"ok": result.ok, "error": result.error}
    if action == "skip":
        result = _client.skip()
        return {"ok": result.ok, "error": result.error}

    result = _client.progress()
    if not result.ok:
        return {"ok": False, "error": result.error}
    data = result.value or {}
    state = data.get("state") or {}
    return {
        "ok": True,
        "progress": round(float(data.get("progress") or 0.0), 3),
        "eta_seconds": round(float(data.get("eta_relative") or 0.0), 1),
        "job": state.get("job"),
        "step": state.get("sampling_step"),
        "total_steps": state.get("sampling_steps"),
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
