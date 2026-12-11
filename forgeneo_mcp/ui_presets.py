"""Forge Neo's UI presets: preset names, architectures, and what each remembers.

Two generations of Forge Neo are in use, and they mean different things by a
"preset":

- Before the preset registry (Haoming02/sd-webui-forge-classic#1680), a preset
  *is* an architecture. `forge_preset` holds "zit" or "anima", and the instance
  keeps per-architecture options: `{arch}_t2i_step` and friends for sampling,
  `forge_checkpoint_{arch}` / `forge_additional_modules_{arch}` /
  `forge_unet_storage_dtype_{arch}` for the models last used under it.
- With the registry, a preset is a named entry ("Z-Image-Turbo", or a user's own
  "Anima Fast") that *has* an architecture, and several can share one.
  `forge_preset` holds the name. The per-architecture options are gone; the
  models last used under each preset live in `forge_preset_models`, and the
  sampling values in presets/*.json on the Forge machine. The API never says
  which architecture a name belongs to, so it is worked out here, from the most
  trustworthy source available, and the source is reported.

`forge_preset_models` is registered with a default, so it is always in
/sdapi/v1/options on a registry Forge and never on an older one: that is how
the two are told apart.
"""

from __future__ import annotations

import json
import os
import re
import time
import weakref
from dataclasses import dataclass, field
from typing import Any

REGISTRY_OPTION = "forge_preset_models"

#: Forge's presets/builtin.json: preset name -> architecture.
BUILTIN_PRESET_ARCHS: dict[str, str] = {
    "SD1": "sd",
    "SDXL": "xl",
    "Flux.1-Dev": "flux",
    "Flux.2-Klein": "klein",
    "Qwen-Image Turbo": "qwen",
    "Qwen-Image-2.1": "qwen21",
    "Lumina-Image-2.0": "lumina",
    "Z-Image-Turbo": "zit",
    "Wan 2.2 Distill": "wan",
    "Anima": "anima",
    "PiD": "pid",
    "Krea-2-Turbo": "krea",
    "Moss-Image": "moss",
}

#: Presets the maintainer's model extensions register (register_arch).
EXTENSION_PRESET_ARCHS: dict[str, str] = {
    "FLUX.3 Image": "flux3",
    "Iris 3B": "iris",
    "Iris-Z": "iris_z",
    "FIBO 2.0": "fibo2",
    "P-JiT 21K": "pjit",
    "SenseNova-U1.6": "sensenova",
    "Ideogram": "ideogram",
    "Ming-Image": "ming",
    "Ming-Image Layer": "ming-layer",
    "Idol": "idol",
    "MiniMax H3": "h3",
    "P-H3-Image": "ph3",
    "MiniMax-H3-Image": "h3i",
    "LTX Video": "ltx",
    "PAN 2": "pan2",
}

KNOWN_PRESET_ARCHS: dict[str, str] = {**BUILTIN_PRESET_ARCHS, **EXTENSION_PRESET_ARCHS}
KNOWN_ARCHS: frozenset[str] = frozenset(KNOWN_PRESET_ARCHS.values())

#: Optional GET routes of the maintainer's UI extensions that serve the live
#: {preset name: arch} map (main_entry.ALL_PRESETS). Both answer {} on an older
#: Forge. Never required.
PRESET_ARCH_ROUTES = ("/tacapi/v1/preset-archs", "/regional-boxes/v1/preset-archs")

#: Folder names that mean an architecture without spelling it.
FOLDER_ALIASES = {"z-image": "zit", "zimage": "zit", "krea 2": "krea", "flux.2": "klein"}

SOURCE_ROUTE = "extension route"
SOURCE_FILES = "preset files"
SOURCE_TABLE = "built-in table of known preset names"
SOURCE_LEGACY = "per-architecture presets (this Forge's preset is its architecture)"

CATALOG_TTL = 60.0
ROUTE_TIMEOUT = 10.0
SYSINFO_TIMEOUT = 30.0

_HASH_SUFFIX = re.compile(r"\s*\[[0-9a-fA-F]{6,}\]\s*$")


def uses_registry(options: dict) -> bool:
    """Whether this Forge has the preset registry (named presets)."""
    return REGISTRY_OPTION in (options or {})


@dataclass(frozen=True)
class PresetRef:
    """A UI preset as Forge names it, and the architecture behind it.

    On a Forge without the registry both are the same string. `arch` is None
    when nothing could tell which architecture a name belongs to.
    """

    name: str | None
    arch: str | None
    source: str

    def label(self) -> str:
        if self.name and self.arch and self.name != self.arch:
            return f"'{self.name}' ({self.arch})"
        return f"'{self.name or self.arch}'"

    def as_dict(self) -> dict:
        return {"preset": self.name, "architecture": self.arch, "architecture_source": self.source}


@dataclass(frozen=True)
class PresetCatalog:
    """Every preset this instance is known to have, with its architecture."""

    registry: bool
    archs: dict[str, str] = field(default_factory=dict)  # name -> arch, in Forge's order
    source: str = SOURCE_TABLE
    # name -> the preset's JSON entry (t2i / hr / i2i ...), when presets/*.json
    # could be read through FORGE_PATH_MAP.
    sampling: dict[str, dict] = field(default_factory=dict)
    files_dir: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def is_complete(self) -> bool:
        """Whether `archs` lists every preset: only the live map an extension
        route serves does. The files miss extension presets."""
        return self.registry and self.source.startswith(SOURCE_ROUTE)

    def all_archs(self) -> set[str]:
        return set(self.archs.values()) | set(KNOWN_ARCHS)

    def as_dict(self) -> dict:
        payload: dict[str, Any] = {
            "system": "named presets (registry)" if self.registry else "one preset per architecture",
            "source": self.source,
            "count": len(self.archs),
            "presets": dict(self.archs),
        }
        if self.registry:
            payload["preset_files"] = self.files_dir or "not reachable (set FORGE_PATH_MAP to read them)"
        if self.notes:
            payload["notes"] = list(self.notes)
        return payload


# -- catalogue ----------------------------------------------------------------

_catalog_cache: weakref.WeakKeyDictionary[Any, tuple[float, PresetCatalog]] = weakref.WeakKeyDictionary()
_script_path_cache: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()


def _cache_get(cache, client):
    try:
        return cache.get(client)
    except TypeError:  # not weak-referenceable
        return None


def _cache_set(cache, client, value) -> None:
    try:
        cache[client] = value
    except TypeError:
        pass


def load_catalog(client: Any, options: dict, refresh: bool = False) -> PresetCatalog:
    """The presets of this instance, from the most authoritative source at hand.

    Registry Forge: an extension route serving the live map, else presets/*.json
    read through FORGE_PATH_MAP, else nothing beyond the built-in table (which
    `resolve` falls back to anyway). The preset files are read even when a
    route answered, since only they carry each preset's sampling values.
    Older Forge: one preset per architecture, read off the option names.
    """
    options = options or {}
    if not uses_registry(options):
        archs = legacy_archs(options)
        return PresetCatalog(False, {arch: arch for arch in archs}, SOURCE_LEGACY)

    cached = _cache_get(_catalog_cache, client)
    if cached and not refresh and time.monotonic() - cached[0] < CATALOG_TTL:
        return cached[1]

    notes: list[str] = []
    archs: dict[str, str] = {}
    source = SOURCE_TABLE

    getter = getattr(client, "get", None)
    if callable(getter):
        for route in PRESET_ARCH_ROUTES:
            result = getter(route, timeout=ROUTE_TIMEOUT)
            value = result.value if getattr(result, "ok", False) else None
            if isinstance(value, dict) and value and all(
                isinstance(k, str) and isinstance(v, str) for k, v in value.items()
            ):
                archs = dict(value)
                source = f"{SOURCE_ROUTE} {route}"
                break

    files_dir = presets_dir(client, options)
    sampling: dict[str, dict] = {}
    if files_dir:
        sampling, file_notes = read_preset_files(files_dir)
        notes.extend(file_notes)
        if not archs and sampling:
            archs = {name: str(entry.get("arch", "")) for name, entry in sampling.items()}
            source = f"{SOURCE_FILES} ({files_dir})"

    catalog = PresetCatalog(True, archs, source, sampling, files_dir, tuple(notes))
    _cache_set(_catalog_cache, client, (time.monotonic(), catalog))
    return catalog


def legacy_archs(options: dict) -> list[str]:
    """The architectures an older Forge keeps options for."""
    found: list[str] = []
    for key in options:
        if key.startswith("forge_checkpoint_"):
            arch = key[len("forge_checkpoint_"):]
            if arch and arch not in found:
                found.append(arch)
    return found


def presets_dir(client: Any, options: dict) -> str | None:
    """Forge's presets folder, reachable from here, or None.

    Forge keeps it at <script path>/presets. The script path comes from
    /internal/sysinfo (a few seconds, so asked once per session). The models
    folder's parent is used only when that route gives nothing, because models
    are often kept in another installation entirely, whose presets would be the
    wrong ones.
    """
    config = getattr(client, "config", None)
    if config is None or not getattr(config, "path_map", None):
        return None

    script = _cache_get(_script_path_cache, client)
    if script is None:  # a failed lookup is cached as "" and not repeated
        script = _script_path(client) or ""
        _cache_set(_script_path_cache, client, script)
    # A known script path is the answer even when it is not mapped: guessing
    # from the models folder then could only find someone else's presets.
    candidates = [script] if script else _roots_from_modules(options)

    for remote_root in candidates:
        local = config.localise(str(remote_root).rstrip("/\\") + "/presets")
        if local and os.path.isfile(os.path.join(local, "builtin.json")):
            return local
    return None


def _script_path(client: Any) -> str | None:
    getter = getattr(client, "get", None)
    if not callable(getter):
        return None
    result = getter("/internal/sysinfo", timeout=SYSINFO_TIMEOUT)
    value = result.value if getattr(result, "ok", False) else None
    if isinstance(value, dict):
        path = value.get("Script path")
        if isinstance(path, str) and path:
            return path
    return None


def _roots_from_modules(options: dict) -> list[str]:
    paths: list[str] = []
    for key, value in options.items():
        if key.startswith("forge_additional_modules") and isinstance(value, list):
            paths.extend(str(item) for item in value)
    for record in (options.get(REGISTRY_OPTION) or {}).values():
        if isinstance(record, dict) and isinstance(record.get("modules"), list):
            paths.extend(str(item) for item in record["modules"])
    roots: list[str] = []
    for raw in paths:
        normalised = raw.replace("\\", "/")
        marker = normalised.lower().find("/models/")
        if marker != -1 and normalised[:marker] not in roots:
            roots.append(normalised[:marker])
    return roots


def read_preset_files(folder: str) -> tuple[dict[str, dict], list[str]]:
    """Presets from builtin.json, overrides.json and user.json, merged as Forge does.

    Built-ins in order, each replaced by its override when overrides.json has
    one for that architecture (an override may also rename it), then user
    presets. A user preset reusing a built-in name is dropped, as Forge drops
    it. Extension presets are registered at runtime and appear here only when
    the user edited one (user.json).
    """
    notes: list[str] = []

    def load(name: str, default):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            return default
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError) as exc:
            notes.append(f"could not read {name}: {exc}")
            return default

    builtin = load("builtin.json", [])
    overrides = load("overrides.json", {})
    user = load("user.json", [])
    if isinstance(user, dict):
        user = [user]
    if not isinstance(builtin, list):
        builtin = []
    if not isinstance(overrides, dict):
        overrides = {}
    if not isinstance(user, list):
        user = []

    merged: dict[str, dict] = {}
    builtin_names: set[str] = set()

    def add(entry, allow_replace: bool = False) -> None:
        if not isinstance(entry, dict):
            return
        name = str(entry.get("name", "")).strip()
        arch = str(entry.get("arch", "")).strip()
        if not name or not arch:
            return
        if name in merged and not allow_replace:
            return
        merged[name] = {**entry, "name": name, "arch": arch}

    for entry in builtin:
        if not isinstance(entry, dict):
            continue
        override = overrides.get(entry.get("arch"))
        chosen = override if isinstance(override, dict) else entry
        add(chosen)
        builtin_names.add(str(chosen.get("name", "")).strip())

    for entry in user:
        name = str(entry.get("name", "")).strip() if isinstance(entry, dict) else ""
        add(entry, allow_replace=name in EXTENSION_PRESET_ARCHS and name not in builtin_names)

    return merged, notes


# -- resolution -----------------------------------------------------------------


def resolve(catalog: PresetCatalog, value: str | None, options: dict) -> PresetRef:
    """Turn what a caller (or Forge) calls a preset into a name and an architecture.

    Accepts an architecture ("moss") or a preset name ("Moss-Image", a user's
    "Anima Fast") on either Forge.
    """
    options = options or {}
    raw = (value or "").strip()
    if not raw:
        return PresetRef(None, None, "no preset")

    if not catalog.registry:
        # The preset is the architecture. A registry-style name is translated
        # so callers can use the same words on both Forge versions.
        if raw in catalog.archs or raw in KNOWN_ARCHS or raw.lower() not in _lower_names():
            return PresetRef(raw, raw, SOURCE_LEGACY)
        arch = _lower_names()[raw.lower()][1]
        return PresetRef(arch, arch, f"{SOURCE_TABLE} ('{raw}' is the {arch} preset)")

    # 1. A name, spelled as this instance or Forge's own table spells it.
    if catalog.archs.get(raw):
        return PresetRef(raw, catalog.archs[raw], catalog.source)
    if isinstance(catalog.sampling.get(raw), dict) and catalog.sampling[raw].get("arch"):
        # In the files but not (yet) in the live list: saved since the last UI reload.
        return PresetRef(raw, str(catalog.sampling[raw]["arch"]), f"{SOURCE_FILES} ({catalog.files_dir})")
    if raw in KNOWN_PRESET_ARCHS:
        return PresetRef(raw, KNOWN_PRESET_ARCHS[raw], SOURCE_TABLE)

    # 2. An architecture: pick the preset that stands for it.
    archs = catalog.all_archs()
    arch = raw if raw in archs else next((a for a in archs if a.lower() == raw.lower()), None)
    if arch:
        name, why = preset_name_for_arch(catalog, arch, options)
        return PresetRef(name, arch, f"architecture given; {why}")

    # 3. A name in another case.
    for name, candidate in catalog.archs.items():
        if name.lower() == raw.lower() and candidate:
            return PresetRef(name, candidate, catalog.source)
    known = _lower_names().get(raw.lower())
    if known:
        return PresetRef(known[0], known[1], SOURCE_TABLE)

    # 4. An unknown name (a user preset): what its checkpoint says.
    checkpoint = recorded_checkpoint(options, raw)
    if checkpoint:
        arch = arch_from_folder(checkpoint, catalog)
        if arch:
            return PresetRef(raw, arch, f"checkpoint identity ('{checkpoint}' sits in a {arch} folder)")

    # 5. Last resort: the name itself mentions exactly one known preset or arch.
    guess = _arch_from_name(raw, catalog)
    if guess:
        return PresetRef(raw, guess[0], f"guessed from the preset name (it mentions '{guess[1]}')")

    return PresetRef(raw, None, "unknown")


def _lower_names() -> dict[str, tuple[str, str]]:
    return {name.lower(): (name, arch) for name, arch in KNOWN_PRESET_ARCHS.items()}


def preset_name_for_arch(catalog: PresetCatalog, arch: str, options: dict) -> tuple[str | None, str]:
    """The preset to use for an architecture: the selected one if it has it,
    else the architecture's own (built-in or extension) preset."""
    current = (options or {}).get("forge_preset")
    if current and _arch_of_name(catalog, current) == arch:
        return current, f"the selected preset '{current}' has it"
    defaults = [name for name, known in KNOWN_PRESET_ARCHS.items() if known == arch]
    for name in defaults:
        if name in catalog.archs:
            return name, f"'{name}' is its default preset"
    for name, candidate in catalog.archs.items():
        if candidate == arch:
            return name, f"'{name}' is the first preset with it"
    if defaults:
        return defaults[0], f"'{defaults[0]}' is its default preset"
    return None, "no preset with this architecture is known"


def _arch_of_name(catalog: PresetCatalog, name: str) -> str | None:
    if name in catalog.archs:
        return catalog.archs[name] or None
    return KNOWN_PRESET_ARCHS.get(name)


def _arch_from_name(name: str, catalog: PresetCatalog) -> tuple[str, str] | None:
    lowered = name.lower()
    words = set(re.split(r"[^a-z0-9.]+", lowered))
    hits: dict[str, str] = {}
    for preset_name, arch in {**KNOWN_PRESET_ARCHS, **catalog.archs}.items():
        if arch and len(preset_name) >= 3 and preset_name.lower() in lowered:
            hits.setdefault(arch, preset_name)
    for arch in catalog.all_archs():
        if len(arch) >= 3 and arch.lower() in words:
            hits.setdefault(arch, arch)
    if len(hits) == 1:
        arch, matched = next(iter(hits.items()))
        return arch, matched
    return None


def active(client: Any, options: dict) -> tuple[PresetRef, PresetCatalog]:
    """The selected preset and the catalogue it was resolved against."""
    catalog = load_catalog(client, options)
    return resolve(catalog, (options or {}).get("forge_preset"), options), catalog


def resolve_preset(client: Any, options: dict, value: str | None = None) -> tuple[PresetRef, PresetCatalog]:
    """`value` resolved, or the selected preset when it is empty."""
    catalog = load_catalog(client, options)
    return resolve(catalog, value or (options or {}).get("forge_preset"), options), catalog


# -- per-preset model memory -------------------------------------------------------


def checkpoint_key(value: str | None) -> str:
    """A checkpoint title reduced to its file name: no folder, no " [hash]"."""
    base = os.path.basename(str(value or "").replace("\\", "/")).strip()
    return _HASH_SUFFIX.sub("", base).strip().lower()


def recorded_checkpoint(options: dict, name: str) -> str | None:
    """The checkpoint last used under a preset (registry Forge)."""
    record = (options.get(REGISTRY_OPTION) or {}).get(name)
    if isinstance(record, dict) and record.get("checkpoint"):
        return str(record["checkpoint"])
    if name == options.get("forge_preset") and options.get("sd_model_checkpoint"):
        return str(options["sd_model_checkpoint"])
    return None


def presets_with_checkpoint(options: dict, checkpoint: str) -> list[str]:
    """Registry Forge: the presets that last had this checkpoint selected."""
    target = checkpoint_key(checkpoint)
    if not target:
        return []
    found = []
    for name, record in (options.get(REGISTRY_OPTION) or {}).items():
        if isinstance(record, dict) and checkpoint_key(record.get("checkpoint")) == target:
            found.append(name)
    return found


def modules_for(options: dict, ref: PresetRef) -> list:
    """The VAE / text encoders Forge has for a preset.

    Older Forge: `forge_additional_modules_{arch}`. Registry Forge: for the
    selected preset, `forge_additional_modules`, which is what generation
    actually loads; for another preset, what `forge_preset_models` remembers.
    """
    options = options or {}
    if not uses_registry(options):
        return list(options.get(f"forge_additional_modules_{ref.arch}") or [])
    if ref.name and ref.name == options.get("forge_preset"):
        return list(options.get("forge_additional_modules") or [])
    record = (options.get(REGISTRY_OPTION) or {}).get(ref.name or "")
    if isinstance(record, dict):
        return list(record.get("modules") or [])
    return []


def arch_from_folder(checkpoint: str, catalog: PresetCatalog) -> str | None:
    """An architecture suggested by the folder a checkpoint sits in: a folder
    named after an architecture, one of its preset names, or a known alias."""
    parts = [part.strip().lower() for part in str(checkpoint or "").replace("\\", "/").split("/")[:-1]]
    lookup: dict[str, str] = {arch.lower(): arch for arch in catalog.all_archs()}
    for name, arch in {**KNOWN_PRESET_ARCHS, **catalog.archs}.items():
        if arch:
            lookup.setdefault(name.lower(), arch)
    for part in reversed(parts):
        candidate = FOLDER_ALIASES.get(part, part)
        if candidate in lookup:
            return lookup[candidate]
    return None


# -- sampling defaults ---------------------------------------------------------------


def file_defaults(entry: dict | None, mode: str = "t2i") -> dict:
    """A preset's sampling values from its JSON entry, in the keys
    `profile.instance_defaults` uses.

    Shift / distilled CFG is kept only where the preset shows the slider: Flux
    reads `dcfg` behind its `distill` flag, the rest `shift` behind `shift`.
    A hidden value is either ignored by the engine or set by it.
    """
    if not isinstance(entry, dict):
        return {}
    block = entry.get(mode)
    if not isinstance(block, dict):
        return {}
    found: dict = {}
    for field_name in ("step", "cfg", "sampler", "scheduler", "width", "height"):
        value = block.get(field_name)
        if value in (None, "", 0, 0.0):
            continue
        found[field_name] = value
    if entry.get("arch") == "flux":
        if entry.get("distill") and block.get("dcfg") not in (None, 0, 0.0):
            found["dcfg"] = block["dcfg"]
    elif entry.get("shift") and block.get("shift") not in (None, 0, 0.0):
        found["dcfg"] = block["shift"]
    return found
