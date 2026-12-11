"""UI presets on both Forge Neo generations.

Before the preset registry (Haoming02/sd-webui-forge-classic#1680) a preset is
an architecture and the instance keeps per-architecture options. With it, a
preset is a name that has an architecture, the models last used under each
preset live in `forge_preset_models`, and the sampling values in presets/*.json.
The option dicts in fixtures/ were captured from a test instance of each.
"""

import json
import shutil
from pathlib import Path

from forgeneo_mcp import ui_presets
from forgeneo_mcp.client import ApiResult
from forgeneo_mcp.config import Config, _parse_path_map
from forgeneo_mcp.history import HistoryIndex
from forgeneo_mcp.presets import defaults_for
from forgeneo_mcp.profile import build_profile, switch_checkpoint

FIXTURES = Path(__file__).parent / "fixtures"
PRE = json.loads((FIXTURES / "options_pre_registry.json").read_text(encoding="utf-8"))
POST = json.loads((FIXTURES / "options_registry.json").read_text(encoding="utf-8"))
ROUTE = json.loads((FIXTURES / "preset_archs_route.json").read_text(encoding="utf-8"))

VAE = r"D:\forge\models\VAE\qwen_image_vae.safetensors"
TE = r"D:\forge\models\text_encoder\qwen_3_06b_base.safetensors"
MODULES = [
    {"model_name": "qwen_image_vae.safetensors", "filename": VAE},
    {"model_name": "qwen_3_06b_base.safetensors", "filename": TE},
]


class FakeClient:
    """Answers the routes the preset code asks for; records option writes."""

    def __init__(self, options, route=None, script_path=None, config=None):
        self._options = options
        self._route = route
        self._script_path = script_path
        self.config = config or Config()
        self.posted = None
        self.requested: list[str] = []

    def options(self):
        return ApiResult(True, data=self._options)

    def set_options(self, values):
        self.posted = values
        return ApiResult(True, data=None)

    def modules(self):
        return ApiResult(True, data=MODULES)

    def checkpoints(self):
        return ApiResult(True, data=[])

    def get(self, path, timeout=None):
        self.requested.append(path)
        if path == ui_presets.PRESET_ARCH_ROUTES[0] and self._route is not None:
            return ApiResult(True, data=self._route)
        if path == "/internal/sysinfo" and self._script_path:
            return ApiResult(True, data={"Script path": self._script_path})
        return ApiResult(False, error="HTTP 404", status=404)


def _registry(**changes):
    options = json.loads(json.dumps(POST))
    options.update(changes)
    return options


# -- telling the two apart --------------------------------------------------------


def test_registry_is_detected_from_forge_preset_models():
    assert ui_presets.uses_registry(POST) is True
    assert ui_presets.uses_registry(PRE) is False


def test_old_forge_lists_one_preset_per_architecture_without_any_request():
    client = FakeClient(PRE)
    catalog = ui_presets.load_catalog(client, PRE)
    assert catalog.registry is False
    assert catalog.archs["moss"] == "moss" and len(catalog.archs) == 13
    assert client.requested == []


# -- name <-> architecture --------------------------------------------------------


def test_old_forge_accepts_registry_names_and_archs_alike():
    catalog = ui_presets.load_catalog(FakeClient(PRE), PRE)
    assert ui_presets.resolve(catalog, "Moss-Image", PRE).arch == "moss"
    assert ui_presets.resolve(catalog, "krea", PRE) == ui_presets.PresetRef("krea", "krea", ui_presets.SOURCE_LEGACY)
    # anything else passes through untouched, as before
    assert ui_presets.resolve(catalog, "someExtensionArch", PRE).arch == "someExtensionArch"


def test_extension_route_is_the_first_source():
    client = FakeClient(POST, route=ROUTE)
    catalog = ui_presets.load_catalog(client, POST)
    assert catalog.source == "extension route /tacapi/v1/preset-archs"
    assert catalog.is_complete
    ref = ui_presets.resolve(catalog, "Ming-Image", POST)
    assert (ref.name, ref.arch) == ("Ming-Image", "ming")


def test_an_architecture_picks_the_selected_preset_when_it_has_it():
    options = _registry(forge_preset="Anima Fast")
    route = dict(ROUTE, **{"Anima Fast": "anima"})
    catalog = ui_presets.load_catalog(FakeClient(options, route=route), options)
    ref = ui_presets.resolve(catalog, "anima", options)
    assert ref.name == "Anima Fast"
    assert "selected preset" in ref.source


def test_an_architecture_otherwise_picks_its_own_preset():
    catalog = ui_presets.load_catalog(FakeClient(POST, route=ROUTE), POST)
    ref = ui_presets.resolve(catalog, "zit", POST)
    assert (ref.name, ref.arch) == ("Z-Image-Turbo", "zit")
    assert ref.source.startswith("architecture given")


def test_without_any_source_the_built_in_table_still_answers():
    catalog = ui_presets.load_catalog(FakeClient(POST), POST)
    assert catalog.archs == {}
    assert ui_presets.resolve(catalog, "FLUX.3 Image", POST).arch == "flux3"
    assert ui_presets.resolve(catalog, "flux.2-klein", POST).arch == "klein"
    assert ui_presets.resolve(catalog, "pan2", POST).name == "PAN 2"


def test_a_user_preset_is_tied_to_its_checkpoint_folder():
    options = _registry(
        forge_preset_models={"Painterly": {"checkpoint": "Anima/animeMix_v10.safetensors [0123456789]"}}
    )
    catalog = ui_presets.load_catalog(FakeClient(options), options)
    ref = ui_presets.resolve(catalog, "Painterly", options)
    assert ref.arch == "anima"
    assert ref.source.startswith("checkpoint identity")


def test_a_user_preset_name_that_mentions_one_architecture_is_a_guess():
    catalog = ui_presets.load_catalog(FakeClient(POST), POST)
    ref = ui_presets.resolve(catalog, "Anima Fast", POST)
    assert ref.arch == "anima"
    assert ref.source.startswith("guessed")
    assert ui_presets.resolve(catalog, "My Favourite", POST).arch is None


# -- preset files through FORGE_PATH_MAP ---------------------------------------------


def _presets_folder(tmp_path, overrides=None, user=None) -> Path:
    root = tmp_path / "forge"
    (root / "presets").mkdir(parents=True)
    shutil.copy(FIXTURES / "presets" / "builtin.json", root / "presets" / "builtin.json")
    if overrides is not None:
        (root / "presets" / "overrides.json").write_text(json.dumps(overrides), encoding="utf-8")
    if user is not None:
        (root / "presets" / "user.json").write_text(json.dumps(user), encoding="utf-8")
    return root


ANIMA_FAST = {
    "name": "Anima Fast", "arch": "anima", "shift": True,
    "t2i": {"sampler": "ER SDE", "scheduler": "Beta", "step": 12, "cfg": 1.5, "width": 832, "height": 1216,
            "batch_size": 1, "shift": 3.0},
    "hr": {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": 12, "cfg": 1.5,
           "width": 0, "height": 0},
    "i2i": {"sampler": "ER SDE", "scheduler": "Beta", "step": 12, "cfg": 1.5, "width": 0, "height": 0},
}


def _mapped_client(options, root: Path, route=None):
    config = Config(path_map=_parse_path_map(f"I:/forge={root.as_posix()}"))
    return FakeClient(options, route=route, script_path=r"I:\forge", config=config)


def test_preset_files_are_read_and_merged_as_forge_does(tmp_path):
    renamed = {"name": "Anima Classic", "arch": "anima", "t2i": {"step": 30}}
    root = _presets_folder(
        tmp_path,
        overrides={"anima": renamed},
        user=[ANIMA_FAST, {"name": "SDXL", "arch": "xl", "t2i": {"step": 99}}],
    )
    client = _mapped_client(POST, root)
    catalog = ui_presets.load_catalog(client, POST)

    assert catalog.source.startswith(ui_presets.SOURCE_FILES)
    assert "Anima" not in catalog.archs and catalog.archs["Anima Classic"] == "anima"
    assert catalog.archs["Anima Fast"] == "anima"
    # a user preset reusing a built-in name is dropped, as Forge drops it
    assert catalog.sampling["SDXL"]["t2i"]["step"] == 24
    assert ui_presets.resolve(catalog, "Anima Fast", POST).source.startswith(ui_presets.SOURCE_FILES)


def test_files_are_found_from_the_script_path_not_the_models_folder(tmp_path):
    # Models kept in another installation must not lead to its presets.
    root = _presets_folder(tmp_path, user=[ANIMA_FAST])
    other = tmp_path / "other-forge" / "presets"
    other.mkdir(parents=True)
    (other / "builtin.json").write_text("[]", encoding="utf-8")
    options = _registry(forge_additional_modules=[r"O:\other\models\VAE\x.safetensors"])
    config = Config(path_map=_parse_path_map(f"I:/forge={root.as_posix()};O:/other={(tmp_path / 'other-forge').as_posix()}"))
    client = FakeClient(options, script_path=r"I:\forge", config=config)
    assert Path(ui_presets.presets_dir(client, options)).resolve() == (root / "presets").resolve()


def test_no_path_map_means_no_sysinfo_request():
    client = FakeClient(POST)
    ui_presets.load_catalog(client, POST)
    assert "/internal/sysinfo" not in client.requested


def test_file_defaults_follow_the_slider_flags():
    builtin = {entry["name"]: entry for entry in json.loads((FIXTURES / "presets" / "builtin.json").read_text())}
    assert ui_presets.file_defaults(builtin["Flux.1-Dev"])["dcfg"] == 3.0
    assert ui_presets.file_defaults(builtin["Krea-2-Turbo"])["dcfg"] == 1.15
    assert "dcfg" not in ui_presets.file_defaults(builtin["SDXL"])
    zit = ui_presets.file_defaults(builtin["Z-Image-Turbo"])
    assert zit == {"step": 9, "cfg": 1.0, "sampler": "Euler", "scheduler": "Beta", "dcfg": 9.0}
    hidden = dict(ANIMA_FAST, shift=False)
    assert "dcfg" not in ui_presets.file_defaults(hidden)


# -- model memory --------------------------------------------------------------------


def test_modules_come_from_the_live_selection_or_the_preset_memory():
    options = _registry(
        forge_preset="Anima",
        forge_additional_modules=[VAE],
        forge_preset_models={"Anima": {"modules": ["stale"]}, "Krea-2-Turbo": {"modules": [TE]}},
    )
    assert ui_presets.modules_for(options, ui_presets.PresetRef("Anima", "anima", "")) == [VAE]
    assert ui_presets.modules_for(options, ui_presets.PresetRef("Krea-2-Turbo", "krea", "")) == [TE]
    assert ui_presets.modules_for(options, ui_presets.PresetRef("PAN 2", "pan2", "")) == []
    legacy = dict(PRE, forge_additional_modules_krea=[TE])
    assert ui_presets.modules_for(legacy, ui_presets.PresetRef("krea", "krea", "")) == [TE]


def test_checkpoint_titles_match_with_or_without_hash_and_folder():
    options = _registry(forge_preset_models={"FIBO 2.0": {"checkpoint": "fibo2_edit_turbo_w4a8.safetensors [f06d9cd59c]"}})
    assert ui_presets.presets_with_checkpoint(options, "Fibo2/fibo2_edit_turbo_w4a8.safetensors") == ["FIBO 2.0"]


# -- switching checkpoints on the registry Forge ---------------------------------------


def test_switch_selects_the_architectures_preset_with_its_remembered_models():
    options = _registry(
        forge_preset="Ming-Image",
        forge_preset_models={"Anima": {"modules": [VAE, TE], "dtype": "float8-e4m3fn"}},
    )
    client = FakeClient(options, route=ROUTE)
    result = switch_checkpoint(client, "Anima/animeMix_v10.safetensors")

    assert result["ok"] is True
    assert result["architecture_confidence"] == "single signal only"
    assert client.posted["forge_preset"] == "Anima"
    assert client.posted["forge_additional_modules"] == [VAE, TE]
    assert client.posted["forge_unet_storage_dtype"] == "float8-e4m3fn"
    remembered = client.posted["forge_preset_models"]["Anima"]
    assert remembered["checkpoint"] == "Anima/animeMix_v10.safetensors"
    assert remembered["modules"] == [VAE, TE]
    assert result["preset"] == "Anima" and result["architecture"] == "anima"


def test_switch_to_a_preset_that_remembers_nothing_clears_modules_like_the_ui():
    client = FakeClient(_registry(forge_preset="Ming-Image"), route=ROUTE)
    result = switch_checkpoint(client, "x.safetensors", preset="FIBO 2.0")
    assert client.posted["forge_preset"] == "FIBO 2.0"
    assert client.posted["forge_additional_modules"] == []
    assert client.posted["forge_unet_storage_dtype"] == "Automatic"
    assert any("module_check" in note for note in result["notes"])


def test_switch_within_the_same_architecture_keeps_the_selected_preset():
    options = _registry(forge_preset="Anima Fast", forge_preset_models={})
    route = dict(ROUTE, **{"Anima Fast": "anima"})
    client = FakeClient(options, route=route)
    result = switch_checkpoint(client, "Anima/other.safetensors", preset="anima")
    assert "forge_preset" not in client.posted
    assert client.posted["forge_preset_models"]["Anima Fast"]["checkpoint"] == "Anima/other.safetensors"
    assert result["preset"] == "Anima Fast"


def test_switch_names_a_user_preset_directly():
    options = _registry(forge_preset="Anima", forge_preset_models={"Anima Fast": {"modules": [VAE]}})
    client = FakeClient(options, route=dict(ROUTE, **{"Anima Fast": "anima"}))
    switch_checkpoint(client, "Anima/animeMix_v10.safetensors", preset="Anima Fast")
    assert client.posted["forge_preset"] == "Anima Fast"
    assert client.posted["forge_additional_modules"] == [VAE]


def test_switch_refuses_a_preset_the_live_list_does_not_have():
    client = FakeClient(_registry(), route=ROUTE)
    result = switch_checkpoint(client, "x.safetensors", preset="No Such Preset")
    assert result["ok"] is False
    assert client.posted is None


def test_switch_reports_conflicting_signals_without_changing_preset():
    options = _registry(
        forge_preset="Ming-Image",
        forge_preset_models={"Krea-2-Turbo": {"checkpoint": "Anima/museMix.safetensors"}},
    )
    client = FakeClient(options, route=ROUTE)
    result = switch_checkpoint(client, "Anima/museMix.safetensors")
    assert result["architecture_confidence"] == "conflicting"
    assert "forge_preset" not in client.posted


def test_switch_on_the_old_forge_translates_a_registry_name():
    options = dict(PRE, forge_additional_modules_krea=[TE])
    client = FakeClient(options)
    result = switch_checkpoint(client, "x.safetensors", preset="Krea-2-Turbo")
    assert client.posted == {
        "sd_model_checkpoint": "x.safetensors",
        "forge_preset": "krea",
        "forge_additional_modules": [TE],
    }
    assert result["preset"] == "krea"


# -- sampling defaults ------------------------------------------------------------------


def test_defaults_table_is_keyed_by_forge_version():
    assert defaults_for("xl").cfg == 5.0
    assert defaults_for("xl", legacy=True).cfg == 4.5
    assert defaults_for("krea").scheduler == "Beta"
    assert defaults_for("krea", legacy=True).shift == -1.15


def test_profile_reads_the_preset_file_on_the_registry_forge(tmp_path):
    root = _presets_folder(tmp_path, user=[ANIMA_FAST])
    options = _registry(forge_preset="Anima Fast", forge_additional_modules=[VAE, TE])
    client = _mapped_client(options, root, route=dict(ROUTE, **{"Anima Fast": "anima"}))
    profile = build_profile(client, HistoryIndex(None))

    assert profile.preset == "Anima Fast" and profile.architecture == "anima"
    assert (profile.steps, profile.cfg, profile.shift) == (12.0, 1.5, 3.0)
    assert (profile.width, profile.height) == (832, 1216)
    assert profile.parameter_source.startswith("preset file defaults for 'Anima Fast' (anima)")
    assert profile.module_health["healthy"] is True


def test_profile_falls_back_to_the_table_without_files():
    options = _registry(forge_preset="Z-Image-Turbo")
    profile = build_profile(FakeClient(options, route=ROUTE), HistoryIndex(None))
    assert profile.architecture == "zit"
    assert (profile.sampler, profile.steps, profile.shift) == ("Euler", 9.0, 9.0)
    assert profile.parameter_source.startswith("preset table defaults for 'Z-Image-Turbo' (zit)")


def test_profile_on_the_old_forge_still_reads_the_instance_options():
    options = dict(PRE, forge_preset="krea")
    profile = build_profile(FakeClient(options), HistoryIndex(None))
    assert profile.architecture == "krea"
    assert (profile.sampler, profile.scheduler, profile.shift) == ("Euler", "Simple", 1.15)
    assert profile.parameter_source == "instance defaults for 'krea' (no history for this checkpoint)"


# -- tools ------------------------------------------------------------------------------


def _server_with(monkeypatch, client):
    from forgeneo_mcp import server

    monkeypatch.setattr(server, "_client", client)
    return server


def test_module_check_takes_a_name_or_an_architecture_on_the_registry_forge(monkeypatch):
    options = _registry(
        forge_preset="Ming-Image",
        forge_preset_models={"Anima": {"modules": [VAE, TE]}},
    )
    server = _server_with(monkeypatch, FakeClient(options, route=ROUTE))
    for asked in ("Anima", "anima"):
        report = server.module_check(asked)
        assert report["ok"] is True and report["architecture"] == "anima"
        assert report["preset"] == "Anima"
        assert report["missing"] == []  # what the Anima preset remembers
    unknown = server.module_check("No Such Preset")
    assert unknown["ok"] is False and "no UI preset" in unknown["error"]


def test_module_check_on_the_old_forge_is_unchanged_and_takes_names_too(monkeypatch):
    options = dict(PRE, forge_preset="anima", forge_additional_modules_anima=[VAE, TE])
    server = _server_with(monkeypatch, FakeClient(options))
    by_arch = server.module_check("")
    by_name = server.module_check("Anima")
    assert by_arch == by_name
    assert by_arch["architecture"] == "anima" and by_arch["missing"] == []
    assert "preset" not in by_arch  # same payload as before the registry


def test_prompt_dialect_reports_architecture_and_preset(monkeypatch):
    options = _registry(forge_preset="Z-Image-Turbo")
    server = _server_with(monkeypatch, FakeClient(options, route=ROUTE))
    monkeypatch.setattr(server, "_ensure_output_dir", lambda: None)
    monkeypatch.setattr(server._loras, "all", list)
    answer = server.prompt_dialect()
    assert answer["architecture"] == "zit" and answer["preset"] == "Z-Image-Turbo"
    assert answer["dialect"] == "natural"


def test_without_sysinfo_the_models_folder_leads_to_the_presets(tmp_path):
    root = _presets_folder(tmp_path, user=[ANIMA_FAST])
    options = _registry(forge_additional_modules=[r"I:\forge\models\VAE\qwen_image_vae.safetensors"])
    config = Config(path_map=_parse_path_map(f"I:/forge={root.as_posix()}"))
    client = FakeClient(options, config=config)
    assert Path(ui_presets.presets_dir(client, options)).resolve() == (root / "presets").resolve()
