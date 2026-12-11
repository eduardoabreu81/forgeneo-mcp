<div align="center">
  <img src=".github/banner.png" alt="Forge Neo MCP — connect AI agents to Forge Neo through MCP"/>
</div>

# 🌉 Forge Neo MCP

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![MCP](https://img.shields.io/badge/MCP-stdio-orange)](https://modelcontextprotocol.io)
[![Python](https://img.shields.io/badge/Python-3.10%2B-yellow)](https://www.python.org/)
[![Version](https://img.shields.io/badge/Version-0.3.0-brightgreen)](https://github.com/eduardoabreu81/forgeneo-mcp)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **MCP server for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** · Generate images on your own GPU, from any AI agent that speaks MCP

</div>

Ask Claude — or any MCP-capable agent — for an image, and it generates on your local Forge Neo. It reads which checkpoint is loaded, works out the sampling parameters and prompt style that model expects, writes the prompt, and hands you back the file.

You never have to dictate steps, CFG or sampler unless you want to. Those come from your own setup: your instance's settings, your past generations, your checkpoint's metadata. Where something cannot be determined, it asks instead of guessing.

> [!IMPORTANT]
> Forge Neo must run with `--api`. Nothing is installed into your Forge folder — no extension, no custom node. The bridge talks to the REST API that Forge already exposes.

---

## 📋 Table of Contents

- [Requirements](#-requirements)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [First run](#-first-run)
- [UI presets and architectures](#-ui-presets-and-architectures)
- [Using it](#-using-it)
- [Tools](#-tools)
- [Troubleshooting](#-troubleshooting)
- [What it does for you](#-what-it-does-for-you)
- [Roadmap](#-roadmap)
- [Credits](#-credits)

---

## ✅ Requirements

| | |
|---|---|
| **Forge Neo** | running with `--api` |
| **Python** | 3.10 or newer, on the machine running the agent |
| **An MCP client** | Claude Code, Claude Desktop, Cursor, or anything else that speaks MCP |
| **[Merge Studio](https://github.com/eduardoabreu81/sd-webui-merge-studio)** 0.8.0+ | optional, only for the merge tools |

Only if Forge runs on a different machine: network access to it, and a file share if you want results as file paths rather than base64.

---

## 📦 Installation

### 1 · Turn on the API in Forge Neo

Edit your `webui-user.bat` (Windows) or `webui-user.sh` (Linux) and add `--api`:

```bat
set COMMANDLINE_ARGS=--api
```

Keep whatever flags you already had — just append `--api`. Restart Forge.

> **Check it worked:** open `http://127.0.0.1:7860/docs`. If you see `/sdapi/v1/...` endpoints listed, the API is on.

### 2 · Install the bridge

```bash
pip install git+https://github.com/eduardoabreu81/forgeneo-mcp
```

### 3 · Register it with your agent

**Claude Code**

```bash
claude mcp add forgeneo -e FORGE_URL=http://127.0.0.1:7860 -- forgeneo-mcp
```

**Claude Desktop, Cursor, or any client with an `mcp.json`**

```json
{
  "mcpServers": {
    "forgeneo": {
      "command": "forgeneo-mcp",
      "env": { "FORGE_URL": "http://127.0.0.1:7860" }
    }
  }
}
```

Restart your client — MCP servers load at startup, so the tools appear in a new session.

---

## ⚙️ Configuration

Everything is optional except `FORGE_URL`, and even that only if Forge is not at `127.0.0.1:7860`.

| Variable | What it does | Default |
|---|---|---|
| `FORGE_URL` | Where Forge is | `http://127.0.0.1:7860` |
| `FORGE_AUTH` | `user:password`, if you started Forge with `--api-auth` | none |
| `FORGE_PATH_MAP` | Translates Forge's paths into ones your machine can reach | none |
| `FORGE_OUTPUT_DIR` | Your output folder, if it cannot be found automatically | auto |
| `FORGE_TIMEOUT` | Seconds to wait on a request | `600` |
| `FORGE_HISTORY_LIMIT` | How many recent images to read when learning your settings | `600` |
| `FORGE_CIVITAI_LOOKUP` | `1` allows identifying a checkpoint by hash online | off |
| `FORGENEO_CACHE_DIR` | Where your confirmed answers are remembered | `~/.forgeneo-mcp` |

### Everything on one machine

Nothing else to do — the defaults cover it.

### Forge on another machine

Start Forge with `--listen --api`, then point the bridge at it and map its paths:

```bash
claude mcp add forgeneo \
  -e FORGE_URL=http://gpu-box:7860 \
  -e FORGE_PATH_MAP='D:/forge-neo=//gpu-box/share/forge-neo' \
  -- forgeneo-mcp
```

`FORGE_PATH_MAP` reads as **what Forge calls it** = **what you call it**. Forge reports paths like `D:\forge-neo\output\...`; if you reach that same folder as `\\gpu-box\share\forge-neo\output\...`, that mapping lets the bridge hand you file paths instead of megabytes of base64. On a Forge Neo with named UI presets it also lets the bridge read your presets (`presets/*.json`) — see [UI presets and architectures](#-ui-presets-and-architectures).

Without it everything still works — you just get base64.

> [!NOTE]
> `--listen` exposes the API to your network with no password. If that matters where you are, add `--api-auth user:password` to Forge and set `FORGE_AUTH` to match.

---

## 🚀 First run

Open a new session and ask your agent to check the connection. It calls `capabilities` and reports what it found:

```
reachable    true
counts       checkpoints · loras · samplers · schedulers · modules
filesystem   file paths        (or: base64 — no readable output dir)
history      how many past generations it could read
```

Three things worth a glance:

- **`filesystem: base64`** — `FORGE_PATH_MAP` is missing or wrong. Not fatal, but results will bloat your conversation.
- **`history: 0`** — it cannot learn from your past work. Usually the output folder is unreachable, or Forge is saving no metadata (see [Troubleshooting](#-troubleshooting)).
- **`loras: 0`** with LoRAs installed — Forge's own LoRA list is empty; refresh it in the UI.

It also lists your UI presets under `presets`: each preset with its architecture, which one is selected, and where that mapping came from.

---

## 🧩 UI presets and architectures

Forge Neo changed what a "preset" is, and the bridge works with both versions:

| | Older Forge Neo | Forge Neo with named presets |
|---|---|---|
| **UI Preset** | the architecture itself: `zit`, `anima` | a name: `Z-Image-Turbo`, `Anima`, or your own `Anima Fast` |
| **Several per architecture** | no | yes |
| **Sampling defaults** | Settings, one page per architecture | `presets/*.json`, edited in the Preset Editor |
| **Models remembered per preset** | per-architecture settings | `forge_preset_models` |

The bridge tells them apart by itself. Two words matter in what it reports:

- **architecture** — the model family: which VAE and text encoders it needs, how it is prompted, its defaults
- **preset** — Forge's UI preset, as the dropdown shows it

Wherever a tool takes a `preset`, you can give either: `anima` or `Anima`, `zit` or `Z-Image-Turbo`, or the name of one of your own presets. It works on both versions; on the older one a preset name stands for its architecture.

Forge's API does not say which architecture a preset name belongs to, so the bridge works it out and tells you how:

1. **An extension that publishes the list** — [TagComplete Neo](https://github.com/eduardoabreu81/sd-webui-tagcomplete-neo) or [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo), if installed. Exact, and includes your own presets.
2. **Your preset files**, read through `FORGE_PATH_MAP`. Exact for Forge's presets and yours, and the only way to get your edited sampling values.
3. **Forge's own preset names** and those of the model extensions, which the bridge knows.
4. **The checkpoint**: the folder it sits in (`Anima/…`, `Z-Image/…`).

Without 1 or 2, Forge's own presets still resolve; one of your own needs its name to mention the architecture, or a checkpoint in a telling folder — or just pass the architecture instead.

When `models` loads a checkpoint of another architecture on the named-preset Forge, it switches to a preset of that architecture — the one selected if it fits, else the one that last used this checkpoint, else the architecture's own — and brings that preset's remembered VAE, text encoder and low-bit setting with it, as the UI does. A preset that remembers none gets none selected, also as the UI does: run a module check before generating. The checkpoint is remembered under the preset, so selecting that preset in the UI later brings it back.

---

## 💬 Using it

Just ask. The agent handles the rest.

> **"a cover image for a post about winter hiking"**
>
> It checks what is loaded, sees whether that model wants prose or tags, writes the prompt accordingly, and generates.

> **"same thing but in the style I use for thumbnails"**
>
> It searches your LoRAs, finds the one you mean, picks up its trigger word and the weight you normally use, and writes it into the prompt — visibly, so you can read what was sent.

> **"switch to my portrait model"**
>
> It loads that checkpoint. If it belongs to a different architecture, the matching VAE and text encoder come with it.

Other things worth asking directly:

- *"what model is loaded and how should I prompt it?"* — the profile, in plain terms
- *"which of my LoRAs work with this checkpoint?"* — filtered to compatible ones
- *"is my flux setup complete?"* — checks the VAE and text encoders
- *"stop"* — interrupts a running generation

With the [Merge Studio](https://github.com/eduardoabreu81/sd-webui-merge-studio) extension installed, it can also merge for you:

> **"merge my two portrait models with multiplier 0.3, save it as portrait-mix"**
>
> It checks both checkpoints, tells you what it is about to write, and starts the merge once you agree. Then it follows the job and tells you where the file was saved.

- *"bake my detail LoRA into this checkpoint at 0.6"*
- *"run my saved recipe again with multiplier 0.4"*
- *"extract a LoRA from this finetune"* — it shows the plan before anything is written

---

## 🛠️ Tools

Your agent picks these on its own; the list is here so you know what it can do.

| Tool | Purpose |
|---|---|
| `capabilities` | What this instance offers and what the bridge could read |
| `model_profile` | The loaded checkpoint: parameters, prompt style, module health |
| `prompt_dialect` | How this model expects to be prompted, with its quality tags |
| `loras` | Search your LoRAs by name, tag, trigger word or description |
| `lora_info` | Everything about one LoRA, with a ready prompt fragment |
| `models` | List, load or refresh checkpoints; loading switches the UI preset and modules when the architecture changes |
| `module_check` | Whether the VAE and text encoders of a preset (name or architecture) suit its architecture |
| `module_download` | Where a missing module comes from — fetches only if you approve |
| `generate` | Generate from a written prompt, txt2img or img2img |
| `progress` | Check, interrupt or skip the running job |
| `merge_studio` | Merge Studio: modes and options, models, inspection, AIO components, saved recipes |
| `merge_studio_run` | Start a merge, bake, conversion, LoRA extraction, LoRA merge or repair — only once you agree |
| `merge_studio_job` | Follow, list or stop Merge Studio jobs |

---

## 🔧 Troubleshooting

**It says it cannot reach Forge**
Confirm Forge is running with `--api` and that `http://127.0.0.1:7860/docs` lists `/sdapi/v1/` endpoints. If Forge is on another machine it also needs `--listen`, and a firewall may be in the way.

**Every call stalls for many seconds when Forge is reached by name**
Home networks often resolve a machine name (`gpu-box`, `gpu-box.local`) to an IPv6 address first, while Forge's `--listen` only answers on IPv4. A firewall that drops the IPv6 attempt makes each new connection wait for the operating system's connect timeout. The bridge checks this on its first request and sticks to the address family that answers, so it should cost about a second once. If calls still stall, point `FORGE_URL` at the IP address instead of the name.

**Results come back as base64 and flood the conversation**
`FORGE_PATH_MAP` is missing or does not match. Compare the path Forge reports — visible in any generation's info — with the path you use to reach the same folder.

**It does not know my usual settings**
It learns from your past images, which needs Forge to save generation parameters. In *Settings → Saving images*, keep **"Save text information about generation parameters as chunks to png files"** enabled, or turn on the `.txt` sidecar. With neither, your outputs carry no parameters and it falls back to architecture defaults.

**It keeps asking which lineage my SDXL checkpoint is**
Pony, Illustrious, Animagine and stock SDXL are indistinguishable from the file — same tensors, same preset, different prompt vocabulary. Answer once; it is remembered per file and never asked again.

**Images look wrong after switching architecture**
Ask for a module check. Forge remembers the last VAE and text encoder selected under each preset, so loading a checkpoint while another preset was active can leave the wrong ones attached — and a preset that has never had any remembers none. The check names what is missing and whether the right file is already installed.

**It cannot tell which architecture my own preset is**
On a Forge Neo with named presets, the API does not say. Install an extension that publishes the list, or set `FORGE_PATH_MAP` so the bridge can read `presets/*.json` (see [UI presets and architectures](#-ui-presets-and-architectures)), or pass the architecture (`anima`) instead of the preset name.

**The merge tools say Merge Studio's API is not available**
They need the [Merge Studio](https://github.com/eduardoabreu81/sd-webui-merge-studio) extension, version 0.8.0 or newer, installed in Forge, and Forge restarted with `--api`. Update it from Forge's *Extensions* tab, then restart.

**A download was refused for lack of space**
Deliberate — it checks free space before starting rather than failing several gigabytes in. Free some room, or pick a lighter build such as `fp8_scaled` instead of `bf16`.

---

## 🎯 What it does for you

- **Sampling parameters that fit the model.** Taken from your own past generations where available, and from your instance's presets otherwise — a table in this repo only fills the gaps.
- **The right prompt vocabulary.** Quality tags where they help, none where they hurt: adding `masterpiece, best quality` to a model trained on captions dilutes the prompt rather than improving it.
- **Your LoRAs, searchable.** By name, tag, trigger word or description, with the weights you actually use. Nothing is added to a prompt without showing you.
- **Honest uncertainty.** Where the evidence runs out it says so and asks. No silent guesses.
- **Module sanity checks.** Notices when a preset has picked up the wrong VAE or text encoder, and points at the official download for anything missing.
- **Merges on request.** With Merge Studio installed: merges, LoRA baking, conversions and LoRA extraction, run one at a time and never during a generation. Nothing is written until you agree, and an existing file is never replaced.

Notes on how each answer is derived live in the source, next to the code that derives it.

---

## 🗺️ Roadmap

- **Model extensions** — the module, defaults and dialect tables cover Forge's own architectures only, not MOSS-Image, Qwen-Image 2.1 or the model extensions (FLUX 3, MiniMax H3, PAN 2, LTX Video...). The plan: each extension ships a small manifest (architecture, preset name, required files with download links, sampling defaults, prompt style) that the server reads, so a new extension works here without a change to this code.
- **Video (Wan)** — Forge generates video through frame counts in multiples of `4n+1` and encodes with ffmpeg, but the API discards the resulting path. Collecting from disk is already how images come back, so this is mostly plumbing.
- **EXIF metadata** — JPEG and WebP store parameters in EXIF when the `.txt` sidecar is off; that combination currently yields no history.
- **Authentication** — `FORGE_AUTH` is implemented but has not been exercised against a live `--api-auth` instance.

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02 — the WebUI this bridges to, and the [Download Models](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models) wiki behind the module reference
- **Model authors** who publish real prompting guidance on their cards — the dialect table is built from those, not from guesswork
- **[Model Context Protocol](https://modelcontextprotocol.io)** — the protocol and Python SDK
- **[CivitAI](https://civitai.com)** — public by-hash endpoint used by the optional lookup

---

## 📜 License

MIT — see [LICENSE](LICENSE)

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/forgeneo-mcp/issues)** • **[Request Feature](https://github.com/eduardoabreu81/forgeneo-mcp/issues)** • **[Discussions](https://github.com/eduardoabreu81/forgeneo-mcp/discussions)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
