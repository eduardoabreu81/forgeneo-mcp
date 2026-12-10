"""Merge Studio, through the HTTP API the extension mounts on Forge.

Merge Studio (sd-webui-merge-studio 0.8.0 or newer) adds `/merge-studio/v1`
to Forge's own server when Forge runs with `--api`. Everything that writes a
file -- a merge, a bake, a conversion, a LoRA extraction or merge, a repair --
is a background job there: the POST answers at once with a job id, and the
work runs one job at a time, never during an image generation.

This module stays a thin translation. The extension validates every request
and answers in plain words; those answers are passed through whole, because
they are what tells the agent which field to fix.
"""

from __future__ import annotations

import time
from typing import Any

PREFIX = "/merge-studio/v1"

#: Tool action -> route. The routes use hyphens; the actions use underscores
#: so they read like the other tools' actions.
RUN_ROUTES = {
    "merge": "/merge",
    "bake": "/bake",
    "quantize": "/quantize",
    "extract_lora": "/extract-lora",
    "lora_merge": "/lora-merge",
    "repair": "/repair",
}

#: Actions whose route can show its plan without writing anything.
DRY_RUN_ACTIONS = ("extract_lora", "lora_merge")

READ_ACTIONS = ("info", "models", "inspect", "components", "recipes", "recipe", "diagnose")

FINISHED = ("done", "failed", "cancelled")

#: Longest a single `job(wait=...)` call blocks. Long enough to see a LoRA job
#: through; a checkpoint merge is followed over several calls instead of one
#: that may outlast the client's own timeout.
MAX_WAIT_SECONDS = 300
POLL_SECONDS = 2.0

MISSING = (
    "Merge Studio's API is not available on this Forge. It needs the Merge Studio "
    "extension, version 0.8.0 or newer, and Forge started with --api. Update the "
    "extension and restart Forge."
)


def _failure(result) -> dict:
    """An error the agent can act on.

    A 404 whose detail is FastAPI's bare "Not Found" means the route itself
    does not exist -- the extension is missing or too old. Any other detail is
    the extension's own explanation (a checkpoint not found, a field it does
    not accept) and is passed through whole.
    """
    detail = getattr(result, "detail", None)
    if getattr(result, "status", None) == 404 and detail in (None, "Not Found"):
        return {"ok": False, "error": MISSING}
    if detail:
        return {"ok": False, "status": result.status, "error": detail if isinstance(detail, str) else str(detail)}
    return {"ok": False, "error": result.error}


def _answer(result) -> dict:
    if not result.ok:
        return _failure(result)
    value = result.value
    return {"ok": True, **value} if isinstance(value, dict) else {"ok": True, "result": value}


def _query(**values) -> str:
    from urllib.parse import urlencode

    pairs = {k: v for k, v in values.items() if v not in (None, "")}
    return "?" + urlencode(pairs) if pairs else ""


def read(client, action: str, name: str = "", kind: str = "", primary: str = "", refresh: bool = False) -> dict:
    action = (action or "info").lower().strip()
    if action == "info":
        return _answer(client.get(PREFIX + "/info"))
    if action == "models":
        return _answer(client.get(PREFIX + "/models" + _query(refresh="true" if refresh else None)))
    if action == "recipes":
        return _answer(client.get(PREFIX + "/recipes"))
    if action == "recipe":
        if not name:
            return {"ok": False, "error": "name is required: the recipe to read"}
        from urllib.parse import quote

        return _answer(client.get(PREFIX + "/recipes/" + quote(name, safe="")))
    if action == "inspect":
        if not name:
            return {"ok": False, "error": "name is required: a checkpoint, LoRA, text encoder or VAE"}
        return _answer(client.get(PREFIX + "/inspect" + _query(name=name, kind=kind or None)))
    if action == "components":
        if not primary:
            return {"ok": False, "error": "primary is required: the checkpoint the AIO is built from"}
        return _answer(client.get(PREFIX + "/components" + _query(primary=primary)))
    if action == "diagnose":
        if not name:
            return {"ok": False, "error": "name is required: the checkpoint to diagnose"}
        return _answer(client.get(PREFIX + "/diagnose" + _query(name=name)))
    return {"ok": False, "error": f"unknown action '{action}'", "choices": list(READ_ACTIONS)}


def run(client, action: str, params: dict | None, confirm: bool = False) -> dict:
    action = (action or "").lower().strip().replace("-", "_")
    route = RUN_ROUTES.get(action)
    if route is None:
        return {"ok": False, "error": f"unknown action '{action}'", "choices": sorted(RUN_ROUTES)}
    if params is not None and not isinstance(params, dict):
        return {"ok": False, "error": "params must be an object with the action's fields"}
    body = dict(params or {})

    if body.get("dry_run"):
        if action not in DRY_RUN_ACTIONS:
            return {"ok": False, "error": f"dry_run is only offered by {', '.join(DRY_RUN_ACTIONS)}"}
        return _answer(client.post(PREFIX + route, body, timeout=120.0))

    if not confirm:
        preview: dict[str, Any] = {
            "ok": True,
            "confirmed": False,
            "would_send": {"action": action, "params": body},
            "detail": (
                "nothing was started. This writes a file into the operator's model folders and can "
                "take minutes; call again with confirm=True once they asked for it"
            ),
        }
        if action in DRY_RUN_ACTIONS:
            plan = client.post(PREFIX + route, {**body, "dry_run": True}, timeout=120.0)
            preview["plan"] = plan.value.get("plan") if plan.ok and isinstance(plan.value, dict) else _failure(plan)
        return preview

    result = client.post(PREFIX + route, body, timeout=120.0)
    if not result.ok:
        return _failure(result)
    job = (result.value or {}).get("job") or {}
    return {
        "ok": True,
        "job": job,
        "next": f"follow it with merge_studio_job(job_id='{job.get('id')}', wait=60)",
    }


def job(client, action: str = "status", job_id: str = "", wait: int = 0, sleep=time.sleep) -> dict:
    action = (action or "status").lower().strip()
    if action == "list":
        return _answer(client.get(PREFIX + "/jobs"))
    if not job_id:
        return {"ok": False, "error": "job_id is required"}
    if action == "cancel":
        return _answer(client.post(PREFIX + f"/jobs/{job_id}/cancel", {}, timeout=30.0))
    if action != "status":
        return {"ok": False, "error": f"unknown action '{action}'", "choices": ["status", "list", "cancel"]}

    deadline = time.monotonic() + max(0, min(int(wait or 0), MAX_WAIT_SECONDS))
    while True:
        result = client.get(PREFIX + f"/jobs/{job_id}", timeout=30.0)
        if not result.ok:
            return _failure(result)
        state = result.value or {}
        if state.get("status") in FINISHED or time.monotonic() >= deadline:
            return {"ok": True, **state}
        sleep(POLL_SECONDS)
