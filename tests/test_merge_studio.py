"""The Merge Studio tools: a thin translation over the extension's own API.

The extension validates every request; what matters here is that its answers
reach the agent whole, that nothing is written without confirmation, and that
a Forge without the extension is told apart from a request it refused.
"""

import httpx

from forgeneo_mcp import merge_studio
from forgeneo_mcp.client import ApiResult, ForgeClient
from forgeneo_mcp.config import Config


class FakeClient:
    def __init__(self, routes=None):
        self.routes = routes or {}
        self.calls = []

    def _answer(self, method, path, payload=None):
        self.calls.append((method, path, payload))
        answer = self.routes.get((method, path))
        if callable(answer):
            answer = answer(payload)
        if answer is None:
            return ApiResult(False, error=f"HTTP 404 on {path}", status=404, detail="Not Found")
        return answer

    def get(self, path, timeout=None):
        return self._answer("GET", path)

    def post(self, path, payload, timeout=None):
        return self._answer("POST", path, payload)


P = merge_studio.PREFIX


def test_missing_extension_is_named_not_reported_as_a_404():
    result = merge_studio.read(FakeClient(), "info")
    assert result["ok"] is False
    assert "0.8.0" in result["error"] and "--api" in result["error"]


def test_the_extensions_own_refusal_is_passed_through_whole():
    detail = "Checkpoint not found for 'primary': nope.safetensors"
    client = FakeClient({("POST", P + "/merge"): ApiResult(False, error="HTTP 404", status=404, detail=detail)})
    result = merge_studio.run(client, "merge", {"primary": "nope.safetensors"}, confirm=True)
    assert result == {"ok": False, "status": 404, "error": detail}


def test_nothing_starts_without_confirm():
    client = FakeClient()
    result = merge_studio.run(client, "merge", {"primary": "a", "output_name": "x"})
    assert result["confirmed"] is False
    assert result["would_send"] == {"action": "merge", "params": {"primary": "a", "output_name": "x"}}
    assert client.calls == []


def test_unconfirmed_lora_actions_show_the_plan():
    plan = {"ok": True, "modules": 516, "refusals": []}
    client = FakeClient({("POST", P + "/lora-merge"): ApiResult(True, data={"plan": plan})})
    result = merge_studio.run(client, "lora_merge", {"loras": ["a", "b"]})
    assert result["plan"] == plan
    assert client.calls == [("POST", P + "/lora-merge", {"loras": ["a", "b"], "dry_run": True})]


def test_dry_run_only_where_the_route_offers_it():
    assert merge_studio.run(FakeClient(), "merge", {"dry_run": True})["ok"] is False


def test_confirmed_run_returns_the_job_and_how_to_follow_it():
    job = {"id": "ms-3", "status": "queued"}
    client = FakeClient({("POST", P + "/extract-lora"): ApiResult(True, data={"job": job})})
    result = merge_studio.run(client, "extract-lora", {"original": "a", "tuned": "b"}, confirm=True)
    assert result["ok"] is True and result["job"] == job
    assert "ms-3" in result["next"]


def test_unknown_action_lists_the_choices():
    result = merge_studio.run(FakeClient(), "blend", {}, confirm=True)
    assert result["ok"] is False and "merge" in result["choices"]


def test_read_actions_build_their_queries():
    client = FakeClient({
        ("GET", P + "/inspect?name=My+Model.safetensors&kind=lora"): ApiResult(True, data={"kind": "lora"}),
        ("GET", P + "/recipes/my%20recipe"): ApiResult(True, data={"settings": {}}),
        ("GET", P + "/models?refresh=true"): ApiResult(True, data={"loras": []}),
    })
    assert merge_studio.read(client, "inspect", name="My Model.safetensors", kind="lora")["kind"] == "lora"
    assert merge_studio.read(client, "recipe", name="my recipe")["ok"] is True
    assert merge_studio.read(client, "models", refresh=True)["loras"] == []
    assert merge_studio.read(client, "inspect")["ok"] is False


def test_wait_polls_until_the_job_finishes():
    states = iter(["running", "running", "done"])
    client = FakeClient({("GET", P + "/jobs/ms-1"): lambda _: ApiResult(True, data={"id": "ms-1", "status": next(states)})})
    naps = []
    result = merge_studio.job(client, job_id="ms-1", wait=60, sleep=naps.append)
    assert result["status"] == "done"
    assert len(naps) == 2


def test_status_without_wait_asks_once():
    client = FakeClient({("GET", P + "/jobs/ms-1"): ApiResult(True, data={"id": "ms-1", "status": "running"})})
    assert merge_studio.job(client, job_id="ms-1", sleep=lambda s: None)["status"] == "running"
    assert len(client.calls) == 1


def test_cancel_and_list():
    client = FakeClient({
        ("POST", P + "/jobs/ms-2/cancel"): ApiResult(True, data={"id": "ms-2", "cancel_requested": True}),
        ("GET", P + "/jobs"): ApiResult(True, data={"jobs": []}),
    })
    assert merge_studio.job(client, "cancel", job_id="ms-2")["cancel_requested"] is True
    assert merge_studio.job(client, "list")["jobs"] == []
    assert merge_studio.job(client, "cancel")["ok"] is False


def test_client_keeps_status_and_whole_detail():
    long_detail = "Unknown field(s) for merge: primay. Allowed: " + ", ".join(f"field_{i}" for i in range(60))

    def handler(request):
        if request.url.path.endswith("/missing"):
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(400, json={"detail": long_detail})

    client = ForgeClient(Config.from_env())
    client._client = httpx.Client(base_url="http://forge.test", transport=httpx.MockTransport(handler))
    refused = client.post("/merge-studio/v1/merge", {"primay": "x"})
    assert (refused.ok, refused.status, refused.detail) == (False, 400, long_detail)
    assert len(long_detail) > 200
    missing = client.get("/merge-studio/v1/missing")
    assert merge_studio._failure(missing)["error"] == merge_studio.MISSING
