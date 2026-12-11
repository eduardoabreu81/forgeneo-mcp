"""The bridge must not stall on a host name whose first address is dead.

Reproduces the setup that motivated the check: an mDNS name resolving to an
IPv6 link-local address first and to IPv4 second, with Forge listening on IPv4
only. Nothing here touches the network: the resolver and the connector are fakes.
"""

from __future__ import annotations

import socket

import httpx
import pytest

from forgeneo_mcp import client as client_module
from forgeneo_mcp.client import ForgeClient, pick_local_address, probe_local_address
from forgeneo_mcp.config import Config

V6 = (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fe80::1", 7860, 0, 0))
V4 = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.10", 7860))
V4_OTHER = (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.11", 7860))
URL = "http://forge-box:7860"


def resolver_for(*infos):
    calls = []

    def resolve(host, port, **kwargs):
        calls.append((host, port))
        return list(infos)

    resolve.calls = calls
    return resolve


def connector_where(alive: set[str]):
    tried = []

    def connect(family, sockaddr, timeout):
        tried.append(sockaddr[0])
        return sockaddr[0] in alive

    connect.tried = tried
    return connect


def test_dead_ipv6_first_pins_ipv4():
    connect = connector_where({"192.0.2.10"})
    assert pick_local_address(URL, resolver=resolver_for(V6, V4), connector=connect) == "0.0.0.0"
    assert connect.tried == ["fe80::1", "192.0.2.10"]


def test_dead_ipv4_first_pins_ipv6():
    connect = connector_where({"fe80::1"})
    assert pick_local_address(URL, resolver=resolver_for(V4, V6), connector=connect) == "::"


def test_first_address_answering_changes_nothing_and_probes_once():
    connect = connector_where({"fe80::1", "192.0.2.10"})
    assert pick_local_address(URL, resolver=resolver_for(V6, V4), connector=connect) is None
    assert connect.tried == ["fe80::1"]


def test_single_family_is_left_to_the_default():
    connect = connector_where(set())
    assert pick_local_address(URL, resolver=resolver_for(V4, V4_OTHER), connector=connect) is None
    assert connect.tried == []


def test_duplicate_entries_do_not_count_as_two_families():
    connect = connector_where(set())
    assert pick_local_address(URL, resolver=resolver_for(V4, V4), connector=connect) is None
    assert connect.tried == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:7860", "http://[::1]:7860", "http://192.0.2.10:7860"])
def test_ip_literal_skips_resolution(url):
    resolve = resolver_for(V6, V4)
    assert pick_local_address(url, resolver=resolve, connector=connector_where(set())) is None
    assert resolve.calls == []


def test_nothing_answering_is_left_for_the_request_to_report():
    connect = connector_where(set())
    assert pick_local_address(URL, resolver=resolver_for(V6, V4), connector=connect) is None


def test_resolution_failure_is_not_an_error():
    def broken(*args, **kwargs):
        raise socket.gaierror("name not known")

    assert pick_local_address("http://nowhere:7860", resolver=broken, connector=connector_where(set())) is None


def test_default_port_follows_the_scheme():
    resolve = resolver_for(V4)
    pick_local_address("https://forge-box", resolver=resolve, connector=connector_where(set()))
    pick_local_address("http://forge-box", resolver=resolve, connector=connector_where(set()))
    assert resolve.calls == [("forge-box", 443), ("forge-box", 80)]


def test_unresolved_name_and_silent_host_are_not_settled():
    def broken(*args, **kwargs):
        raise socket.gaierror("name not known")

    assert probe_local_address(URL, resolver=broken, connector=connector_where(set())) == (False, None)
    assert probe_local_address(URL, resolver=resolver_for(V6, V4), connector=connector_where(set())) == (False, None)


def test_definite_answers_are_settled():
    alive = connector_where({"192.0.2.10"})
    assert probe_local_address(URL, resolver=resolver_for(V6, V4), connector=alive) == (True, "0.0.0.0")
    assert probe_local_address(URL, resolver=resolver_for(V4), connector=alive) == (True, None)
    assert probe_local_address("http://127.0.0.1:7860") == (True, None)


def patch_probe(monkeypatch, *answers):
    calls = []
    queue = list(answers)

    def fake_probe(url, *args, **kwargs):
        calls.append(url)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(client_module, "probe_local_address", fake_probe)
    return calls


def test_client_rebuilds_its_own_transport_once(monkeypatch):
    calls = patch_probe(monkeypatch, (True, "0.0.0.0"))
    forge = ForgeClient(Config(url=URL))
    original = forge._client
    forge._ensure_address_family()
    forge._ensure_address_family()

    assert calls == [URL]
    assert forge._client is not original
    assert original.is_closed
    assert forge._client._transport._pool._local_address == "0.0.0.0"
    assert str(forge._client.base_url) == URL
    forge.close()


def test_client_keeps_the_default_when_nothing_needs_pinning(monkeypatch):
    calls = patch_probe(monkeypatch, (True, None))
    forge = ForgeClient(Config(url=URL))
    original = forge._client
    forge._ensure_address_family()
    forge._ensure_address_family()
    assert forge._client is original
    assert calls == [URL]
    forge.close()


def test_client_retries_until_the_probe_settles(monkeypatch):
    # First request: the name did not resolve yet. The default must not be
    # locked in, or every later connection pays the dead address again.
    calls = patch_probe(monkeypatch, (False, None), (True, "0.0.0.0"))
    forge = ForgeClient(Config(url=URL))
    forge._ensure_address_family()
    assert forge._client._transport._pool._local_address is None
    forge._ensure_address_family()
    forge._ensure_address_family()
    assert calls == [URL, URL]
    assert forge._client._transport._pool._local_address == "0.0.0.0"
    forge.close()


def test_a_client_swapped_in_from_outside_is_never_probed(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("probed a transport the caller provided")

    monkeypatch.setattr(client_module, "probe_local_address", must_not_run)
    forge = ForgeClient(Config(url=URL))
    forge._client = httpx.Client(
        base_url="http://forge.test",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": 1})),
    )
    assert forge.get("/sdapi/v1/progress").data == {"ok": 1}
