from __future__ import annotations

import httpx
import pytest

from assembly_rag.api import (
    BASE_URL,
    MEMBER_BILLS,
    ApiError,
    AssemblyClient,
    KeyRequired,
    parse_response,
)
from assembly_rag.config import Settings


def _ok(service: str, rows: list[dict], total: int | None = None) -> dict:
    return {
        service: [
            {
                "head": [
                    {"list_total_count": total if total is not None else len(rows)},
                    {"RESULT": {"CODE": "INFO-000", "MESSAGE": "정상 처리되었습니다."}},
                ]
            },
            {"row": rows},
        ]
    }


def _client(handler, key: str = "") -> AssemblyClient:
    http = httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handler))
    s = Settings(api_key=key, calls_per_second=0, daily_call_budget=100)
    return AssemblyClient(s, http=http, sleep=lambda _: None)


def test_parse_response_variants():
    assert parse_response("X", _ok("X", [{"a": 1}])) == (1, [{"a": 1}])
    assert parse_response("X", {"RESULT": {"CODE": "INFO-200", "MESSAGE": "없음"}}) == (0, [])
    with pytest.raises(ApiError, match="ERROR-290"):
        parse_response("X", {"RESULT": {"CODE": "ERROR-290", "MESSAGE": "인증키"}})


def test_keyless_sends_no_key_and_lists_are_refused():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.params)
        return httpx.Response(200, json=_ok(MEMBER_BILLS, [{"BILL_NO": "2200100"}]))

    c = _client(handler)
    assert c.member_bill("2200100") == {"BILL_NO": "2200100"}
    assert "KEY" not in seen[0]
    with pytest.raises(KeyRequired):
        list(c.iter_member_bills())


def test_key_is_sent_but_never_in_errors():
    secret = "SECRET-KEY-123"

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.params["KEY"] == secret
        return httpx.Response(404, text="not found")

    c = _client(handler, key=secret)
    with pytest.raises(ApiError) as e:
        c.summary("1")
    assert secret not in str(e.value)
    assert secret not in repr(c.settings)


def test_pagination_stops_at_total():
    pages = []

    def handler(req: httpx.Request) -> httpx.Response:
        p = int(req.url.params["pIndex"])
        pages.append(p)
        rows = [{"BILL_NO": str(p * 10 + i)} for i in range(2 if p < 3 else 1)]
        return httpx.Response(200, json=_ok(MEMBER_BILLS, rows, total=5))

    c = _client(handler, key="k")
    got = list(c.iter_member_bills(page_size=2, log=lambda _: None))
    assert len(got) == 5 and pages == [1, 2, 3]


def test_retries_on_server_error():
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, json=_ok("BPMBILLSUMMARY", [{"BILL_NO": "7", "SUMMARY": "s"}]))

    assert _client(handler).summary("7")["SUMMARY"] == "s"
    assert calls["n"] == 3


def test_truncated_listing_is_an_error():
    def handler(req: httpx.Request) -> httpx.Response:
        if int(req.url.params["pIndex"]) == 1:
            return httpx.Response(200, json=_ok(MEMBER_BILLS, [{"BILL_NO": "1"}] * 2, total=5))
        return httpx.Response(200, json={"RESULT": {"CODE": "INFO-200", "MESSAGE": "없음"}})

    c = _client(handler, key="k")
    with pytest.raises(ApiError, match="5건 중 2건"):
        list(c.iter_member_bills(page_size=2, log=lambda _: None))
