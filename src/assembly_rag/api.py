"""열린국회정보 Open API 클라이언트.

명세 출처: 각 서비스의 「오픈 API 명세서」(open.assembly.go.kr, 2026-10-28 내려받아 확인).

- 국회의원 발의법률안 ``nzmimeepazxkubdpn``: AGE(필수), BILL_NO·PROC_RESULT 등(선택)
  → BILL_ID, BILL_NO, BILL_NAME, COMMITTEE, PROPOSE_DT, PROC_RESULT, PROPOSER, 소관위·법사위·본회의
  처리 일자와 결과(COMMITTEE_DT, CMT_PRESENT_DT, CMT_PROC_DT, CMT_PROC_RESULT_CD, LAW_SUBMIT_DT,
  LAW_PRESENT_DT, LAW_PROC_DT, LAW_PROC_RESULT_CD, PROC_DT)
- 법률안 제안이유 및 주요내용 ``BPMBILLSUMMARY``: BILL_NO(필수) → BILL_NO, BILL_NAME, BILL_ID, SUMMARY, AGE
- 공통: KEY, Type(json), pIndex, pSize(최대 1,000). 일별 트래픽 200,000건(키 기준).

키 없이 부르면 샘플 모드로 동작한다(2026-10-28 실제 호출로 확인). 명세서 문구대로 pIndex는 1 고정,
pSize는 5 고정이라 목록을 넘겨 받을 수 없고, BILL_NO 같은 조건으로 좁힌 조회만 쓸 수 있다.
curl 기본 User-Agent는 400을 받으므로 User-Agent를 명시한다.

키는 쿼리 문자열로 나가므로 요청 URL을 로그·예외 메시지에 남기지 않는다.
httpx의 INFO 로그가 URL을 찍기 때문에 모듈을 불러오는 시점에 경고 이상으로 올린다.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx

from assembly_rag.config import Settings

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

BASE_URL = "https://open.assembly.go.kr/portal/openapi"
USER_AGENT = "assembly-rag-ci/0.1 (+https://github.com/parksungyun0411/assembly-rag-ci)"
MEMBER_BILLS = "nzmimeepazxkubdpn"
BILL_SUMMARY = "BPMBILLSUMMARY"
OK_CODE = "INFO-000"
NO_DATA_CODE = "INFO-200"
KEYLESS_PAGE_SIZE = 5
MAX_PAGE_SIZE = 1000


class ApiError(RuntimeError):
    pass


class BudgetExhausted(RuntimeError):
    """하루 호출 상한 도달. 다음 날 같은 명령으로 이어 받는다."""


class KeyRequired(RuntimeError):
    """샘플 모드로는 할 수 없는 조회(목록 넘겨 받기)."""


def parse_response(service: str, data: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    """(전체 건수, 행 목록). 데이터 없음(INFO-200)은 (0, [])."""
    if "RESULT" in data:
        code = str(data["RESULT"].get("CODE", ""))
        if code == NO_DATA_CODE:
            return 0, []
        raise ApiError(f"{service}: {code} {data['RESULT'].get('MESSAGE', '')}")
    body = data.get(service)
    if not isinstance(body, list) or len(body) < 1:
        raise ApiError(f"{service}: 예상하지 못한 응답 구조 (키 {list(data)[:3]})")
    head = body[0].get("head", [])
    total = 0
    code = ""
    for h in head:
        if "list_total_count" in h:
            total = int(h["list_total_count"])
        if "RESULT" in h:
            code = str(h["RESULT"].get("CODE", ""))
    if code and code != OK_CODE:
        raise ApiError(f"{service}: {code}")
    rows = body[1].get("row", []) if len(body) > 1 else []
    return total, rows


class AssemblyClient:
    def __init__(
        self,
        settings: Settings,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_retries: int = 3,
    ):
        self.settings = settings
        self.http = http or httpx.Client(
            base_url=BASE_URL, timeout=30, headers={"User-Agent": USER_AGENT}
        )
        self.sleep = sleep
        self.max_retries = max_retries
        self.calls = 0
        self._min_interval = 1.0 / settings.calls_per_second if settings.calls_per_second > 0 else 0
        self._last = 0.0

    @property
    def keyless(self) -> bool:
        return self.settings.keyless

    def get(self, service: str, params: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
        if self.calls >= self.settings.daily_call_budget:
            raise BudgetExhausted(f"호출 상한 {self.settings.daily_call_budget}건 도달")
        query: dict[str, Any] = {"Type": "json", **params}
        if not self.keyless:
            query["KEY"] = self.settings.api_key
        last_err = ""
        for attempt in range(self.max_retries):
            wait = self._min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            self.calls += 1
            try:
                resp = self.http.get(f"/{service}", params=query)
            except httpx.TransportError as e:
                # 예외 문자열에 URL이 섞일 수 있어 종류만 남긴다
                last_err = type(e).__name__
                self.sleep(2**attempt)
                continue
            if resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
                self.sleep(2**attempt)
                continue
            if resp.status_code != 200:
                raise ApiError(f"{service}: HTTP {resp.status_code}")
            try:
                data = resp.json()
            except json.JSONDecodeError as e:
                raise ApiError(f"{service}: JSON이 아닌 응답 {resp.text[:120]!r}") from e
            return parse_response(service, data)
        raise ApiError(f"{service}: 재시도 {self.max_retries}회 실패 ({last_err})")

    def member_bill(self, bill_no: str, age: int = 22) -> dict[str, Any] | None:
        _, rows = self.get(MEMBER_BILLS, {"AGE": age, "BILL_NO": bill_no, "pIndex": 1, "pSize": 5})
        rows = [r for r in rows if str(r.get("BILL_NO")) == str(bill_no)]
        return rows[0] if rows else None

    def summary(self, bill_no: str) -> dict[str, Any] | None:
        _, rows = self.get(BILL_SUMMARY, {"BILL_NO": bill_no, "pIndex": 1, "pSize": 5})
        rows = [r for r in rows if str(r.get("BILL_NO")) == str(bill_no)]
        return rows[0] if rows else None

    def iter_member_bills(
        self, age: int = 22, page_size: int = MAX_PAGE_SIZE, log: Callable[[str], None] = print
    ) -> Iterator[dict[str, Any]]:
        """대수 전체 발의법률안 목록. 인증키가 있어야 한다."""
        if self.keyless:
            raise KeyRequired(
                "샘플 모드는 pIndex 1·pSize 5로 고정이라 목록을 넘겨 받을 수 없습니다. "
                ".env 에 ASSEMBLY_API_KEY 를 넣으세요"
            )
        page = 1
        seen = total = 0
        while True:
            n, rows = self.get(MEMBER_BILLS, {"AGE": age, "pIndex": page, "pSize": page_size})
            total = max(total, n)  # 빈 쪽은 전체 건수도 0으로 온다
            if page == 1:
                log(f"[api] {MEMBER_BILLS} AGE={age} 전체 {total}건")
            if not rows:
                if seen < total:
                    # 덜 받은 목록으로 스냅샷을 만들면 빠진 의안이 모두 삭제로 처리된다
                    raise ApiError(f"{MEMBER_BILLS}: 전체 {total}건 중 {seen}건에서 목록이 끊김")
                break
            yield from rows
            seen += len(rows)
            if seen >= total:
                break
            page += 1
