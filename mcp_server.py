import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastmcp import FastMCP
from agent import query, format_result
from db import execute_query, get_schema_metadata

mcp = FastMCP(
    name="nl2sql",
    instructions=(
        "Oracle DB에 자연어로 질의할 수 있는 NL2SQL 에이전트입니다. "
        "금융 데이터(계좌, 종목, 거래내역, 포트폴리오)를 자연어로 조회하려면 이 툴을 사용하세요."
    ),
)


@mcp.tool()
def natural_language_query(question: str) -> str:
    """
    자연어 질문을 Oracle SQL로 변환해 실행하고 결과와 해석을 반환합니다.

    Args:
        question: 자연어로 된 데이터 조회 질문 (예: "삼성전자 보유 계좌 목록", "수익률이 가장 높은 종목")

    Returns:
        생성된 SQL, 조회 결과, 데이터 해석을 포함한 텍스트
    """
    result = query(question)
    return format_result(result)


@mcp.tool()
def execute_sql(sql: str) -> str:
    """
    SQL을 직접 실행하고 결과를 반환합니다.

    Args:
        sql: 실행할 Oracle SQL 문

    Returns:
        컬럼명과 조회 결과 텍스트
    """
    columns, rows = execute_query(sql)
    lines = [" | ".join(columns)]
    lines.append("-" * len(lines[0]))
    for row in rows[:50]:
        lines.append(" | ".join(str(v) for v in row))
    if len(rows) > 50:
        lines.append(f"... 외 {len(rows) - 50}건")
    lines.append(f"\n총 {len(rows)}건")
    return "\n".join(lines)


@mcp.tool()
def get_schema() -> str:
    """
    Oracle DB의 테이블 스키마 정보를 반환합니다.

    Returns:
        테이블별 컬럼명과 타입 정보
    """
    return get_schema_metadata()


if __name__ == "__main__":
    mcp.run()
