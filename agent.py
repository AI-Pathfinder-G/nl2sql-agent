import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv

from google import genai
from google.genai import types

from db import execute_query, get_schema_metadata
from eval import evaluate_result

load_dotenv()

GCP_PROJECT = os.environ["GCP_PROJECT"]
GCP_LOCATION = os.environ.get("GCP_LOCATION", "us-central1")
VERTEX_MODEL = os.environ.get("VERTEX_MODEL", "gemini-2.5-flash-lite")

client = genai.Client(vertexai=True, project=GCP_PROJECT, location=GCP_LOCATION)

SQL_SYSTEM_PROMPT = """당신은 Oracle DB 전문가입니다. 사용자의 자연어 질문을 Oracle SQL로 변환하세요.

규칙:
- 반드시 JSON 형식으로만 응답하세요.
- SQL은 Oracle 문법을 사용하세요 (ROWNUM, FETCH FIRST N ROWS ONLY, TO_DATE 등).
- 컬럼/테이블명은 대문자로 작성하세요.
- 세미콜론(;)을 SQL 끝에 붙이지 마세요.

테이블 용도 (반드시 준수):
- 거래내역/거래건수/거래횟수 → TRANSACTIONS 테이블 사용
- 보유종목/보유현황          → PORTFOLIO 테이블 사용

금융 계산 공식 (반드시 준수):
- 현재 평가금액 = PORTFOLIO.QUANTITY * STOCKS.CURRENT_PRICE
- 매입금액      = PORTFOLIO.QUANTITY * PORTFOLIO.AVG_PRICE
- 수익금액      = 현재 평가금액 - 매입금액
- 수익률(%)     = ROUND((현재 평가금액 - 매입금액) / 매입금액 * 100, 2)
- 고객 나이     = TRUNC(MONTHS_BETWEEN(SYSDATE, ACCOUNTS.BIRTH_DATE) / 12)
- 거래건수 정렬 = TRANSACTIONS 테이블을 별도 JOIN하거나 서브쿼리로 COUNT. 예시:
  ORDER BY (SELECT COUNT(*) FROM TRANSACTIONS TXN WHERE TXN.ACCOUNT_NO = A.ACCOUNT_NO) DESC

- 응답 형식:
{
  "sql": "SELECT ...",
  "explanation": "이 SQL이 하는 일에 대한 한 줄 설명"
}
"""

INTERPRET_SYSTEM_PROMPT = """당신은 금융 데이터 분석 전문가입니다.
주어진 SQL 조회 결과를 사용자가 이해하기 쉽게 한국어로 해석해주세요.
숫자는 적절히 포맷(천 단위 콤마, 원화 표시 등)하고, 의미 있는 인사이트를 포함하세요.
3~5문장으로 간결하게 작성하세요."""


def call_llm(system_prompt: str, user_message: str, temperature: float = 0.1) -> str:
    response = client.models.generate_content(
        model=VERTEX_MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
        ),
    )
    return response.text


def _parse_sql_response(raw: str) -> tuple[str, str]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1]
        cleaned = cleaned.rsplit("```", 1)[0]
    parsed = json.loads(cleaned)
    return parsed["sql"], parsed["explanation"]


def generate_sql(user_question: str, max_retries: int = 2) -> tuple[str, str]:
    schema = get_schema_metadata()
    message = f"스키마 정보:\n{schema}\n\n질문: {user_question}"
    raw = call_llm(SQL_SYSTEM_PROMPT, message)
    sql, explanation = _parse_sql_response(raw)

    for attempt in range(max_retries):
        try:
            execute_query(sql)
            return sql, explanation
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            fix_message = (
                f"스키마 정보:\n{schema}\n\n"
                f"질문: {user_question}\n\n"
                f"아래 SQL을 실행했을 때 오류가 발생했습니다. 오류를 수정한 SQL을 다시 작성하세요.\n"
                f"오류난 SQL:\n{sql}\n\n"
                f"Oracle 오류 메시지:\n{e}"
            )
            raw = call_llm(SQL_SYSTEM_PROMPT, fix_message)
            sql, explanation = _parse_sql_response(raw)

    return sql, explanation


def interpret_results(
    user_question: str, sql: str, columns: list[str], rows: list[tuple]
) -> str:
    rows_text = "\n".join(str(dict(zip(columns, row))) for row in rows[:20])
    message = (
        f"사용자 질문: {user_question}\n\n"
        f"실행된 SQL:\n{sql}\n\n"
        f"조회 결과 ({len(rows)}건):\n{rows_text}"
    )
    return call_llm(INTERPRET_SYSTEM_PROMPT, message)


def query(user_question: str) -> dict:
    sql, sql_explanation = generate_sql(user_question)
    columns, rows = execute_query(sql)
    interpretation = interpret_results(user_question, sql, columns, rows)

    result = {
        "question": user_question,
        "sql": sql,
        "sql_explanation": sql_explanation,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "interpretation": interpretation,
    }
    return evaluate_result(result)


def format_result(result: dict) -> str:
    lines = [
        f"[ 질문 ] {result['question']}",
        "",
        f"[ SQL ]\n{result['sql']}",
        f"({result['sql_explanation']})",
        "",
        f"[ 결과 ] {result['row_count']}건",
    ]

    if result["rows"]:
        col_header = " | ".join(result["columns"])
        lines.append(col_header)
        lines.append("-" * len(col_header))
        for row in result["rows"][:10]:
            lines.append(" | ".join(str(v) for v in row))
        if result["row_count"] > 10:
            lines.append(f"... 외 {result['row_count'] - 10}건")

    lines += ["", f"[ 해석 ]\n{result['interpretation']}"]

    if "evaluation" in result:
        ev = result["evaluation"]
        overall = "PASS" if ev["passed"] else "FAIL"
        lines += ["", f"[ 품질 평가 ] 종합: {overall}"]
        for name, info in ev["scores"].items():
            mark = "✓" if info["passed"] else "✗"
            lines.append(f"  {mark} {name}: {info['score']:.2f} (기준 {info['threshold']})")

    return "\n".join(lines)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "계좌별 총 보유 평가금액을 알려줘"
    print(f"\n질문: {question}\n처리 중...\n")
    try:
        result = query(question)
        print(format_result(result))
    except Exception as e:
        print(f"오류: {e}")
