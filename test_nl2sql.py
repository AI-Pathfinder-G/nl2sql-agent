"""
NL2SQL 품질 검증 테스트
실행: python3.11 -m pytest test_nl2sql.py -v
"""
import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from agent import query
from eval import JUDGE, _rows_to_context

# 테스트 케이스: (질문, 검증 포인트)
TEST_QUESTIONS = [
    "계좌별 총 보유 평가금액을 알려줘",
    "가장 많이 거래한 고객 상위 3명은?",
    "수익률이 가장 높은 종목은?",
    "삼성전자를 보유한 고객 목록을 알려줘",
    "이번 달 총 거래 건수는?",
]


def make_test_case(question: str) -> LLMTestCase:
    result = query(question)
    return LLMTestCase(
        input=question,
        actual_output=result["interpretation"],
        retrieval_context=_rows_to_context(result["columns"], result["rows"]),
    )


@pytest.mark.parametrize("question", TEST_QUESTIONS)
def test_answer_relevancy(question):
    """해석이 질문에 관련된 내용을 담고 있는가."""
    test_case = make_test_case(question)
    assert_test(test_case, [AnswerRelevancyMetric(threshold=0.7, model=JUDGE)])


@pytest.mark.parametrize("question", TEST_QUESTIONS)
def test_faithfulness(question):
    """해석이 DB 조회 결과에만 근거하는가 (hallucination 없음)."""
    test_case = make_test_case(question)
    assert_test(test_case, [FaithfulnessMetric(threshold=0.7, model=JUDGE)])
