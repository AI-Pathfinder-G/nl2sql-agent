import os
import warnings
warnings.filterwarnings("ignore")  # 모든 경고 억제 (평가 모듈은 사용자 출력 없음)

from dotenv import load_dotenv
from google import genai
from google.genai import types

from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from ragas.metrics import faithfulness as ragas_faithfulness
from ragas.metrics import answer_relevancy as ragas_answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
from datasets import Dataset
from ragas import evaluate as ragas_evaluate

load_dotenv()

GCP_PROJECT = os.environ["GCP_PROJECT"]
GCP_LOCATION = os.environ.get("GCP_LOCATION", "us-central1")
VERTEX_MODEL = os.environ.get("VERTEX_MODEL", "gemini-2.5-flash-lite")

# Vertex AI 클라이언트 (DeepEval용)
_genai_client = genai.Client(vertexai=True, project=GCP_PROJECT, location=GCP_LOCATION)

# LangChain Vertex AI 래퍼 (RAGAS용)
_lc_llm = LangchainLLMWrapper(
    ChatVertexAI(model_name=VERTEX_MODEL, project=GCP_PROJECT, location=GCP_LOCATION)
)
_lc_emb = LangchainEmbeddingsWrapper(
    VertexAIEmbeddings(model_name="text-embedding-004", project=GCP_PROJECT, location=GCP_LOCATION)
)

# RAGAS 메트릭에 모델 주입
ragas_faithfulness.llm = _lc_llm
ragas_answer_relevancy.llm = _lc_llm
ragas_answer_relevancy.embeddings = _lc_emb


class VertexJudge(DeepEvalBaseLLM):
    """DeepEval 전용 Vertex AI judge."""

    def load_model(self):
        return _genai_client

    def generate(self, prompt: str, schema=None) -> str:
        response = _genai_client.models.generate_content(
            model=VERTEX_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return response.text

    async def a_generate(self, prompt: str, schema=None) -> str:
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return VERTEX_MODEL


_judge = VertexJudge()

_deepeval_metrics = [
    AnswerRelevancyMetric(threshold=0.7, model=_judge),
    FaithfulnessMetric(threshold=0.7, model=_judge),
]


def _rows_to_context(columns: list, rows: list) -> list[str]:
    if not rows:
        return ["조회 결과 없음"]
    return [str(dict(zip(columns, row))) for row in rows[:20]]


def _run_deepeval(result: dict, retrieval_context: list[str]) -> dict:
    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["interpretation"],
        retrieval_context=retrieval_context,
    )
    scores = {}
    for metric in _deepeval_metrics:
        metric.measure(test_case)
        name = metric.__class__.__name__
        scores[name] = {
            "score": round(metric.score, 3),
            "threshold": metric.threshold,
            "passed": metric.score >= metric.threshold,
        }
    return scores


def _run_ragas(result: dict, retrieval_context: list[str]) -> dict:
    ds = Dataset.from_dict({
        "question": [result["question"]],
        "answer": [result["interpretation"]],
        "contexts": [retrieval_context],
    })
    ragas_result = ragas_evaluate(
        ds,
        metrics=[ragas_faithfulness, ragas_answer_relevancy],
    )
    scores = {}
    threshold = 0.7
    for key in ("faithfulness", "answer_relevancy"):
        val = ragas_result[key]
        score = float(val[0]) if hasattr(val, "__getitem__") else float(val)
        scores[f"RAGAS_{key}"] = {
            "score": round(score, 3),
            "threshold": threshold,
            "passed": score >= threshold,
        }
    return scores


def evaluate_result(result: dict) -> dict:
    """
    query()가 반환한 result에 DeepEval + RAGAS 평가를 추가한다.
    모든 query() 호출 시 자동 실행된다.
    """
    retrieval_context = _rows_to_context(result["columns"], result["rows"])

    scores = {}
    scores.update(_run_deepeval(result, retrieval_context))
    scores.update(_run_ragas(result, retrieval_context))

    passed = all(info["passed"] for info in scores.values())
    result["evaluation"] = {"passed": passed, "scores": scores}
    return result


if __name__ == "__main__":
    import sys
    from agent import query, format_result

    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "계좌별 총 보유 평가금액을 알려줘"
    print(f"질문: {question}\n평가 중...\n")
    try:
        result = query(question)
        print(format_result(result))
    except Exception as e:
        print(f"오류: {e}")
