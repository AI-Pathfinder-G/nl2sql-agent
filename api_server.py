from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent import query

app = FastAPI(title="NL2SQL API")


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    question: str
    sql: str
    sql_explanation: str
    columns: list[str]
    rows: list[list]
    row_count: int
    interpretation: str


@app.post("/query", response_model=QueryResponse)
async def nl_query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question이 비어 있습니다.")
    try:
        result = query(req.question)
        result["rows"] = [list(row) for row in result["rows"]]
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "ok"}
