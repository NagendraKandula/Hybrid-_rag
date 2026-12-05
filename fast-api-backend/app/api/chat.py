import json
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from ..generation.answer import answer_events, answer_question
from ..schemas import AskRequest

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/ask")
def ask(req: AskRequest):
    if not req.documentIds:
        raise HTTPException(400, "documentIds required")
    return answer_question(req.question, req.documentIds, req.history)


@router.post("/ask/stream")
def ask_stream(req: AskRequest):
    """Server-Sent Events: plan -> sources -> answer."""
    if not req.documentIds:
        raise HTTPException(400, "documentIds required")

    def gen():
        try:
            for ev in answer_events(req.question, req.documentIds, req.history):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'], default=str)}\n\n"
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
