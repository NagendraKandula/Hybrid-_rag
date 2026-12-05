"""Same routes and JSON shapes your React app already calls."""
from fastapi import APIRouter
from ..board.debate import run_rounds
from ..board.execute import execute_task
from ..board.summary import make_summary
from ..schemas import ExecuteRequest, MessageRequest, SummaryRequest, SummaryResponse

router = APIRouter(prefix="/simulation", tags=["simulation"])


@router.post("/start")
def start(payload: dict):
    # Onboarding data is also kept in the browser (localStorage) and re-sent with each message.
    return {"ok": True}


@router.post("/message")
def message(req: MessageRequest):
    return run_rounds(req.message, req.onboardingData, req.documentIds)


@router.post("/summary", response_model=SummaryResponse)
def summary(req: SummaryRequest):
    return make_summary(req)


@router.post("/execute")
def execute(req: ExecuteRequest):
    return execute_task(req)
