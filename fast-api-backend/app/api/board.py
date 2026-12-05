from fastapi import APIRouter, HTTPException
from ..board.composer import compose_board
from ..board.profiler import build_profile
from ..schemas import ComposeRequest

router = APIRouter(prefix="/board", tags=["board"])


@router.post("/compose")
def compose(req: ComposeRequest):
    if not req.documentIds:
        raise HTTPException(400, "documentIds required")
    profile = build_profile(req.documentIds)
    return {"profile": profile, "agents": compose_board(profile)}
