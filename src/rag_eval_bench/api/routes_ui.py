"""Self-contained developer workbench UI routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, RedirectResponse

STATIC_DIR = Path(__file__).with_name("static")

router = APIRouter(tags=["ui"], include_in_schema=False)


@router.get("/")
async def root_redirect() -> RedirectResponse:
    """Redirect root path to the developer workbench UI."""
    return RedirectResponse(url="/ui")


@router.get("/ui")
async def workbench_ui() -> FileResponse:
    """Serve the rag-eval-bench developer & evaluation workbench UI."""
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")
