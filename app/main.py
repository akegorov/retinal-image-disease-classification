"""FastAPI application. Run: uv run uvicorn app.main:app --reload"""

from fastapi import FastAPI

from app.config import settings
from app.routers import auth, explain, history, prediction, service

app = FastAPI(title=settings.app_name, version=settings.app_version)
app.include_router(service.router)
app.include_router(auth.router)
app.include_router(history.router)
app.include_router(explain.router)
app.include_router(prediction.router)
