from fastapi import APIRouter

from serein.api.routes import analysis, health, recordings

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(recordings.router)
api_router.include_router(analysis.router)
