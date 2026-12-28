from fastapi import APIRouter

from serein.api.routes import health, recordings

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(recordings.router)
