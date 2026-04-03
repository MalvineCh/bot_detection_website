from fastapi import APIRouter

from app.api.endpoints import analysis, auth, health, web


api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(auth.router, tags=["auth"])
api_router.include_router(analysis.router, tags=["analysis"])
api_router.include_router(web.router, tags=["web"])
