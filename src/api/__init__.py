"""
src/api/__init__.py
Package exports for the FastAPI microservice gateway (Slice 8).
"""

from src.api.server import (
    app,
    create_app,
    get_pipeline,
    PipelineHolder,
)

__all__ = [
    "app",
    "create_app",
    "get_pipeline",
    "PipelineHolder",
]
