"""Browser frontend: FastAPI backend and static assets."""

from project_planner.web.app import RefineItemRequest, ReviewItemRequest, create_app
from project_planner.web.training_app import create_training_app

__all__ = ["RefineItemRequest", "ReviewItemRequest", "create_app", "create_training_app"]
