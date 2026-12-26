FROM docker.io/sbx/opencode:2.6.7

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /usr/local/bin/

USER 1000:1000
RUN uv python install 3.14

# Keeps the Linux venv apart from a host .venv if the workspace is ever mounted directly
ENV UV_PROJECT_ENVIRONMENT=/home/agent/.venvs/project-planner
