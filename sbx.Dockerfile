FROM docker.io/sbx/opencode:2.6.7

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

USER agent
RUN uv python install 3.14

# The workspace is shared with the host: keep the Linux venv out of its .venv
ENV UV_PROJECT_ENVIRONMENT=/home/agent/.venvs/project-planner
