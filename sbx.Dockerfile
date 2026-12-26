FROM docker.io/sbx/opencode:2.6.7

ARG PINACT_VERSION=5.0.2

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /usr/local/bin/

USER 1000:1000
RUN uv python install 3.14

# Keeps the Linux venv apart from a host .venv if the workspace is ever mounted directly
ENV UV_PROJECT_ENVIRONMENT=/home/agent/.venvs/project-planner

# Install pinact for the pre-commit hook that pins GitHub Actions versions
RUN set -eux; \
    case "$(uname -m)" in \
        x86_64) archive="pinact_linux_amd64.tar.gz" ;; \
        aarch64 | arm64) archive="pinact_linux_arm64.tar.gz" ;; \
        *) echo "Unsupported architecture: $(uname -m)" >&2; exit 1 ;; \
    esac; \
    base_url="https://github.com/suzuki-shunsuke/pinact/releases/download/v${PINACT_VERSION}"; \
    curl -fsSL -o "/tmp/${archive}" "${base_url}/${archive}"; \
    curl -fsSL -o /tmp/pinact_checksums.txt "${base_url}/pinact_${PINACT_VERSION}_checksums.txt"; \
    expected="$(awk -v file="${archive}" '$2 == file { print $1 }' /tmp/pinact_checksums.txt)"; \
    test -n "${expected}"; \
    echo "${expected}  /tmp/${archive}" > /tmp/pinact.sha256; \
    sha256sum -c /tmp/pinact.sha256; \
    tar -xzf "/tmp/${archive}" -C /tmp pinact; \
    install -m 0755 /tmp/pinact /home/agent/.local/bin/pinact; \
    rm -f "/tmp/${archive}" /tmp/pinact_checksums.txt /tmp/pinact.sha256 /tmp/pinact
