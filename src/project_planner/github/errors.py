"""Exceptions raised by the GitHub domain."""

from __future__ import annotations

__all__ = ["GitHubAccessError", "GitHubAuthError", "GitHubError"]


class GitHubError(RuntimeError):
    """Raised when a GitHub API request fails or returns an unexpected response."""


class GitHubAuthError(GitHubError):
    """Raised when the GitHub token is missing, invalid, or rejected."""


class GitHubAccessError(GitHubError):
    """Raised when the token is valid but lacks access to the requested resource."""
