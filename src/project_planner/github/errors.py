"""Exceptions raised by the GitHub domain."""

from __future__ import annotations

__all__ = ["PROJECT_ACCESS_HINT", "REPO_ACCESS_HINT", "GitHubAccessError", "GitHubAuthError", "GitHubError"]

#: Actionable advice shown when the project token cannot read the Projects (v2) board.
PROJECT_ACCESS_HINT = (
    "Fine-grained PATs cannot access Projects owned by a user account. "
    "For a user-owned board, use a classic PAT with the 'project' scope (add 'repo' if items come from private "
    "repositories), or a token from `gh auth login`. For an organization-owned board, the fine-grained PAT needs "
    "the organization 'Projects' permission."
)

#: Actionable advice shown when the repository token cannot read issues.
REPO_ACCESS_HINT = "The fine-grained token needs access to this repository with 'Issues: Read'. Check GITHUB_REPO_TOKEN and GITHUB_REPO in .env."


class GitHubError(RuntimeError):
    """Raised when a GitHub API request fails or returns an unexpected response."""


class GitHubAuthError(GitHubError):
    """Raised when the GitHub token is missing, invalid, or rejected."""


class GitHubAccessError(GitHubError):
    """Raised when the token is valid but lacks access to the requested resource."""
