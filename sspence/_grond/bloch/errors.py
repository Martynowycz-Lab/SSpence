"""Explicit physical-feasibility errors carried across worker processes."""

from __future__ import annotations


class LocalSgCrossingError(ValueError):
    """A requested target Sg has no crossing inside the local geometry bound."""
