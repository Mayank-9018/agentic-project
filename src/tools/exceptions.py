"""Exceptions raised by the operational tool layer."""
from __future__ import annotations


class ToolError(Exception):
    """Base exception for all operational factory tool errors."""
    pass


class EntityNotFoundError(ToolError):
    """Raised when a requested factory entity (disruption, machine, order, etc.) does not exist."""
    pass


class ToolValidationError(ToolError):
    """Raised when tool arguments are invalid, malformed, or out of acceptable bounds."""
    pass
