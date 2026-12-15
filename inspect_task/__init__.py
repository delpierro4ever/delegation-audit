"""Thin Inspect AI wrapper around the plain-Python Delegation Audit core."""

from .task import build_samples, delegation_audit, delegation_audit_solver

__all__ = ["build_samples", "delegation_audit", "delegation_audit_solver"]
