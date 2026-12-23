"""Budgets par demande (cahier des charges §9), appliqués par le code.

- au plus 3 appels MCP ;
- au plus 6 appels au modèle (LLM et VLM confondus, nouvelles tentatives comprises) ;
- au plus 60 s de traitement automatique, hors attente humaine.

La consommation est gardée dans l'état LangGraph (`usage`). Le temps est la somme
des durées des nœuds : l'attente de l'approbation humaine n'est donc jamais comptée.
"""

from __future__ import annotations

from dataclasses import dataclass

from maintidoc.config import BUDGET_MAX_MCP_CALLS, BUDGET_MAX_MODEL_CALLS, BUDGET_MAX_SECONDS

MCP = "mcp_calls"
MODEL = "model_calls"
SECONDS = "elapsed_s"

RESOURCE_LABELS = {
    MCP: "appels MCP",
    MODEL: "appels au modèle",
    SECONDS: "secondes de traitement automatique",
}


@dataclass(frozen=True)
class BudgetLimits:
    max_mcp_calls: int = BUDGET_MAX_MCP_CALLS
    max_model_calls: int = BUDGET_MAX_MODEL_CALLS
    max_seconds: float = BUDGET_MAX_SECONDS

    def limit(self, resource: str) -> float:
        return {
            MCP: self.max_mcp_calls,
            MODEL: self.max_model_calls,
            SECONDS: self.max_seconds,
        }[resource]

    def as_dict(self) -> dict[str, float]:
        return {MCP: self.max_mcp_calls, MODEL: self.max_model_calls, SECONDS: self.max_seconds}


def new_usage() -> dict[str, float]:
    return {MCP: 0, MODEL: 0, SECONDS: 0.0}


def remaining(usage: dict | None, limits: BudgetLimits, resource: str) -> float:
    usage = usage or new_usage()
    return limits.limit(resource) - usage.get(resource, 0)


def can_spend(usage: dict | None, limits: BudgetLimits, resource: str, amount: float = 1) -> bool:
    return remaining(usage, limits, resource) >= amount


def spend(usage: dict | None, resource: str, amount: float = 1) -> dict[str, float]:
    """Renvoie une copie mise à jour (l'état LangGraph n'est jamais modifié en place)."""
    updated = dict(usage or new_usage())
    updated[resource] = updated.get(resource, 0) + amount
    if resource == SECONDS:
        updated[resource] = round(updated[resource], 3)
    return updated


def exceeded_message(resource: str, limits: BudgetLimits) -> str:
    limit = limits.limit(resource)
    shown = f"{limit:g}"
    return f"Budget dépassé : {shown} {RESOURCE_LABELS[resource]} maximum par demande."
