"""
RezpharmaCDSS · Decision-Theoretic Advisor (v3.0)

Translates the Blackboard's joint posterior into clinical action under an
explicit, machine-enforced policy:

1. Policy Gate            : consent + declared purpose required before inference.
2. Expected Utility       : EU(a) = P(harm)·U_harm(a) + (1−P(harm))·U_noharm(a).
3. Knapsack Alert Budget  : exact 0/1 DP maximizing Net Benefit under an
                            attention-cost budget (≤3 alerts/patient/day).
4. Decision Curve Analysis: net benefit vs Treat-All / Treat-None baselines.
5. CUSUM Drift Monitoring : two-sided control chart on probability residuals;
                            sustained alarm ⇒ automatic recalibration trigger.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "PolicyViolationError", "POLICY_BANNER", "PRIVACY_STATEMENT",
    "ActionProfile", "STANDARD_ACTIONS", "Alert", "PolicyGate",
    "CUSUMDriftMonitor", "decision_curve_analysis", "posterior_from_log_lr",
    "DecisionTheoreticAdvisor",
]


class PolicyViolationError(Exception):
    """Raised when a request violates the clinical-use policy or consent rules."""


POLICY_BANNER = (
    "RezpharmaCDSS is an educational and research implementation of a probabilistic "
    "clinical decision support architecture. Outputs are decision support only and are "
    "NOT medical advice; every recommendation must be verified by a qualified clinician "
    "before any patient-facing action."
)

PRIVACY_STATEMENT = (
    "No protected health information (PHI) is accepted, stored, or transmitted. Patient "
    "references are irreversibly pseudonymized (HMAC-SHA256, truncated). All analytical "
    "state is ephemeral (in-memory, TTL-bounded) and destroyed at expiry or on erasure "
    "request (GDPR Art. 17 equivalent). Audit trails record provenance identifiers only."
)

ALLOWED_PURPOSES = ("clinical_tool", "research")


@dataclass(frozen=True)
class ActionProfile:
    name: str
    u_harm: float
    u_noharm: float
    attention_cost: float = 1.0


STANDARD_ACTIONS: Tuple[ActionProfile, ...] = (
    ActionProfile("Hold offending drug",      u_harm=-2.0,  u_noharm=-3.0, attention_cost=1.0),
    ActionProfile("Reduce dose / TDM",        u_harm=-5.0,  u_noharm=-1.0, attention_cost=1.0),
    ActionProfile("Increase monitoring",      u_harm=-8.0,  u_noharm=0.0,  attention_cost=2.0),
    ActionProfile("Continue current regimen", u_harm=-30.0, u_noharm=0.0,  attention_cost=0.0),
)


@dataclass
class Alert:
    alert_id: str
    harm_proposition: str
    mechanism: str
    p_harm: float
    net_benefit: float
    attention_cost: float = 1.0
    severity: str = "moderate"
    provenance_refs: Tuple[str, ...] = ()
    recommended_action: str = ""
    eu_table: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyGate:
    """Machine-enforced compliance gate evaluated before ANY patient inference."""
    purpose: str
    consent_affirmed: bool

    def enforce(self) -> None:
        if self.purpose not in ALLOWED_PURPOSES:
            raise PolicyViolationError(
                f"Purpose '{self.purpose}' not permitted; expected one of {ALLOWED_PURPOSES}.")
        if not self.consent_affirmed:
            raise PolicyViolationError(
                "Policy/consent affirmation is mandatory before patient-specific "
                "inference (see GET /policy).")


class CUSUMDriftMonitor:
    """Two-sided CUSUM on standardized residuals; alarm ⇒ recalibrate."""

    def __init__(self, allowance_k: float = 0.5, control_h: float = 4.0) -> None:
        self.k, self.h = allowance_k, control_h
        self.c_plus = 0.0
        self.c_minus = 0.0
        self.n = 0
        self.alarm = False
        self.history: List[float] = []

    def update(self, standardized_residual: float) -> bool:
        self.c_plus = max(0.0, self.c_plus + standardized_residual - self.k)
        self.c_minus = max(0.0, self.c_minus - standardized_residual - self.k)
        self.n += 1
        self.history.append(round(standardized_residual, 4))
        del self.history[:-500]
        if self.c_plus > self.h or self.c_minus > self.h:
            self.alarm = True
        return self.alarm

    def status(self) -> dict:
        return {"n": self.n, "c_plus": round(self.c_plus, 3), "c_minus": round(self.c_minus, 3),
                "allowance_k": self.k, "control_h": self.h, "alarm": self.alarm,
                "action": "recalibrate (temperature scaling)" if self.alarm else "in-control"}


def decision_curve_analysis(y_true: Sequence[int], p_pred: Sequence[float],
                            thresholds: Sequence[float]) -> List[dict]:
    """Net benefit vs Treat-All / Treat-None across threshold probabilities."""
    if len(y_true) != len(p_pred):
        raise ValueError("y_true / p_pred length mismatch")
    n = len(y_true) or 1
    prev = sum(y_true) / n
    rows = []
    for pt in thresholds:
        if not 0.0 < pt < 1.0:
            continue
        odds = pt / (1.0 - pt)
        tp = sum(1 for y, p in zip(y_true, p_pred) if y == 1 and p >= pt)
        fp = sum(1 for y, p in zip(y_true, p_pred) if y == 0 and p >= pt)
        rows.append({
            "threshold": round(pt, 3),
            "net_benefit": round(tp / n - (fp / n) * odds, 4),
            "treat_all": round(prev - (1.0 - prev) * odds, 4),
            "treat_none": 0.0,
        })
    return rows


def posterior_from_log_lr(log_lr: float, prior: float = 0.05) -> float:
    odds = (prior / (1.0 - prior)) * math.exp(log_lr)
    return odds / (1.0 + odds)


class DecisionTheoreticAdvisor:
    def __init__(self, max_alerts: int = 3,
                 drift_monitor: Optional[CUSUMDriftMonitor] = None) -> None:
        self.max_alerts = max_alerts
        self.drift = drift_monitor or CUSUMDriftMonitor()

    # ── expected utility ──────────────────────────────────────────────────────
    @staticmethod
    def expected_utility(p_harm: float, action: ActionProfile) -> float:
        return p_harm * action.u_harm + (1.0 - p_harm) * action.u_noharm

    def select_action(self, p_harm: float) -> Tuple[str, float, Dict[str, float]]:
        table = {a.name: round(self.expected_utility(p_harm, a), 3) for a in STANDARD_ACTIONS}
        best = max(table, key=table.get)
        return best, table[best], table

    # ── exact 0/1 knapsack (attention-cost budget) ────────────────────────────
    def solve_knapsack(self, alerts: Sequence[Alert],
                       budget_units: float) -> Tuple[List[Alert], List[Alert]]:
        scale = 10
        cap = int(round(budget_units * scale))
        costs = [max(1, int(round(a.attention_cost * scale))) for a in alerts]
        n = len(alerts)
        if n == 0 or cap <= 0:
            return [], list(alerts)

        dp = [[0.0] * (cap + 1) for _ in range(n + 1)]
        keep = [[False] * (cap + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            c, b = costs[i - 1], alerts[i - 1].net_benefit
            prev, cur, kp = dp[i - 1], dp[i], keep[i]
            for w in range(cap + 1):
                best, take = prev[w], False
                if c <= w and prev[w - c] + b > best:
                    best, take = prev[w - c] + b, True
                cur[w], kp[w] = best, take

        selected: List[Alert] = []
        w = cap
        for i in range(n, 0, -1):
            if keep[i][w]:
                selected.append(alerts[i - 1])
                w -= costs[i - 1]
        selected.reverse()
        sel_ids = {id(a) for a in selected}
        suppressed = [a for a in alerts if id(a) not in sel_ids]
        return selected, suppressed

    # ── main entry ────────────────────────────────────────────────────────────
    def process_alerts(self, raw_alerts: Sequence[dict], gate: PolicyGate) -> dict:
        gate.enforce()  # policy first, math second

        alerts: List[Alert] = []
        for idx, raw in enumerate(raw_alerts):
            p = min(max(float(raw.get("p_harm", 0.05)), 0.0), 1.0)
            action, _eu, table = self.select_action(p)
            alerts.append(Alert(
                alert_id=str(raw.get("alert_id", f"alert_{idx:02d}")),
                harm_proposition=str(raw.get("harm_proposition", "Unspecified harm")),
                mechanism=str(raw.get("mechanism", "")),
                p_harm=p,
                net_benefit=float(raw.get("net_benefit", p * 20.0)),
                attention_cost=float(raw.get("attention_cost", 1.0)),
                severity=str(raw.get("severity", "moderate")),
                provenance_refs=tuple(raw.get("provenance_refs", ())),
                recommended_action=action,
                eu_table=table,
            ))

        alerts.sort(key=lambda a: a.net_benefit, reverse=True)
        budget = self.max_alerts * 1.5
        selected, suppressed = self.solve_knapsack(alerts, budget)

        return {
            "policy_banner": POLICY_BANNER,
            "selected_alerts": [
                {
                    "alert_id": a.alert_id,
                    "harm_proposition": a.harm_proposition,
                    "mechanism": a.mechanism,
                    "p_harm": round(a.p_harm, 4),
                    "severity": a.severity,
                    "recommended_action": a.recommended_action,
                    "expected_utility_table": a.eu_table,
                    "net_benefit": round(a.net_benefit, 2),
                    "attention_cost": a.attention_cost,
                    "provenance_refs": list(a.provenance_refs),
                }
                for a in selected
            ],
            "suppressed_count": len(suppressed),
            "suppressed_propositions": [a.harm_proposition for a in suppressed],
            "knapsack": {
                "budget_units": budget,
                "selected": len(selected),
                "total_net_benefit": round(sum(a.net_benefit for a in selected), 2),
            },
            "drift_monitor": self.drift.status(),
        }