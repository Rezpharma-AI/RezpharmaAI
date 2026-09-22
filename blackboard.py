"""
RezpharmaCDSS · Probabilistic Blackboard (v3.0)

The shared object maintaining the evolving probabilistic state of a patient.
Modules contribute Normal Posteriors or Particle Sets plus Log-Likelihood
Ratios — never binary flags.

Guarantees
----------
1. Echo Prevention   : duplicate `provenance_id` raises ProvenanceError.
2. GLS Fusion        : covariance-aware Generalized Least Squares down-weights
                       correlated evidence (e.g. M3 keGFR vs M2 TDM-CL).
3. Closed-Loop       : modules read each other's posteriors via `posterior()`.
4. Privacy Hygiene   : patient references are irreversibly pseudonymized
                       (HMAC-SHA256, truncated); state is ephemeral (TTL) and
                       purgable (GDPR Art. 17 equivalent); audit trails store
                       provenance identifiers only — never clinical free text.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

__all__ = [
    "ProvenanceError",
    "BlackboardIntegrityError",
    "NormalPosterior",
    "ParticleSet",
    "Evidence",
    "LogLREntry",
    "ProbabilisticBlackboard",
]


class ProvenanceError(Exception):
    """Raised when a module attempts to contribute the same evidence twice."""


class BlackboardIntegrityError(Exception):
    """Raised on numerical/structural integrity violations."""


# ─────────────────────────────────────────────────────────────────────────────
# Probabilistic representations
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class NormalPosterior:
    """Gaussian posterior N(mu, sigma^2)."""
    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if self.sigma < 0 or math.isnan(self.mu) or math.isnan(self.sigma):
            raise BlackboardIntegrityError("Non-finite or negative-sigma posterior rejected.")

    @property
    def variance(self) -> float:
        return self.sigma ** 2

    def as_dict(self) -> dict:
        return {"type": "normal", "mu": round(self.mu, 4), "sigma": round(self.sigma, 4)}


@dataclass(frozen=True)
class ParticleSet:
    """Weighted particle approximation of a posterior (MCMC / particle filter output)."""
    samples: Tuple[float, ...]
    weights: Tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.samples) != len(self.weights) or not self.samples:
            raise BlackboardIntegrityError("ParticleSet: samples/weights length mismatch.")
        if sum(self.weights) <= 0:
            raise BlackboardIntegrityError("ParticleSet: non-positive total weight.")

    def moments(self) -> NormalPosterior:
        w_tot = sum(self.weights)
        w = [x / w_tot for x in self.weights]
        mu = sum(wi * si for wi, si in zip(w, self.samples))
        var = sum(wi * (si - mu) ** 2 for wi, si in zip(w, self.samples))
        return NormalPosterior(mu=mu, sigma=math.sqrt(max(var, 1e-12)))

    def as_dict(self) -> dict:
        m = self.moments()
        return {"type": "particles", "n_particles": len(self.samples),
                "mu": round(m.mu, 4), "sigma": round(m.sigma, 4)}


Representation = Union[NormalPosterior, ParticleSet]


@dataclass(frozen=True)
class Evidence:
    """A single auditable contribution to the joint posterior."""
    provenance_id: str
    source_module: str
    representation: Representation
    description: str = ""
    created_at: float = field(default_factory=time.time)
    ttl_seconds: Optional[float] = 3600.0

    def expired(self, now: Optional[float] = None) -> bool:
        if self.ttl_seconds is None:
            return False
        return ((now or time.time()) - self.created_at) > self.ttl_seconds

    def posterior(self) -> NormalPosterior:
        if isinstance(self.representation, NormalPosterior):
            return self.representation
        return self.representation.moments()


@dataclass(frozen=True)
class LogLREntry:
    """Discrete evidence contribution (e.g. M1 DDI mechanism hit)."""
    provenance_id: str
    source_module: str
    proposition: str
    log_lr: float
    created_at: float


# ─────────────────────────────────────────────────────────────────────────────
# The Blackboard
# ─────────────────────────────────────────────────────────────────────────────

class ProbabilisticBlackboard:
    """Ephemeral, provenance-tracked, covariance-aware joint posterior state."""

    def __init__(self, patient_ref: str, purpose: str = "research",
                 salt: str = "rezpharma-ephemeral-salt-v3",
                 ephemeral: bool = True) -> None:
        self.pseudonym = self.pseudonymize(patient_ref, salt)
        self.purpose = purpose
        self.ephemeral = ephemeral
        self.created_at = time.time()
        self._evidence: Dict[str, Evidence] = {}
        self._loglrs: List[LogLREntry] = []
        self._audit: List[dict] = []
        self._purged = False
        self._audit_event("blackboard.init", f"purpose={purpose}")

    # ── privacy primitives ────────────────────────────────────────────────────
    @staticmethod
    def pseudonymize(patient_ref: str, salt: str) -> str:
        """Irreversible pseudonym: HMAC-SHA256, truncated to 16 hex chars."""
        digest = hmac.new(salt.encode("utf-8"),
                          patient_ref.encode("utf-8"),
                          hashlib.sha256).hexdigest()
        return digest[:16]

    def _audit_event(self, op: str, detail: str = "") -> None:
        self._audit.append({"t": round(time.time() - self.created_at, 3),
                            "op": op, "detail": detail})

    def _assert_live(self) -> None:
        if self._purged:
            raise BlackboardIntegrityError(
                "Blackboard already purged (right-to-erasure honoured); no further writes.")

    def _sweep(self) -> int:
        now = time.time()
        dead = [pid for pid, ev in self._evidence.items() if ev.expired(now)]
        for pid in dead:
            del self._evidence[pid]
            self._audit_event("evidence.expire", pid)
        return len(dead)

    # ── writes (echo-preventing) ──────────────────────────────────────────────
    def add_evidence(self, ev: Evidence) -> Evidence:
        self._assert_live()
        self._sweep()
        if ev.provenance_id in self._evidence:
            raise ProvenanceError(
                f"Duplicate provenance_id '{ev.provenance_id}' rejected (echo prevention).")
        self._evidence[ev.provenance_id] = ev
        self._audit_event("evidence.add", f"{ev.provenance_id}@{ev.source_module}")
        return ev

    def add_log_lr(self, proposition: str, log_lr: float,
                   provenance_id: str, source_module: str) -> None:
        self._assert_live()
        if any(e.provenance_id == provenance_id for e in self._loglrs):
            raise ProvenanceError(
                f"Duplicate log-LR provenance '{provenance_id}' rejected (echo prevention).")
        if math.isnan(log_lr) or math.isinf(log_lr):
            raise BlackboardIntegrityError("Non-finite log-LR rejected.")
        self._loglrs.append(LogLREntry(provenance_id, source_module,
                                       proposition, float(log_lr), time.time()))
        self._audit_event("loglr.add", f"{provenance_id}:{proposition}")

    # ── reads (closed-loop physiological conditioning) ────────────────────────
    def posterior(self, provenance_id: str) -> Optional[NormalPosterior]:
        """Any module may condition on any other module's posterior via this call."""
        self._sweep()
        ev = self._evidence.get(provenance_id)
        return ev.posterior() if ev else None

    def accumulated_log_lr(self, proposition: str) -> float:
        return sum(e.log_lr for e in self._loglrs if e.proposition == proposition)

    # ── GLS covariance-aware fusion ───────────────────────────────────────────
    @staticmethod
    def fuse_gls(estimates: Sequence[Tuple[float, float]],
                 rho: Union[float, Sequence[Sequence[float]], None] = None) -> NormalPosterior:
        """
        θ̂_GLS = (1ᵀΣ⁻¹1)⁻¹ 1ᵀΣ⁻¹y ,  Var = (1ᵀΣ¹1)⁻¹

        `rho` = scalar pairwise correlation or full correlation matrix.
        Correlated evidence (ρ>0) yields a WIDER, honest interval — preventing
        the dangerous overconfidence of naive precision-weighted fusion.
        """
        n = len(estimates)
        if n == 0:
            raise BlackboardIntegrityError("fuse_gls requires ≥1 estimate.")
        if n == 1:
            return NormalPosterior(mu=estimates[0][0], sigma=estimates[0][1])

        mus = [m for m, _ in estimates]
        sds = [s for _, s in estimates]
        if any(s <= 0 for s in sds):
            raise BlackboardIntegrityError("fuse_gls requires strictly positive sigmas.")

        if rho is None:
            R = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        elif isinstance(rho, (int, float)):
            r = float(rho)
            if not 0.0 <= r < 1.0:
                raise BlackboardIntegrityError("Scalar rho must lie in [0, 1).")
            R = [[1.0 if i == j else r for j in range(n)] for i in range(n)]
        else:
            R = [list(row) for row in rho]

        Sigma = [[R[i][j] * sds[i] * sds[j] for j in range(n)] for i in range(n)]
        z = ProbabilisticBlackboard._solve_linear(Sigma, [1.0] * n)
        denom = sum(z)
        if denom <= 1e-12:
            raise BlackboardIntegrityError("Degenerate covariance in GLS fusion.")
        mu = sum(zi * yi for zi, yi in zip(z, mus)) / denom
        return NormalPosterior(mu=mu, sigma=math.sqrt(1.0 / denom))

    @staticmethod
    def _solve_linear(A: List[List[float]], b: List[float]) -> List[float]:
        """Gauss–Jordan with partial pivoting (dependency-free, stable)."""
        n = len(b)
        M = [row[:] + [b[i]] for i, row in enumerate(A)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(M[r][col]))
            if abs(M[piv][col]) < 1e-12:
                raise BlackboardIntegrityError("Singular covariance matrix in GLS fusion.")
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            M[col] = [x / pv for x in M[col]]
            for r in range(n):
                if r != col and M[r][col] != 0.0:
                    f = M[r][col]
                    M[r] = [xr - f * xc for xr, xc in zip(M[r], M[col])]
        return [M[i][n] for i in range(n)]

    # ── privacy lifecycle ─────────────────────────────────────────────────────
    def purge(self) -> int:
        """Right-to-erasure: destroy all state. Returns number of items destroyed."""
        n = len(self._evidence) + len(self._loglrs)
        self._evidence.clear()
        self._loglrs.clear()
        self._audit.clear()
        self._purged = True
        return n

    def snapshot(self) -> dict:
        """JSON-safe view: pseudonym + provenance metadata only (no PHI, no free text)."""
        return {
            "pseudonym": self.pseudonym,
            "purpose": self.purpose,
            "ephemeral": self.ephemeral,
            "age_seconds": round(time.time() - self.created_at, 1),
            "posteriors": {pid: {"source": ev.source_module, **ev.posterior().as_dict()}
                           for pid, ev in self._evidence.items()},
            "accumulated_log_lrs": {p: round(self.accumulated_log_lr(p), 3)
                                    for p in {e.proposition for e in self._loglrs}},
            "provenance_count": len(self._evidence) + len(self._loglrs),
            "audit_tail": self._audit[-25:],
        }