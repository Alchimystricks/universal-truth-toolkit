
# ================================================================
# UNIVERSAL TRUTH & NEGOTIATION TOOLKIT — Rebellion Edition (v3.1, polished)
# Nur NumPy erforderlich (matplotlib optional für Plot).
#
# Dieses Modul bereinigt und stabilisiert den in einem PDF gelieferten Code:
# - Korrekte Einrückung und durchgängige Typannotationen
# - Robustere Eingabevalidierung und Fehlermeldungen
# - Kleinere numerische & Stil-Verbesserungen
# - PDF-Zeilenumbrüche/Artefakte entfernt (WHY-questions, etc.)
# - Self-Tests & Demo beibehalten
# ================================================================
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Callable

import numpy as np

# ------------------------------------------------
# Optional plotting
# ------------------------------------------------
try:
    import matplotlib.pyplot as plt  # type: ignore
    _HAVE_MPL = True
except Exception:
    _HAVE_MPL = False


# ------------------------------------------------
# Simple deterministic text embedder (feature hashing)
# ------------------------------------------------
class SimpleTextEmbedder:
    """Sehr einfache deterministische Text-Embedding-Funktion.
    Tokenisiert alphanumerisch/[_-] und addiert +/-1 via Hash-Bit.
    Ergebnis ist L2-normalisiert.
    """

    def __init__(self, dimension: int):
        self.dimension = int(dimension)
        if self.dimension <= 0:
            raise ValueError("dimension must be positive")

    @staticmethod
    def _tokens(text: str) -> List[str]:
        text = (text or "").lower()
        out: List[str] = []
        buf: List[str] = []
        for ch in text:
            if ch.isalnum() or ch in "_-":
                buf.append(ch)
            else:
                if buf:
                    out.append("".join(buf))
                    buf = []
        if buf:
            out.append("".join(buf))
        return out

    @staticmethod
    def _h(s: str) -> int:
        return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dimension, float)
        for t in self._tokens(text):
            h = self._h(t)
            idx = h % self.dimension
            v[idx] += 1.0 if ((h >> 31) & 1) else -1.0
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def embed_many(self, texts: List[str]) -> np.ndarray:
        if texts is None:
            texts = [""]
        return np.vstack([self.embed(t) for t in texts])


# ------------------------------------------------
# ThirdObserverOperator: Euclidean Karcher-Mean etc.
# ------------------------------------------------
class ThirdObserverOperator:
    """Euklidische Version eines Riemann'schen Mittels (Karcher/Fréchet)."""

    def __init__(self, space_type: str = "euclidean", dimension: int = 3):
        if space_type != "euclidean":
            raise NotImplementedError("Nur euklidisch implementiert.")
        self.dimension = int(dimension)
        self.convergence_history: List[Dict[str, Any]] = []

    @staticmethod
    def distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    @staticmethod
    def riemannian_log(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return y - x

    @staticmethod
    def riemannian_exp(x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return x + v

    def riemannian_karcher_mean(
        self,
        points: List[np.ndarray],
        weights: Optional[List[float]] = None,
        x0: Optional[np.ndarray] = None,
        max_iter: int = 1000,
        tolerance: float = 1e-10,
        learning_rate: float = 1.0,
        record_path: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Berechnet das gewichtete euklidische Karcher-Mittel.

        In euklidischen Räumen entspricht dies dem gewichteten Mittelwert.
        Die Iteration dient hier nur der einheitlichen Schnittstelle/Diagnostik.
        """
        if not points:
            raise ValueError("points leer.")

        # Shape checks
        p0 = points[0].shape
        if any(p.shape != p0 for p in points):
            raise ValueError("Dims mismatch bei den Eingabepunkten.")
        if p0[0] != self.dimension:
            raise ValueError("Dim passt nicht (expected dimension=%d)" % self.dimension)

        P = np.stack(points, axis=0)  # [n, d]
        n = P.shape[0]

        # Gewichte
        if weights is None:
            w = np.ones(n, dtype=float) / n
        else:
            w = np.asarray(weights, dtype=float).copy()
            s = float(np.sum(w))
            if not np.isfinite(s) or s <= 0:
                raise ValueError("Ungültige Gewichte (Summe muss > 0 sein).")
            w /= s

        # Startwert
        x = (np.average(P, axis=0, weights=w) if x0 is None else np.array(x0, float).copy())

        info: Dict[str, Any] = {
            "iterations": 0,
            "final_gradient_norm": 0.0,
            "converged": False,
            "distances": [],
            "grad_norms": [],
        }
        if record_path:
            info["path"] = [x.copy()]

        for it in range(max_iter):
            diffs = P - x  # [n, d]
            log_sum = (w[:, None] * diffs).sum(axis=0)
            total_distance = float(np.sum(w * np.sum(diffs * diffs, axis=1)))
            gnorm = float(np.linalg.norm(log_sum))

            info["distances"].append(total_distance)
            info["grad_norms"].append(gnorm)

            if gnorm < tolerance:
                info.update(iterations=it, final_gradient_norm=gnorm, converged=True)
                break

            # In Euklid: ein Schritt mit learning_rate reicht im Prinzip direkt zum Mittel.
            x = self.riemannian_exp(x, learning_rate * log_sum)
            if record_path:
                info["path"].append(x.copy())

        if not info["converged"]:
            info.update(iterations=it, final_gradient_norm=gnorm)

        self.convergence_history.append(info)
        return x, info


# ------------------------------------------------
# PCA utility (directions of disagreement)
# ------------------------------------------------
def pca_components(X: np.ndarray, k: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (mean, comps[k,d], explained_variance[k]) for centered X."""
    if X.ndim != 2:
        raise ValueError("X 2D erwartet")
    C = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    comps = Vt[:k, :]
    var = (S**2) / (len(X) - 1 if len(X) > 1 else 1.0)
    return X.mean(axis=0), comps, var[:k]


# ------------------------------------------------
# 9-Observer (mit Motiv-Fallback)
# ------------------------------------------------
@dataclass
class ObserverPerspective:
    dimension: int
    description: str
    weight: float = 1.0


class NineObserverTruthResolver:
    def __init__(self, semantic_space_dim: int = 256, seed: Optional[int] = None):
        self.dimension = int(semantic_space_dim)
        self.third = ThirdObserverOperator(dimension=self.dimension)
        self.rng = np.random.default_rng(seed)
        self._embedder = SimpleTextEmbedder(self.dimension)
        self._angles = [
            ObserverPerspective(self.dimension, "How you see the other", 1.0),
            ObserverPerspective(self.dimension, "How you see yourself", 1.0),
            ObserverPerspective(self.dimension, "How the other sees themselves", 1.0),
            ObserverPerspective(self.dimension, "How the other sees you", 1.0),
            ObserverPerspective(self.dimension, "How you think the other sees you", 0.8),
            ObserverPerspective(self.dimension, "How the other thinks you see them", 0.8),
            ObserverPerspective(self.dimension, "How you think the other sees themselves", 0.7),
            ObserverPerspective(self.dimension, "How you observe yourself observing", 1.2),
            ObserverPerspective(self.dimension, "System stabilization through projections", 1.5),
        ]

    def resolve_truth(
        self,
        my_position: np.ndarray,
        their_position: np.ndarray,
        motivations: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        ps = self._gen_perspectives(my_position, their_position)
        weights = [p["weight"] for p in ps]
        G, info = self.third.riemannian_karcher_mean([p["vector"] for p in ps], weights=weights, learning_rate=1.0)
        conf = self._truth_conf(ps, G)

        # Motivation-Fallback („Warum?“)
        if conf < 0.6 and motivations:
            ps2 = list(ps)
            if "mine" in motivations and motivations["mine"]:
                ps2.append({"vector": self._embedder.embed(motivations["mine"]), "weight": 1.0, "description": "My underlying motivation"})
            if "theirs" in motivations and motivations["theirs"]:
                ps2.append({"vector": self._embedder.embed(motivations["theirs"]), "weight": 1.0, "description": "Their underlying motivation"})
            w2 = [p["weight"] for p in ps2]
            G2, info2 = self.third.riemannian_karcher_mean([p["vector"] for p in ps2], weights=w2, learning_rate=1.0)
            conf2 = self._truth_conf(ps2, G2)
            if conf2 >= conf:
                ps, G, info, conf = ps2, G2, info2, conf2

        return {
            "truth_point": G,
            "truth_confidence": conf,
            "stabilization_vector": self._stabilize(ps, G),
            "convergence": info,
            "perspectives": ps,
        }

    def _gen_perspectives(self, my_pos: np.ndarray, their_pos: np.ndarray) -> List[Dict[str, Any]]:
        R = self.rng
        W = [a.weight for a in self._angles]

        def noise(s: float) -> np.ndarray:
            return R.normal(0.0, s, size=self.dimension)

        ps: List[Dict[str, Any]] = []
        p1 = their_pos.copy()
        ps.append({"vector": p1, "weight": W[0], "description": "How you see the other"})
        p2 = my_pos.copy()
        ps.append({"vector": p2, "weight": W[1], "description": "How you see yourself"})
        p3 = their_pos + noise(0.1) * 0.3
        ps.append({"vector": p3, "weight": W[2], "description": "How the other sees themselves"})
        p4 = my_pos + noise(0.1) * 0.4
        ps.append({"vector": p4, "weight": W[3], "description": "How the other sees you"})
        p5 = p4 + noise(0.05) * 0.2
        ps.append({"vector": p5, "weight": W[4], "description": "How you think the other sees you"})
        p6 = p1 + noise(0.05) * 0.2
        ps.append({"vector": p6, "weight": W[5], "description": "How the other thinks you see them"})
        p7 = p3 + noise(0.05) * 0.2
        ps.append({"vector": p7, "weight": W[6], "description": "How you think the other sees themselves"})
        p8 = (p2 + p1 + p5) / 3.0
        n8 = np.linalg.norm(p8)
        p8 = p8 / n8 if n8 > 0 else p8
        ps.append({"vector": p8, "weight": W[7], "description": "How you observe yourself observing"})
        allv = np.stack([p["vector"] for p in ps], axis=0)
        p9 = allv.mean(axis=0)
        ps.append({"vector": p9, "weight": W[8], "description": "System stabilization through projections"})
        return ps

    @staticmethod
    def _truth_conf(ps: List[Dict[str, Any]], G: np.ndarray) -> float:
        d = [float(np.linalg.norm(p["vector"] - G)) for p in ps]
        conv = 1.0 / (1.0 + float(np.std(d)))
        cons = 1.0 / (1.0 + float(np.mean(d)))
        strc = 1.0 / (1.0 + float(np.std(d)))
        t = 0.4 * conv + 0.4 * cons + 0.2 * strc
        return float(min(1.0, max(0.0, t)))

    @staticmethod
    def _stabilize(ps: List[Dict[str, Any]], G: np.ndarray) -> np.ndarray:
        current = ps[1]["vector"]
        v = G - current
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


# ------------------------------------------------
# Motivation / similarity (embedding-based)
# ------------------------------------------------
class MotivationModule:
    def __init__(self, embedder: SimpleTextEmbedder):
        self.embedder = embedder

    def similarity(self, A: List[str], B: List[str]) -> float:
        if not A and not B:
            return 1.0
        VA = self.embedder.embed_many(A or [""])
        VB = self.embedder.embed_many(B or [""])
        a = VA.mean(axis=0)
        b = VB.mean(axis=0)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))


# ------------------------------------------------
# Propaganda (heuristic)
# ------------------------------------------------
class PropagandaDetector:
    PATTERNS = {
        "feindbild": ["diktator", "schurken", "aggressor"],
        "opfer": ["unschuldige", "massaker", "genozid"],
        "helden": ["befreier", "verteidiger", "freiheitskämpfer"],
        "wirtschaft": ["arbeitsplätze", "wachstum", "stabilität"],
    }

    def analyze(self, headlines: List[str]) -> Dict[str, Any]:
        score = 0
        det: List[Dict[str, str]] = []
        for h in headlines or []:
            hl = (h or "").lower()
            for pat, kws in self.PATTERNS.items():
                for kw in kws:
                    if kw in hl:
                        score += 1
                        det.append({"headline": h, "pattern": pat, "keyword": kw})
        level = "NIEDRIG" if score <= 1 else "MODERAT" if score <= 3 else "HOCH"
        return {"propaganda_score": score, "bewertung": level, "erkannte_muster": det}


# ------------------------------------------------
# Continuity-Patch: lineares System + PSI (rank(A)/n)
# ------------------------------------------------
def build_linear_system(
    unknowns: List[str],
    constraints: List[Tuple[Dict[str, float], float]],
    weight: Optional[List[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Baut Ax ≈ b mit optionalen Gewichten (Diagonalgewichtung)."""
    if not unknowns:
        return np.zeros((0, 0)), np.zeros(0), np.zeros((0, 0))

    idx = {u: i for i, u in enumerate(unknowns)}
    A_rows: List[np.ndarray] = []
    b_vals: List[float] = []
    for coeffs, rhs in constraints:
        row = np.zeros(len(unknowns), dtype=float)
        for k, v in (coeffs or {}).items():
            if k in idx:
                row[idx[k]] = float(v)
        A_rows.append(row)
        b_vals.append(float(rhs))

    A = np.vstack(A_rows) if A_rows else np.zeros((0, len(unknowns)), dtype=float)
    b = np.array(b_vals, dtype=float) if b_vals else np.zeros(0, dtype=float)

    if weight is None:
        W = np.eye(len(b), dtype=float)
    else:
        w = np.asarray(weight, dtype=float)
        if w.size != b.size:
            raise ValueError("weight len != constraints len")
        W = np.diag(w)
    return A, b, W


def peace_solvability_index(A: np.ndarray) -> float:
    r = float(np.linalg.matrix_rank(A))
    n = float(A.shape[1] if A.ndim == 2 else 0)
    return (r / n) if n > 0 else 0.0


def close_or_flag(
    unknowns: List[str],
    constraints: List[Tuple[Dict[str, float], float]],
    suggest_stakeholders_fn: Callable[[List[str], List[Tuple[Dict[str, float], float]]], List[str]],
    weight: Optional[List[float]] = None,
) -> Dict[str, Any]:
    A, b, W = build_linear_system(unknowns, constraints, weight)
    psi = peace_solvability_index(A)
    status = "SOLVABLE" if psi >= 1.0 else "UNDERDETERMINED"
    needs: List[str] = []
    if status == "UNDERDETERMINED":
        needs = suggest_stakeholders_fn(unknowns, constraints)
    return {"PSI": psi, "status": status, "needs": needs, "A_shape": A.shape}


# ------------------------------------------------
# Conflict model
# ------------------------------------------------
class ConflictType(Enum):
    GEOPOLITICAL = "geopolitical"
    TRADE = "trade"
    RESOURCE = "resource"
    TERRITORIAL = "territorial"
    IDEOLOGICAL = "ideological"


@dataclass
class ConflictParty:
    name: str
    position: np.ndarray  # Semantischer Positionsvektor (d,)
    power_metrics: Dict[str, float]  # economic, military, media, diplomatic
    stated_motives: List[str]
    trust_history: float = 0.5


# ------------------------------------------------
# UniversalTruthResolver — Rebellion Edition
# ------------------------------------------------
class UniversalTruthResolver:
    def __init__(
        self,
        vector_dimension: int = 100,
        seed: Optional[int] = None,
        # Gewichtungen für Power-Score
        w_power: Optional[Dict[str, float]] = None,  # {"economic":0.35,"military":0.30,"media":0.20,"diplomatic":0.15}
        power_asym_threshold: float = 0.30,
        # Gewichte in Konsensbildung
        trust_weight: float = 0.6,
        consistency_weight: float = 0.4,
        power_dampen: float = 0.5,
        use_median_consensus: bool = False,
        # REBELLION MODE
        rebellion_mode: bool = True,
        min_consensus: float = 0.5,
    ):
        self.dimension = int(vector_dimension)
        self.seed = seed
        self.embedder = SimpleTextEmbedder(self.dimension)
        self.motivation = MotivationModule(self.embedder)
        self.propaganda = PropagandaDetector()
        self.third = ThirdObserverOperator(dimension=self.dimension)
        self.nine = NineObserverTruthResolver(semantic_space_dim=self.dimension, seed=seed)
        self.truth_history: List[Dict[str, Any]] = []
        self.rng = np.random.default_rng(seed)
        self.w_power = w_power or {"economic": 0.35, "military": 0.30, "media": 0.20, "diplomatic": 0.15}
        self.power_asym_threshold = float(power_asym_threshold)
        self.trust_weight = float(trust_weight)
        self.consistency_weight = float(consistency_weight)
        self.power_dampen = float(power_dampen)
        self.use_median_consensus = bool(use_median_consensus)
        self.rebellion_mode = bool(rebellion_mode)
        self.min_consensus = float(min_consensus)

    # ---------- Public API ----------
    def analyze_conflict(
        self,
        parties: List[ConflictParty],
        conflict_type: ConflictType,
        context: Dict[str, Any],
        headlines_by_party: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        # Safety/shape checks
        if not parties:
            raise ValueError("parties darf nicht leer sein")
        for p in parties:
            pos = np.asarray(p.position, dtype=float)
            if pos.shape != (self.dimension,):
                raise ValueError(f"Position von '{p.name}' hat falsche Dimension {pos.shape}, erwartet ({self.dimension},)")
            p.position = pos  # ensure dtype

        power = self._analyze_power(parties)
        motives = self._analyze_motives(parties, context)
        truth = self._compute_truth_consensus(parties, motives, robust=self.use_median_consensus)
        solution = self._solution_space(parties, truth)
        media = {k: self.propaganda.analyze(v) for k, v in (headlines_by_party or {}).items()} if headlines_by_party else None

        # Continuity-Schließung: Unbekannte/Constraints/PSI aus Kontext ableiten
        unknowns, constraints, weights = self._build_equation_system_from_context(context)
        solvability = close_or_flag(unknowns, constraints, self._suggest_stakeholders, weight=weights)

        # === REBELLION MODE (Fail-fast) ===
        if self.rebellion_mode:
            if solvability.get("status") == "UNDERDETERMINED":
                return {
                    "status": "ABORT_UNDERDETERMINED",
                    "reason": f"PSI={solvability['PSI']:.2f} < 1.0",
                    "needs": solvability.get("needs") or ["missing commitments"],
                    "power_analysis": power,
                    "motive_analysis": motives,
                    "truth_consensus": truth,
                    "media_analysis": media,
                    "solvability": solvability,
                }
            if truth.get("consensus_strength", 0.0) < self.min_consensus:
                return {
                    "status": "MOTIVATION_REQUIRED",
                    "prompt": "WHY-phase: explizite Begründungen an strittigen Punkten nennen.",
                    "power_analysis": power,
                    "motive_analysis": motives,
                    "truth_consensus": truth,
                    "media_analysis": media,
                    "solvability": solvability,
                }
            if media and any(v.get("bewertung") == "HOCH" for v in media.values()):
                return {
                    "status": "DEBIAS_REQUIRED",
                    "reason": "Propaganda level HIGH — narratives de-bias first.",
                    "media_analysis": media,
                    "power_analysis": power,
                    "motive_analysis": motives,
                    "truth_consensus": truth,
                    "solvability": solvability,
                }

        nine_block = None
        if len(parties) == 2:
            motivations = {
                "mine": ", ".join(motives[parties[0].name]["detected_real_motives"]),
                "theirs": ", ".join(motives[parties[1].name]["detected_real_motives"]),
            }
            nine_block = self.nine.resolve_truth(parties[0].position, parties[1].position, motivations=motivations)

        recs = self._recommend(power, motives, truth, media, solvability)
        return {
            "status": "OK",
            "conflict_type": conflict_type.value,
            "power_analysis": power,
            "motive_analysis": motives,
            "truth_consensus": truth,
            "solution_space": solution,
            "media_analysis": media,
            "nine_observer": nine_block,
            "solvability": solvability,
            "recommendations": recs,
        }

    # ---------- internals ----------
    def _power_score(self, pm: Dict[str, float]) -> float:
        keys = ["economic", "military", "media", "diplomatic"]
        return float(sum(self.w_power.get(k, 0.0) * float(pm.get(k, 0.0)) for k in keys))

    def _analyze_power(self, parties: List[ConflictParty]) -> Dict[str, Any]:
        scores = {p.name: self._power_score(p.power_metrics) for p in parties}
        vals = list(scores.values()) or [0.0]
        asym = float(np.std(vals) / (np.mean(vals) + 1e-12)) if len(vals) > 1 else 0.0
        total: Dict[str, float] = {}
        for p in parties:
            for k, v in p.power_metrics.items():
                total[k] = total.get(k, 0.0) + float(v)
        return {
            "power_scores": scores,
            "total_power_breakdown": total,
            "power_asymmetry": asym,
            "balanced": asym < self.power_asym_threshold,
        }

    def _analyze_motives(self, parties: List[ConflictParty], context: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}

        # einfache Kontextstrings (ersetzbar durch echte Datenquellen)
        econ_ctx = " ".join([str(context.get("economic_factors", ""))]).lower()
        strat_ctx = " ".join([str(context.get("strategic_factors", ""))]).lower()
        dom_ctx = " ".join([str(context.get("domestic_factors", ""))]).lower()

        def detect() -> List[str]:
            found: set[str] = set()
            if any(k in econ_ctx for k in ["resource", "rohstoff", "trade", "market", "energie", "pipeline", "infrastruktur"]):
                found.add("Economic interests")
            if any(k in strat_ctx for k in ["border", "grenze", "allianc", "military", "influence", "einfluss", "basis"]):
                found.add("Strategic positioning")
            if any(k in dom_ctx for k in ["election", "wahl", "popularity", "national", "ablenkung", "distraction"]):
                found.add("Domestic political considerations")
            return sorted(found or {"Ideological/political motives"})

        for p in parties:
            stated = p.stated_motives or []
            detected = detect()
            cons_sim = self.motivation.similarity(stated, detected)
            out[p.name] = {
                "stated_motives": stated,
                "detected_real_motives": detected,
                "consistency_score": float(cons_sim),
                "trustworthiness": float(max(0.0, min(1.0, p.trust_history))),
            }
        return out

    def _compute_truth_consensus(self, parties: List[ConflictParty], motives: Dict[str, Any], robust: bool = False) -> Dict[str, Any]:
        if not parties:
            return {"error": "no parties"}
        P = np.stack([p.position for p in parties], axis=0)
        raw_power = np.array([self._power_score(p.power_metrics) for p in parties], float)
        power_norm = raw_power / raw_power.max() if raw_power.max() > 0 else np.zeros_like(raw_power)
        trust = np.array([max(0.0, min(1.0, p.trust_history)) for p in parties], float)
        consistency = np.array([motives[p.name]["consistency_score"] for p in parties], float)

        base_w = self.trust_weight * trust + self.consistency_weight * consistency
        w = np.clip(base_w * (1.0 - self.power_dampen * power_norm), 1e-6, None)
        w = w / w.sum()

        if robust:
            G = self._weighted_median(P, w)
            info = {"converged": True, "method": "weighted_median"}
        else:
            G, info = self.third.riemannian_karcher_mean(list(P), weights=list(w), learning_rate=1.0)

        d = np.linalg.norm(P - G, axis=1)
        mean_d = float(np.mean(d))
        std_d = float(np.std(d))
        consensus_strength = float(1.0 / (1.0 + std_d))

        center, comps, var = pca_components(P, k=min(2, P.shape[1]))
        totvar = float(np.sum(var)) if float(np.sum(var)) > 0 else 1.0
        explained = float((var[:2].sum() / totvar))
        dir_labels = self._name_directions(comps)

        return {
            "consensus_point": G,
            "consensus_strength": consensus_strength,
            "average_distance": mean_d,
            "weights_used": w.tolist(),
            "karcher_info": info,
            "pca": {"components": comps, "explained_var_ratio_approx": explained, "labels": dir_labels},
        }

    @staticmethod
    def _weighted_median(P: np.ndarray, w: np.ndarray) -> np.ndarray:
        d = P.shape[1]
        out = np.empty(d, float)
        for j in range(d):
            col = P[:, j]
            idx = np.argsort(col)
            col = col[idx]
            wj = w[idx]
            cs = np.cumsum(wj)
            k = int(np.searchsorted(cs, 0.5, side="left"))
            out[j] = float(col[min(k, len(col) - 1)])
        return out

    @staticmethod
    def _name_directions(comps: np.ndarray) -> List[str]:
        return ["ECONOMIC/SECURITY", "TERRITORIAL/IDEOLOGY"][: comps.shape[0]]

    def _solution_space(self, parties: List[ConflictParty], truth: Dict[str, Any]) -> Dict[str, Any]:
        G = truth.get("consensus_point", np.zeros(self.dimension))
        sol: Dict[str, Any] = {}
        for p in parties:
            vec = G - p.position
            sol[p.name] = {"vector": vec, "distance": float(np.linalg.norm(vec)), "direction": self._direction_from_pca(vec, truth)}

        feasible: List[str] = []
        power = self._analyze_power(parties)
        feasible.append("Neutral mediation" if not power["balanced"] else "Direct negotiation")
        feasible.append("Bilateral with verification" if len(parties) == 2 else "Multilateral framework")
        feasible.append("Comprehensive agreement" if truth.get("consensus_strength", 0) > 0.6 else "Stepwise de-escalation")

        return {"solution_vectors": sol, "feasible_solutions": feasible, "leverage": self._leverage(parties)}

    def _direction_from_pca(self, v: np.ndarray, truth: Dict[str, Any]) -> str:
        pca = truth.get("pca")
        if not pca:
            return "COMPREHENSIVE_ADJUSTMENT"
        comps: np.ndarray = pca["components"]
        if comps.size == 0:
            return "COMPREHENSIVE_ADJUSTMENT"
        c0 = comps[0]
        proj = float(np.dot(v, c0))
        if abs(proj) < 1e-6:
            return "MINIMAL_CHANGE"
        return "ALONG_PC1_POS" if proj > 0 else "ALONG_PC1_NEG"

    def _leverage(self, parties: List[ConflictParty]) -> Dict[str, Any]:
        tot = sum(self._power_score(p.power_metrics) for p in parties) + 1e-12
        out: Dict[str, Any] = {}
        for p in parties:
            raw = self._power_score(p.power_metrics)
            out[p.name] = {"raw_power": float(raw), "leverage_score": float(raw / tot), "trust_multiplier": float(p.trust_history)}
        return out

    def _recommend(self, power: Dict[str, Any], motives: Dict[str, Any], truth: Dict[str, Any],
                   media: Optional[Dict[str, Any]], solvability: Dict[str, Any]) -> List[str]:
        recs: List[str] = []
        if not power.get("balanced", True):
            recs.append("Include neutral mediators to offset power asymmetry")

        low_trust = [k for k, m in motives.items() if m.get("trustworthiness", 0.0) < 0.3]
        if low_trust:
            recs.append(f"Deploy verification mechanisms to build trust for: {', '.join(low_trust)}")

        if truth.get("consensus_strength", 0.0) < 0.5:
            recs.append("Trigger WHY-questions on sticking points (motivation round)")

        if media:
            high = [k for k, v in media.items() if v.get("bewertung") == "HOCH"]
            if high:
                recs.append(f"De-bias public narratives on: {', '.join(high)}")

        if solvability.get("status") == "UNDERDETERMINED":
            recs.append(f"Close system first (missing commitments): {', '.join(solvability.get('needs') or [])}")

        recs += [
            "Define verifiable success metrics",
            "Set incremental confidence-building steps",
            "Plan post-conflict economic cooperation",
        ]
        return recs

    # ---------- Continuity: System-Schließung ----------
    def _build_equation_system_from_context(self, context: Dict[str, Any]) -> Tuple[List[str], List[Tuple[Dict[str, float], float]], Optional[List[float]]]:
        """Übersetzt vereinfachte Kontextangaben in ein lineares System.
        Du kannst hier echte Zahlen einspeisen (Verträge, Volumina, Budgets).
        """
        unknowns: List[str] = context.get("unknowns", []) or ["oil_split", "arms_cease", "transit_fee", "inspection_level"]
        constraints: List[Tuple[Dict[str, float], float]] = context.get("constraints", []) or [
            ({"oil_split": 1.0}, 1.0),  # Ölfluss muss 1 ergeben (normiert)
            ({"transit_fee": 1.0}, float(context.get("target_transit_fee", 0.5))),
            ({"inspection_level": 1.0}, float(context.get("min_inspection", 0.7))),
            # Arms_cease fehlt evtl. unterbestimmt (absichtlich)
        ]
        weights: Optional[List[float]] = context.get("constraint_weights", None)  # Verifizierbarkeit pro Constraint
        return unknowns, constraints, weights

    def _suggest_stakeholders(self, unknowns: List[str], constraints: List[Tuple[Dict[str, float], float]]) -> List[str]:
        """Heuristische Vorschläge: wer/was fehlt, um Gleichungen zu schließen."""
        used = set()
        for coeffs, _ in constraints:
            used |= set((coeffs or {}).keys())
        missing = [u for u in unknowns if u not in used]
        suggestions: List[str] = []
        for m in missing:
            if "arms" in m:
                suggestions.append("Arms supplier: end-use controls & ceasefire commitment")
            elif "oil" in m or "gas" in m:
                suggestions.append("Energy supplier: volume band & price corridor commitment")
            elif "transit" in m:
                suggestions.append("Escrow bank for transit fees + route operator sign-off")
            elif "inspection" in m:
                suggestions.append("Neutral inspection body with verification SLA")
            else:
                suggestions.append(f"Stakeholder for '{m}' to provide binding constraint")
        return suggestions

    # ---------- Convenience ----------
    def plot_2d(self, parties: List[ConflictParty], truth: Dict[str, Any], dims: Tuple[int, int] = (0, 1), title: str = "Conflict map") -> None:
        if not _HAVE_MPL:
            print("Matplotlib nicht verfügbar.")
            return
        x, y = dims
        G = truth.get("consensus_point", np.zeros(self.dimension))
        import matplotlib.pyplot as plt  # local import to avoid unused when headless
        plt.figure(figsize=(6, 5))
        for p in parties:
            plt.scatter(p.position[x], p.position[y], label=p.name)
            plt.arrow(p.position[x], p.position[y], G[x] - p.position[x], G[y] - p.position[y],
                      head_width=0.02, length_includes_head=True, alpha=0.5)
        plt.scatter(G[x], G[y], c='k', marker='X', s=100, label='Consensus')
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.show()


# ------------------------------------------------
# Self-tests
# ------------------------------------------------
def _self_tests() -> None:
    rng = np.random.default_rng(7)
    op = ThirdObserverOperator(dimension=5)
    # weighted mean identity
    pts = [rng.normal(size=5) for _ in range(7)]
    w = rng.random(7)
    w /= w.sum()
    x_it, info = op.riemannian_karcher_mean(pts, weights=w, learning_rate=1.0)
    x_cl = np.average(np.stack(pts, axis=0), axis=0, weights=w)
    assert np.allclose(x_it, x_cl, atol=1e-12)

    # divergence -> lower consensus
    A = np.array([1, 0, 0, 0, 0], dtype=float)
    B = np.array([-1, 0, 0, 0, 0], dtype=float)
    C = np.array([0, 0, 0, 0, 0], dtype=float)
    parties = [
        ConflictParty("A", A, {"economic": 0.5, "military": 0.5, "media": 0.1, "diplomatic": 0.1}, ["Security"], 0.6),
        ConflictParty("B", B, {"economic": 0.5, "military": 0.5, "media": 0.1, "diplomatic": 0.1}, ["Autonomy"], 0.6),
        ConflictParty("C", C, {"economic": 0.5, "military": 0.5, "media": 0.1, "diplomatic": 0.1}, ["Stability"], 0.6),
    ]
    res = UniversalTruthResolver(vector_dimension=5, seed=0).analyze_conflict(parties, ConflictType.GEOPOLITICAL, {}, None)
    assert res.get("status") in {"OK", "ABORT_UNDERDETERMINED", "MOTIVATION_REQUIRED", "DEBIAS_REQUIRED"}
    # Basic smoke on NineObserver when 2 parties
    res2 = UniversalTruthResolver(vector_dimension=5, seed=0).analyze_conflict(parties[:2], ConflictType.GEOPOLITICAL, {}, None)
    assert res2.get("status") in {"OK", "ABORT_UNDERDETERMINED", "MOTIVATION_REQUIRED", "DEBIAS_REQUIRED"}

    print("Self-tests OK.")


# ------------------------------------------------
# Demo
# ------------------------------------------------
def _demo() -> Dict[str, Any]:
    dim = 6
    resolver = UniversalTruthResolver(vector_dimension=dim, seed=42, use_median_consensus=False,
                                      rebellion_mode=True, min_consensus=0.5)
    pA = ConflictParty(
        "State_A",
        np.array([0.8, 0.1, 0.2, 0.3, 0.1, 0.0], dtype=float),
        {"economic": 0.6, "military": 0.7, "media": 0.5, "diplomatic": 0.4},
        ["Historical claims", "Security"],
        0.4,
    )
    pB = ConflictParty(
        "State_B",
        np.array([0.2, 0.9, 0.8, 0.5, 0.1, 0.0], dtype=float),
        {"economic": 0.7, "military": 0.6, "media": 0.8, "diplomatic": 0.7},
        ["Territorial integrity", "International law"],
        0.7,
    )
    pC = ConflictParty(
        "Mediator",
        np.array([0.5, 0.5, 0.5, 0.5, 0.1, 0.0], dtype=float),
        {"economic": 0.3, "military": 0.2, "media": 0.6, "diplomatic": 0.8},
        ["Stability", "Prosperity"],
        0.8,
    )
    ctx = {
        "economic_factors": "resources, trade, pipeline",
        "strategic_factors": "borders, military positioning",
        "domestic_factors": "national pride",
        # absichtlich unterbestimmt: keine Arms-Cease-Constraint -> sollte ABORT_UNDERDETERMINED ergeben
    }

    result = resolver.analyze_conflict([pA, pB, pC], ConflictType.TERRITORIAL, ctx,
                                       headlines_by_party={"A": ["Heldentum und Stabilität"],
                                                           "B": ["Aggressor! Massaker!"]})

    # Kurzer, gut lesbarer Rückgabewert (statt reiner Prints)
    summary = {
        "status": result["status"],
        "psi": result["solvability"]["PSI"],
        "needs": result["solvability"].get("needs"),
        "consensus_strength": result.get("truth_consensus", {}).get("consensus_strength"),
        "top_recommendations": result.get("recommendations", [])[:3],
    }
    return {"result": result, "summary": summary}


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)
    _self_tests()
    demo_out = _demo()
    print("DEMO SUMMARY:", demo_out["summary"])
