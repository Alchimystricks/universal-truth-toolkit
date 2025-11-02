Universal Truth & Negotiation Toolkit — Rebellion Edition (v3.1)

A Python toolkit for conflict analysis and negotiations using semantic embeddings and consensus-based truth discovery. The tool models multiple perspectives in conflicts, analyzes power asymmetries, detects propaganda in headlines, and calculates consensus points using Riemannian geometry. It features a "Rebellion Mode" for underdetermined systems and provides solution recommendations based on 9 different observer perspectives.

FEATURES:
- 9-observer perspective modeling
- Propaganda detection in headlines
- Power asymmetry analysis  
- Motivation consistency checking
- Peace Solvability Index (PSI)
- Semantic text embeddings
- Riemannian Karcher mean for consensus finding
- Conflict type classification (geopolitical, territorial, ideological, etc.)
- Media bias analysis
- Automated recommendation generation

TECHNICAL:
- Requires only NumPy (Matplotlib optional for visualizations)
- Pure Python implementation
- Deterministic embeddings via feature hashing
- Self-contained with no external dependencies

USAGE:
Basic example:
```python
from universal_truth_toolkit import UniversalTruthResolver, ConflictParty, ConflictType
import numpy as np

# Create parties with their positions and power metrics
party_a = ConflictParty(
    "Country_A",
    np.array([0.8, 0.1, 0.2, 0.3, 0.1, 0.0]),
    {"economic": 0.6, "military": 0.7, "media": 0.5, "diplomatic": 0.4},
    ["Security concerns", "Historical claims"],
    0.4
)

party_b = ConflictParty(
    "Country_B", 
    np.array([0.2, 0.9, 0.8, 0.5, 0.1, 0.0]),
    {"economic": 0.7, "military": 0.6, "media": 0.8, "diplomatic": 0.7},
    ["Territorial integrity", "International law"],
    0.7
)

# Analyze conflict
resolver = UniversalTruthResolver(vector_dimension=6, seed=42)
result = resolver.analyze_conflict(
    [party_a, party_b], 
    ConflictType.TERRITORIAL,
    {"economic_factors": "resources, trade"}
)

print(f"Status: {result['status']}")
print(f"Consensus strength: {result['truth_consensus']['consensus_strength']:.3f}")