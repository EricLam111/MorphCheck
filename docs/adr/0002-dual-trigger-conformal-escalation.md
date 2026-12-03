# Dual-Trigger Conformal Solver Escalation

To achieve zero unsafe false negatives without escalating every design to FEA, MorphCheck triggers **Solver Escalation** when either (a) the **Conformal Upper Bound** on peak von Mises stress reaches **Yield Strength**, or (b) the conformal uncertainty width exceeds an out-of-distribution threshold. This separates near-failure in-distribution geometries from unfamiliar out-of-distribution geometries while preserving finite-sample coverage guarantees.

## Considered Options

- **Yield-bound trigger only**: Misses cases where an out-of-distribution geometry has moderate predicted stress with huge uncertainty that does not yet cross yield, weakening the live OOD demo narrative.
- **Input-space parameter bounds only**: Trivial to implement as slider min/max checks, but fails to demonstrate model-layer uncertainty awareness and misses internal stress concentrations inside the parameter box.
