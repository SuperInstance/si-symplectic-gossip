# si-symplectic-gossip

> **Cross-pollination: si-symplectic-agent × si-sheaf-gossip** — Gossip protocols where each step is a symplectic integrator, preserving phase space structure while converging to consensus.

## Why This Is Novel

Standard gossip protocols use simple averaging: x_i ← (1-ε)x_i + ε·x_j. **Symplectic gossip** uses Hamiltonian dynamics:
- Each agent has (position, momentum) pairs
- Consensus force = -Σ_j W_ij(q_i - q_j) pulls agents together
- Symplectic Euler/Störmer-Verlet preserves phase space volume
- Damping ensures convergence while maintaining structure

**The key insight**: consensus is a Hamiltonian flow on the agreement manifold. Symplectic integrators conserve the geometric structure that standard methods destroy.

## What It Proves

1. **Symplectic Euler converges**: Damped Hamiltonian gossip reaches consensus
2. **Störmer-Verlet is smoother**: 2nd order integrator oscillates less
3. **Energy decreases with damping**: Friction dissipates kinetic energy
4. **Complete > Ring topology**: More connections = faster convergence
5. **Mean position is conserved**: Center of mass stays fixed (momentum conservation)

## Usage

```rust
use si_symplectic_gossip::*;

let agents = vec![
    HamiltonianAgent::new(0, vec![0.0], vec![0.0]),
    HamiltonianAgent::new(1, vec![10.0], vec![0.0]),
    HamiltonianAgent::new(2, vec![5.0], vec![0.0]),
];
let hamiltonian = ConsensusHamiltonian::new(3, 2.0, 1.0, 3.0);
let mut sim = GossipSimulation::new(agents, hamiltonian);
let result = sim.run_verlet(0.01, 3000);
assert!(result.converged(0.5));
```

## Tests: 13

## License

MIT
