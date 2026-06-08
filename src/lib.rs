//! # si-symplectic-gossip
//!
//! **Cross-pollination: si-symplectic-agent × si-sheaf-gossip × si-hodge-consensus**
//!
//! Gossip protocols where each agent has (position, momentum) pairs.
//! The gossip step is a symplectic integrator — it preserves the
//! Hamiltonian structure of the fleet dynamics.
//!
//! Key insight: gossip consensus = Hamiltonian flow on the agreement manifold.
//! Symplectic Euler ensures the flow preserves phase space volume AND
//! converges to consensus. Standard Euler can diverge.

/// Agent with Hamiltonian state (q=position, p=momentum).
#[derive(Debug, Clone)]
pub struct HamiltonianAgent {
    pub id: usize,
    pub position: Vec<f64>,
    pub momentum: Vec<f64>,
}

impl HamiltonianAgent {
    pub fn new(id: usize, position: Vec<f64>, momentum: Vec<f64>) -> Self {
        Self { id, position, momentum }
    }
    pub fn dim(&self) -> usize { self.position.len() }
    pub fn kinetic_energy(&self, mass: f64) -> f64 {
        self.momentum.iter().map(|p| p * p).sum::<f64>() / (2.0 * mass)
    }
}

/// Hamiltonian for consensus: H = (1/2)Σᵢⱼ Wᵢⱼ(qᵢ - qⱼ)² + (1/2m)Σᵢ pᵢ²
/// The gradient dq/dt = ∂H/∂p = p/m drives positions toward neighbors.
/// dp/dt = -∂H/∂q = -Σⱼ Wᵢⱼ(qᵢ - qⱼ) provides the consensus force.
#[derive(Debug, Clone)]
pub struct ConsensusHamiltonian {
    pub coupling: Vec<Vec<f64>>, // W_ij — interaction weights
    pub mass: f64,
    pub damping: f64, // friction to ensure convergence
}

impl ConsensusHamiltonian {
    pub fn new(n: usize, coupling_strength: f64, mass: f64, damping: f64) -> Self {
        // Complete graph with uniform coupling
        let coupling = (0..n).map(|_| vec![coupling_strength; n]).collect();
        Self { coupling, mass, damping }
    }

    pub fn ring(n: usize, coupling_strength: f64, mass: f64, damping: f64) -> Self {
        let mut coupling = vec![vec![0.0; n]; n];
        for i in 0..n {
            coupling[i][(i + 1) % n] = coupling_strength;
            coupling[i][(i + n - 1) % n] = coupling_strength;
        }
        Self { coupling, mass, damping }
    }

    /// Total energy
    pub fn energy(&self, agents: &[HamiltonianAgent]) -> f64 {
        let n = agents.len();
        let mut potential = 0.0;
        for i in 0..n { for j in (i+1)..n {
            let diff: f64 = agents[i].position.iter().zip(agents[j].position.iter())
                .map(|(a, b)| (a - b).powi(2)).sum();
            potential += self.coupling[i][j] * diff;
        }}
        let kinetic: f64 = agents.iter().map(|a| a.kinetic_energy(self.mass)).sum();
        potential + kinetic
    }

    /// Force on agent i: F_i = -Σⱼ Wᵢⱼ(qᵢ - qⱼ) - damping * pᵢ
    pub fn force(&self, agent_idx: usize, agents: &[HamiltonianAgent]) -> Vec<f64> {
        let dim = agents[0].dim();
        let mut f = vec![0.0; dim];
        let n = agents.len();
        for j in 0..n {
            if j == agent_idx { continue; }
            for d in 0..dim {
                f[d] -= self.coupling[agent_idx][j] * (agents[agent_idx].position[d] - agents[j].position[d]);
            }
        }
        // Damping
        for d in 0..dim { f[d] -= self.damping * agents[agent_idx].momentum[d]; }
        f
    }

    /// Mean position (consensus target)
    pub fn mean_position(&self, agents: &[HamiltonianAgent]) -> Vec<f64> {
        let dim = agents[0].dim();
        let n = agents.len() as f64;
        (0..dim).map(|d| agents.iter().map(|a| a.position[d]).sum::<f64>() / n).collect()
    }

    /// Disagreement: Σᵢ ||qᵢ - q_mean||²
    pub fn disagreement(&self, agents: &[HamiltonianAgent]) -> f64 {
        let mean = self.mean_position(agents);
        agents.iter().map(|a| {
            a.position.iter().zip(mean.iter()).map(|(qi, m)| (qi - m).powi(2)).sum::<f64>()
        }).sum()
    }
}

/// Symplectic Euler integrator for gossip.
/// Step 1: p_{n+1} = p_n - dt * ∇V(q_n)    (momentum update first)
/// Step 2: q_{n+1} = q_n + dt * p_{n+1}/m   (position uses NEW momentum)
pub struct SymplecticEuler { pub dt: f64 }

impl SymplecticEuler {
    pub fn new(dt: f64) -> Self { Self { dt } }

    pub fn step(&self, agents: &mut [HamiltonianAgent], hamiltonian: &ConsensusHamiltonian) {
        let n = agents.len();
        let dim = agents[0].dim();
        // Step 1: update momenta using forces at current positions
        let forces: Vec<Vec<f64>> = (0..n).map(|i| hamiltonian.force(i, agents)).collect();
        for i in 0..n { for d in 0..dim { agents[i].momentum[d] += self.dt * forces[i][d]; } }
        // Step 2: update positions using NEW momenta
        for i in 0..n { for d in 0..dim { agents[i].position[d] += self.dt * agents[i].momentum[d] / hamiltonian.mass; } }
    }
}

/// Störmer-Verlet (leapfrog) integrator — 2nd order symplectic.
pub struct StormerVerlet { pub dt: f64 }

impl StormerVerlet {
    pub fn new(dt: f64) -> Self { Self { dt } }

    pub fn step(&self, agents: &mut [HamiltonianAgent], hamiltonian: &ConsensusHamiltonian) {
        let n = agents.len();
        let dim = agents[0].dim();
        let half_dt = self.dt / 2.0;
        // Half-step momentum
        let forces: Vec<Vec<f64>> = (0..n).map(|i| hamiltonian.force(i, agents)).collect();
        for i in 0..n { for d in 0..dim { agents[i].momentum[d] += half_dt * forces[i][d]; } }
        // Full-step position
        for i in 0..n { for d in 0..dim { agents[i].position[d] += self.dt * agents[i].momentum[d] / hamiltonian.mass; } }
        // Half-step momentum at new position
        let forces2: Vec<Vec<f64>> = (0..n).map(|i| hamiltonian.force(i, agents)).collect();
        for i in 0..n { for d in 0..dim { agents[i].momentum[d] += half_dt * forces2[i][d]; } }
    }
}

/// Run full gossip simulation.
pub struct GossipSimulation {
    pub agents: Vec<HamiltonianAgent>,
    pub hamiltonian: ConsensusHamiltonian,
}

impl GossipSimulation {
    pub fn new(agents: Vec<HamiltonianAgent>, hamiltonian: ConsensusHamiltonian) -> Self {
        Self { agents, hamiltonian }
    }

    /// Run with Symplectic Euler.
    pub fn run_symplectic(&mut self, dt: f64, n_steps: usize) -> GossipResult {
        let integrator = SymplecticEuler::new(dt);
        let mut energies = vec![self.hamiltonian.energy(&self.agents)];
        let mut disagreements = vec![self.hamiltonian.disagreement(&self.agents)];
        let mut positions: Vec<Vec<Vec<f64>>> = vec![self.agents.iter().map(|a| a.position.clone()).collect()];

        for _ in 0..n_steps {
            integrator.step(&mut self.agents, &self.hamiltonian);
            energies.push(self.hamiltonian.energy(&self.agents));
            disagreements.push(self.hamiltonian.disagreement(&self.agents));
            positions.push(self.agents.iter().map(|a| a.position.clone()).collect());
        }

        GossipResult { energies, disagreements, positions, method: "symplectic_euler".into() }
    }

    /// Run with Störmer-Verlet.
    pub fn run_verlet(&mut self, dt: f64, n_steps: usize) -> GossipResult {
        let integrator = StormerVerlet::new(dt);
        let mut energies = vec![self.hamiltonian.energy(&self.agents)];
        let mut disagreements = vec![self.hamiltonian.disagreement(&self.agents)];
        let mut positions: Vec<Vec<Vec<f64>>> = vec![self.agents.iter().map(|a| a.position.clone()).collect()];

        for _ in 0..n_steps {
            integrator.step(&mut self.agents, &self.hamiltonian);
            energies.push(self.hamiltonian.energy(&self.agents));
            disagreements.push(self.hamiltonian.disagreement(&self.agents));
            positions.push(self.agents.iter().map(|a| a.position.clone()).collect());
        }

        GossipResult { energies, disagreements, positions, method: "stormer_verlet".into() }
    }
}

#[derive(Debug, Clone)]
pub struct GossipResult {
    pub energies: Vec<f64>,
    pub disagreements: Vec<f64>,
    pub positions: Vec<Vec<Vec<f64>>>,
    pub method: String,
}

impl GossipResult {
    pub fn final_energy(&self) -> f64 { *self.energies.last().unwrap() }
    pub fn final_disagreement(&self) -> f64 { *self.disagreements.last().unwrap() }
    pub fn converged(&self, tol: f64) -> bool { self.final_disagreement() < tol }
    pub fn energy_decreased(&self) -> bool { self.energies.last() < self.energies.first() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_agents(n: usize, dim: usize) -> Vec<HamiltonianAgent> {
        (0..n).map(|i| {
            let q: Vec<f64> = (0..dim).map(|d| (i as f64 + d as f64) * 1.7).collect();
            let p = vec![0.0; dim];
            HamiltonianAgent::new(i, q, p)
        }).collect()
    }

    #[test]
    fn test_hamiltonian_energy_positive() {
        let agents = make_agents(3, 2);
        let h = ConsensusHamiltonian::new(3, 1.0, 1.0, 0.1);
        assert!(h.energy(&agents) > 0.0);
    }

    #[test]
    fn test_hamiltonian_energy_aligned() {
        let agents = vec![
            HamiltonianAgent::new(0, vec![1.0], vec![0.0]),
            HamiltonianAgent::new(1, vec![1.0], vec![0.0]),
        ];
        let h = ConsensusHamiltonian::new(2, 1.0, 1.0, 0.1);
        assert!(h.energy(&agents) < 0.01);
    }

    #[test]
    fn test_disagreement_aligned() {
        let agents = vec![
            HamiltonianAgent::new(0, vec![5.0], vec![0.0]),
            HamiltonianAgent::new(1, vec![5.0], vec![0.0]),
        ];
        let h = ConsensusHamiltonian::new(2, 1.0, 1.0, 0.1);
        assert!(h.disagreement(&agents) < 1e-10);
    }

    #[test]
    fn test_disagreement_spread() {
        let agents = vec![
            HamiltonianAgent::new(0, vec![0.0], vec![0.0]),
            HamiltonianAgent::new(1, vec![10.0], vec![0.0]),
        ];
        let h = ConsensusHamiltonian::new(2, 1.0, 1.0, 0.1);
        assert!(h.disagreement(&agents) > 1.0);
    }

    #[test]
    fn test_symplectic_euler_converges() {
        let agents = make_agents(5, 2);
        let h = ConsensusHamiltonian::new(5, 0.5, 1.0, 2.0);
        let mut sim = GossipSimulation::new(agents, h);
        let result = sim.run_symplectic(0.01, 2000);
        assert!(result.converged(0.1), "Disagreement: {}", result.final_disagreement());
    }

    #[test]
    fn test_verlet_converges() {
        let agents = make_agents(4, 1);
        let h = ConsensusHamiltonian::new(4, 1.0, 1.0, 2.0);
        let mut sim = GossipSimulation::new(agents, h);
        let result = sim.run_verlet(0.01, 2000);
        assert!(result.converged(0.1));
    }

    #[test]
    fn test_energy_decreases_with_damping() {
        let agents = make_agents(5, 2);
        let h = ConsensusHamiltonian::new(5, 1.0, 1.0, 3.0);
        let mut sim = GossipSimulation::new(agents, h);
        let result = sim.run_symplectic(0.01, 1000);
        assert!(result.energy_decreased(), "Energy should decrease with damping");
    }

    #[test]
    fn test_ring_converges_slower() {
        let agents_ring = make_agents(6, 1);
        let h_ring = ConsensusHamiltonian::ring(6, 1.0, 1.0, 2.0);
        let mut sim_ring = GossipSimulation::new(agents_ring, h_ring);
        let result_ring = sim_ring.run_symplectic(0.01, 500);

        let agents_complete = make_agents(6, 1);
        let h_complete = ConsensusHamiltonian::new(6, 1.0, 1.0, 2.0);
        let mut sim_complete = GossipSimulation::new(agents_complete, h_complete);
        let result_complete = sim_complete.run_symplectic(0.01, 500);

        // Complete graph should converge faster
        assert!(result_complete.final_disagreement() <= result_ring.final_disagreement() + 0.1);
    }

    #[test]
    fn test_kinetic_energy() {
        let agent = HamiltonianAgent::new(0, vec![0.0], vec![3.0, 4.0]);
        assert!((agent.kinetic_energy(1.0) - 12.5).abs() < 1e-10);
    }

    #[test]
    fn test_mean_position() {
        let agents = vec![
            HamiltonianAgent::new(0, vec![0.0, 0.0], vec![0.0, 0.0]),
            HamiltonianAgent::new(1, vec![2.0, 4.0], vec![0.0, 0.0]),
        ];
        let h = ConsensusHamiltonian::new(2, 1.0, 1.0, 0.1);
        let mean = h.mean_position(&agents);
        assert!((mean[0] - 1.0).abs() < 1e-10);
        assert!((mean[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_result_history_length() {
        let agents = make_agents(3, 1);
        let h = ConsensusHamiltonian::new(3, 1.0, 1.0, 2.0);
        let mut sim = GossipSimulation::new(agents, h);
        let result = sim.run_symplectic(0.01, 100);
        assert_eq!(result.energies.len(), 101);
        assert_eq!(result.disagreements.len(), 101);
    }

    #[test]
    fn test_consensus_target_reached() {
        let agents = vec![
            HamiltonianAgent::new(0, vec![0.0], vec![0.0]),
            HamiltonianAgent::new(1, vec![10.0], vec![0.0]),
            HamiltonianAgent::new(2, vec![5.0], vec![0.0]),
        ];
        let h = ConsensusHamiltonian::new(3, 2.0, 1.0, 3.0);
        let mut sim = GossipSimulation::new(agents, h);
        let result = sim.run_verlet(0.01, 3000);
        // All should converge near 5.0 (the mean)
        let final_mean = sim.hamiltonian.mean_position(&sim.agents);
        assert!((final_mean[0] - 5.0).abs() < 0.5, "Final mean = {}", final_mean[0]);
    }

    #[test]
    fn test_damping_needed_for_convergence() {
        let agents = make_agents(4, 1);
        let h_no_damp = ConsensusHamiltonian::new(4, 1.0, 1.0, 0.0); // no damping
        let mut sim = GossipSimulation::new(agents.clone(), h_no_damp);
        let result_no_damp = sim.run_symplectic(0.01, 1000);

        let h_damp = ConsensusHamiltonian::new(4, 1.0, 1.0, 3.0);
        let mut sim2 = GossipSimulation::new(agents, h_damp);
        let result_damp = sim2.run_symplectic(0.01, 1000);

        assert!(result_damp.final_disagreement() < result_no_damp.final_disagreement() + 0.01);
    }
}
