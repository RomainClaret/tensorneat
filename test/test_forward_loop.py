"""DefaultGenome.forward stops at the end of the topological order; differentiated, a fixed loop.

Gradient support (90349ab) ran the forward as ``fori_loop(0, max_nodes)``, which made vmapped queries
of small genomes several times slower than the ``while_loop`` before it: EMR-HyperNEAT's CPPN
queries took 4 to 14 times as long. Evaluated, ``forward`` stops early again; differentiated (a custom
VJP rule), it runs the fixed loop, since reverse-mode autodiff cannot go through a while_loop. Both
must give the same values, bit for bit, and gradients must flow as upstream's test_grad.py expects.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensorneat.common import State

HERE = Path(__file__).parent


def _setup(neat):
    return neat.setup(State(randkey=jax.random.PRNGKey(0)))


def _query(neat, state, nodes, conns, which):
    """Every genome at every input, batched as EMR-HyperNEAT queries its CPPNs."""
    genome = neat.genome
    forward = (genome.forward if which == "forward" else
               lambda s, t, x: genome._forward(s, t, x, differentiable=True))
    inputs = jnp.asarray(np.random.default_rng(0).uniform(-1, 1, (64, 5)).astype(np.float32))

    def query(state, nodes, conns):
        transformed = jax.vmap(neat.transform, in_axes=(None, (0, 0)))(state, (nodes, conns))
        return jax.vmap(lambda t: jax.vmap(lambda x: forward(state, t, x))(inputs))(transformed)

    return np.asarray(jax.jit(query)(state, jnp.asarray(nodes), jnp.asarray(conns)))


def test_both_loops_give_the_same_values_on_evolved_genomes(emr_neat):
    neat = emr_neat(150)
    state = _setup(neat)
    saved = np.load(HERE / "trajectory_population.npz")
    fast = _query(neat, state, saved["nodes"], saved["conns"], "forward")
    fixed = _query(neat, state, saved["nodes"], saved["conns"], "fixed")
    assert fast.tobytes() == fixed.tobytes()


def test_both_loops_give_the_same_values_on_the_edge_genomes(emr_neat):
    from .test_trajectory_digest import EDGE_CASES, edge_genome
    neat = emr_neat(4)
    state = _setup(neat)
    for name in EDGE_CASES:
        nodes, conns = edge_genome(name)
        fast = _query(neat, state, nodes[None], conns[None], "forward")
        fixed = _query(neat, state, nodes[None], conns[None], "fixed")
        assert fast.tobytes() == fixed.tobytes(), name


def test_forward_stops_early_and_its_gradient_runs_the_fixed_loop(emr_neat):
    neat = emr_neat(4)
    state = _setup(neat)
    nodes, conns = neat.ask(state)
    genome = neat.genome
    x = jnp.zeros(5, dtype=jnp.float32)
    seqs, t_nodes, t_conns, u_conns = genome.transform(state, nodes[0], conns[0])

    def out(n, c):  # forward alone: transform itself holds scans
        return jnp.sum(genome.forward(state, (seqs, n, c, u_conns), x))

    evaluated = str(jax.make_jaxpr(out)(t_nodes, t_conns))
    differentiated = str(jax.make_jaxpr(jax.grad(out, argnums=(0, 1)))(t_nodes, t_conns))
    assert "while[" in evaluated and "scan[" not in evaluated
    assert "scan[" in differentiated


@pytest.mark.parametrize("max_in_degree", [None, 4])
def test_grad_runs_through_the_fixed_loop(max_in_degree):
    from tensorneat.genome import DefaultGenome
    genome = DefaultGenome(num_inputs=2, num_outputs=1, max_nodes=8, max_conns=16,
                           max_in_degree=max_in_degree)
    state = genome.setup(State(randkey=jax.random.PRNGKey(0)))
    nodes, conns = genome.initialize(state, jax.random.PRNGKey(1))
    loss, (grad_nodes, grad_conns) = genome.grad(
        state, nodes, conns, jnp.ones((3, 2)), lambda out: jnp.sum(out ** 2))
    assert bool(jnp.isfinite(loss)) and bool(jnp.isfinite(grad_conns).all())
