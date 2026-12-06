"""DefaultGenome.forward walks the topological order without its input nodes, and sums in one step.

Vmapped over genomes (as EMR-HyperNEAT queries its CPPNs), every step of the loop computes a whole
node update for every lane, so the steps over input nodes, whose values the forward sets before the
loop, cost as much as real ones and changed nothing: EMR's CPPNs have 5 inputs and 1 to 5 other
nodes. The loop now walks the order without them. Evaluated with DefaultNode and DefaultConn genes
whose aggregation is sum, a node's update takes a shorter path; it must give the general path's
values bit for bit, NaN inputs and NaN weights included.
"""
import copy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensorneat.common import I_INF, State
from tensorneat.genome.gene.node import DefaultNode
from tensorneat.genome.utils import non_input_order

HERE = Path(__file__).parent
INPUTS = np.arange(5)


def _order(seqs):
    return np.asarray(non_input_order(jnp.asarray(seqs, dtype=jnp.int32), INPUTS)).tolist()


def _padded(seqs, n=10):
    return list(seqs) + [I_INF] * (n - len(seqs))


@pytest.mark.parametrize("seqs, expected", [
    (_padded([0, 1, 2, 3, 4, 5]), _padded([5])),
    (_padded([0, 1, 2, 3, 4, 7, 6, 5]), _padded([7, 6, 5])),
    (_padded([5, 0, 6, 1, 2, 3, 4, 7]), _padded([5, 6, 7])),  # inputs interleaved: never built today
    (_padded([0, 1, 2, 3, 4]), _padded([])),
    (_padded([]), _padded([])),
    (_padded([6, 5]), _padded([6, 5])),
])
def test_the_order_leaves_out_the_inputs_and_keeps_the_rest_in_place(seqs, expected):
    assert _order(seqs) == expected


def test_inputs_lead_the_order_of_evolved_genomes(emr_neat):
    """Not relied on: mutation never connects into an input, and the sort takes the lowest row."""
    neat = emr_neat(150)
    state = neat.setup(State(randkey=jax.random.PRNGKey(0)))
    saved = np.load(HERE / "trajectory_population.npz")
    seqs = jax.vmap(neat.transform, in_axes=(None, (0, 0)))(
        state, (jnp.asarray(saved["nodes"]), jnp.asarray(saved["conns"])))[0]
    assert (np.asarray(seqs)[:, :5] == INPUTS).all()


class _GeneralNode(DefaultNode):
    """DefaultNode under another type, so the forward takes the general path."""


def _general_twin(genome):
    twin = copy.copy(genome)
    twin.node_gene = copy.copy(genome.node_gene)
    twin.node_gene.__class__ = _GeneralNode
    assert genome._sums_with_default_genes() and not twin._sums_with_default_genes()
    return twin


def _evaluate(neat, genome, state, nodes, conns, inputs):
    """Every genome at every input, vmapped as EMR-HyperNEAT does, the evaluating loop."""
    def query(nodes, conns):
        transformed = jax.vmap(neat.transform, in_axes=(None, (0, 0)))(state, (nodes, conns))
        return jax.vmap(lambda t: jax.vmap(
            lambda x: genome._forward(state, t, x, differentiable=False))(inputs))(transformed)
    return np.asarray(jax.jit(query)(jnp.asarray(nodes), jnp.asarray(conns)))


def _inputs(n, nan_rows=()):
    x = np.random.default_rng(n).uniform(-1, 1, (n, 5)).astype(np.float32)
    for row in nan_rows:
        x[row, row % 5] = np.nan
    return jnp.asarray(x)


@pytest.mark.parametrize("n_positions", [64, 99])
def test_the_summing_step_gives_the_general_steps_values(emr_neat, n_positions):
    from .test_trajectory_digest import EDGE_CASES, edge_genome
    neat = emr_neat(150)
    state = neat.setup(State(randkey=jax.random.PRNGKey(0)))
    twin = _general_twin(neat.genome)
    saved = np.load(HERE / "trajectory_population.npz")
    nodes, conns = saved["nodes"].copy(), saved["conns"].copy()
    # NaN weights on existing connections: DefaultConn takes them as 0
    for g in range(0, len(conns), 7):
        rows = np.flatnonzero(~np.isnan(conns[g, :, 0]))
        conns[g, rows[g % len(rows)], 2] = np.nan
    edges = [edge_genome(name) for name in EDGE_CASES]
    populations = [(nodes, conns), (np.stack([n for n, _ in edges]), np.stack([c for _, c in edges]))]
    x = _inputs(n_positions, nan_rows=(3, 17, 40))
    for p_nodes, p_conns in populations:
        summing = _evaluate(neat, neat.genome, state, p_nodes, p_conns, x)
        general = _evaluate(neat, twin, state, p_nodes, p_conns, x)
        assert summing.tobytes() == general.tobytes()


def test_only_the_evaluating_loop_sums_in_one_step(emr_neat):
    """Its products are NaN where a source is NaN, so gradients take the general, NaN-safe path."""
    neat = emr_neat(4)
    genome = neat.genome
    state = neat.setup(State(randkey=jax.random.PRNGKey(0)))
    nodes, conns = neat.ask(state)
    transformed = genome.transform(state, nodes[0], conns[0])
    x = jnp.asarray(np.array([0.5, np.nan, -0.3, 0.2, 1.0], dtype=np.float32))
    seqs, t_nodes, t_conns, u_conns = transformed

    def loss(n, c):
        return jnp.sum(genome.forward(state, (seqs, n, c, u_conns), x) ** 2)

    grad_nodes, grad_conns = jax.grad(loss, argnums=(0, 1))(t_nodes, t_conns)
    weights = ~np.isnan(np.asarray(t_conns)[:, 0])
    assert np.isfinite(np.asarray(grad_conns)[weights][:, 2]).all()


def _mapped(neat, state, transformed, x, mapping):
    def per_genome(t):
        return jax.vmap(lambda xx: neat.genome.forward(state, t, xx))(x)

    if mapping == "vmap":
        query = jax.vmap(per_genome)
    elif mapping == "one":
        query = lambda t: jax.lax.map(per_genome, t)
    else:
        query = lambda t: jax.lax.map(per_genome, t, batch_size=10)
    return np.asarray(jax.jit(query)(transformed))


@pytest.mark.parametrize("n_positions", [64, 98, 99, 300])
def test_a_summing_genome_has_the_same_bits_however_genomes_are_batched(emr_neat, n_positions):
    """Vmapped over 150 genomes (as EMR-HyperNEAT queries its CPPNs), mapped one genome at a time,
    or ten at a time: the same bits. With a real switch for the activation, one genome at a time
    rounded a few vector-tail positions otherwise (98 and 99 positions on an Apple M-series CPU)."""
    neat = emr_neat(150)
    state = neat.setup(State(randkey=jax.random.PRNGKey(0)))
    saved = np.load(HERE / "trajectory_population.npz")
    transformed = jax.vmap(neat.transform, in_axes=(None, (0, 0)))(
        state, (jnp.asarray(saved["nodes"]), jnp.asarray(saved["conns"])))
    x = _inputs(n_positions, nan_rows=(3,))
    vmapped = _mapped(neat, state, transformed, x, "vmap")
    for mapping in ("one", "ten"):
        assert _mapped(neat, state, transformed, x, mapping).tobytes() == vmapped.tobytes(), mapping
