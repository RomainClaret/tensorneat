"""What EMR-HyperNEAT relies on in TensorNEAT, pinned so an upgrade cannot change it silently.

EMR-HyperNEAT evolves its CPPNs with this package's NEAT and reads the population, the transformed
genomes and the species state directly. Each test pins one thing it reads or does:

- gene rows ``[index, bias, response, aggregation, activation]`` and ``[in, out, weight]``, with
  unused rows entirely NaN;
- ``transform``'s 4-part tuple, batched as EMR batches it, and the jitted forward EMR builds;
- ``tell`` keeps the best genome, unmutated, in slot 0 (EMR checks its champion there);
- the species state: NaN keys and counts for empty slots, ``idx2species`` naming each genome's key;
- structural mutation rates read when ``tell`` is traced (EMR freezes topology by setting them to 0
  and compiling ``tell`` again);
- the species module calls ``jax.lax.cond`` through its own ``jax`` (EMR swaps that name under x64);
- ``Pipeline.setup`` with a problem that does nothing, as EMR sets up its state;
- ``ACT.gauss`` is exp(-z^2), and ``NEAT`` accepts ``verbose``.
"""
import inspect
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensorneat.algorithm.neat import species as species_module
from tensorneat.common import ACT, State
from tensorneat.pipeline import Pipeline

STRUCTURAL_MUTATIONS = ("node_add", "node_delete", "conn_add", "conn_delete")


def _setup(neat, seed: int = 0) -> State:
    return neat.setup(State(randkey=jax.random.PRNGKey(seed)))


def _node_counts(neat, state) -> np.ndarray:
    nodes, _ = neat.ask(state)
    return np.sum(~np.isnan(np.asarray(nodes)[:, :, 0]), axis=1)


def test_gene_rows_and_nan_rows(emr_neat):
    neat = emr_neat(8)
    nodes, conns = neat.ask(_setup(neat))
    assert nodes.shape == (8, 50, 5) and conns.shape == (8, 100, 3)
    genome = neat.genome
    assert list(genome.node_gene.fixed_attrs) + list(genome.node_gene.custom_attrs) == [
        "index", "bias", "response", "aggregation", "activation"]
    assert list(genome.conn_gene.fixed_attrs) + list(genome.conn_gene.custom_attrs) == [
        "input_index", "output_index", "weight"]
    for rows in (np.asarray(nodes), np.asarray(conns)):
        unused = np.isnan(rows[..., 0])
        assert np.isnan(rows[unused]).all()
    first_nodes, first_conns = np.asarray(nodes[0]), np.asarray(conns[0])
    assert sorted(first_nodes[~np.isnan(first_nodes[:, 0]), 0].tolist()) == [0, 1, 2, 3, 4, 5]
    pairs = first_conns[~np.isnan(first_conns[:, 0]), :2].tolist()
    assert sorted(pairs) == [[i, 5] for i in range(5)]


def test_transform_has_four_parts_and_forward_jits_as_emr_does(emr_neat):
    neat = emr_neat(4)
    state = _setup(neat)
    nodes, conns = neat.ask(state)
    transformed = neat.transform(state, (nodes[0], conns[0]))
    assert isinstance(transformed, tuple) and len(transformed) == 4
    batched = jax.jit(jax.vmap(neat.transform, in_axes=(None, (0, 0))))(state, (nodes, conns))
    assert len(batched) == 4 and all(part.shape[0] == 4 for part in batched)
    forward = jax.jit(neat.genome.forward, static_argnums=(0,))
    x = jnp.array([0.1, -0.2, 0.3, -0.4, 1.0], dtype=jnp.float32)
    out = forward(state, transformed, x)
    assert out.shape == (1,) and bool(jnp.isfinite(out).all())


@pytest.mark.parametrize("member_parents_only", [False, True])
def test_tell_keeps_the_champion_unmutated_in_slot_zero(emr_neat, member_parents_only):
    neat = emr_neat(60, member_parents_only=member_parents_only)
    state = _setup(neat, seed=1)
    tell = jax.jit(neat.tell)
    rng = np.random.default_rng(0)
    for _ in range(8):
        nodes, conns = neat.ask(state)
        fitness = jnp.asarray(rng.permutation(60).astype(np.float32))  # distinct: one champion
        best = int(jnp.argmax(fitness))
        state = tell(state, fitness)
        new_nodes, new_conns = neat.ask(state)
        assert np.array_equal(np.asarray(new_nodes[0]), np.asarray(nodes[best]), equal_nan=True)
        assert np.array_equal(np.asarray(new_conns[0]), np.asarray(conns[best]), equal_nan=True)


def test_species_state_conventions(emr_neat):
    neat = emr_neat(60)
    state = _setup(neat, seed=2)
    tell = jax.jit(neat.tell)
    rng = np.random.default_rng(1)
    for _ in range(6):
        state = tell(state, jnp.asarray(rng.normal(size=60).astype(np.float32)))
    species = state.species
    keys = np.asarray(species.species_keys)
    counts = np.asarray(species.member_count)
    idx2species = np.asarray(species.idx2species)
    live = ~np.isnan(keys)
    assert live.any() and np.isnan(counts[~live]).all()
    for slot in np.flatnonzero(live):
        assert int(counts[slot]) == int(np.sum(idx2species == keys[slot])) >= 1
    assert int(np.nansum(counts)) == 60


def test_structural_mutation_rates_are_read_when_tell_is_traced(emr_neat):
    neat = emr_neat(30)
    state = _setup(neat, seed=3)
    mutation = neat.genome.mutation
    saved = {name: getattr(mutation, name) for name in STRUCTURAL_MUTATIONS}
    fitness = jnp.arange(30, dtype=jnp.float32)
    try:
        for name in STRUCTURAL_MUTATIONS:
            setattr(mutation, name, 0.0)
        frozen = jax.jit(lambda s, f: neat.tell(s, f))  # a new function: traced afresh, as EMR does
        for _ in range(3):
            state = frozen(state, fitness)
        assert (_node_counts(neat, state) == 6).all()
        mutation.node_add = 1.0
        thawed = jax.jit(lambda s, f: neat.tell(s, f))
        state = thawed(state, fitness)
        assert (_node_counts(neat, state) > 6).any()
    finally:
        for name, rate in saved.items():
            setattr(mutation, name, rate)


def test_species_module_calls_cond_through_its_own_jax():
    assert species_module.jax is jax
    source = inspect.getsource(species_module)
    assert "jax.lax.cond(" in source
    assert not re.search(r"(?<!jax\.)lax\.cond\(", source)


class _NoProblem:
    """EMR-HyperNEAT's stand-in problem: the engine evaluates its substrates itself."""

    def __init__(self, input_dim: int):
        self.input_shape = (input_dim,)
        self.jitable = True

    def setup(self, state=None):
        return state if state else State()

    def evaluate(self, state, randkey, forward_func, transformed):
        return 0.0


def test_pipeline_setup_with_a_problem_that_does_nothing(emr_neat):
    neat = emr_neat(8)
    state = Pipeline(algorithm=neat, problem=_NoProblem(5), seed=42).setup()
    nodes, _ = neat.ask(state)
    assert nodes.shape == (8, 50, 5)


def test_gauss_is_exp_of_minus_z_squared():
    z = jnp.array([0.0, 0.5, 1.0, -2.0], dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(ACT.gauss(z)), np.exp(-np.asarray(z) ** 2), rtol=1e-6)


def test_neat_accepts_verbose(emr_neat):
    assert emr_neat(4, verbose=True).verbose is True
    assert emr_neat(4).verbose is False
