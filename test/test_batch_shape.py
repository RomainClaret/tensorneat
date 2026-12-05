"""A genome's vmapped forward gives the same bits whatever batch of inputs it is evaluated in.

EMR-HyperNEAT queries each CPPN at many positions, vmapped, and splits those positions over devices
(position sharding) or chunks; its tests require a split run to equal a single-device run bit for
bit. With gradient support (90349ab) a node's update became ``lax.cond(has_valid, set, keep)``;
vmapped, that cond selects between whole value arrays, and XLA rounded the node values differently
with the batch shape. On the population and inputs below (arm64, jax 0.6.1), 3,773 of 45,000
outputs changed when 300 positions were evaluated in two halves (up to 958 float32 ulp after the
CPPN's activations), and 271 of 9,600 when 64 were evaluated in thirds (up to 14,180 ulp). As a
select of the node's value, the update gives one result for every batch shape. 49c193d's forward
was not invariant either: 24 of 9,900 outputs at 66 positions and up to 53 of 14,850 at 99 changed
(up to 98 ulp), so this pins a property 49c193d did not have.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensorneat.common import State

HERE = Path(__file__).parent


@pytest.mark.parametrize("n_positions", [64, 66, 99, 300])
def test_forward_bits_do_not_depend_on_the_batch(emr_neat, n_positions):
    neat = emr_neat(150)
    state = neat.setup(State(randkey=jax.random.PRNGKey(0)))
    saved = np.load(HERE / "trajectory_population.npz")
    nodes, conns = jnp.asarray(saved["nodes"]), jnp.asarray(saved["conns"])
    inputs = np.random.default_rng(n_positions).uniform(-1, 1, (n_positions, 5)).astype(np.float32)

    @jax.jit
    def query(nodes, conns, inputs):
        transformed = jax.vmap(neat.transform, in_axes=(None, (0, 0)))(state, (nodes, conns))
        return jax.vmap(lambda t: jax.vmap(lambda x: neat.genome.forward(state, t, x))(inputs))(
            transformed)

    whole = np.asarray(query(nodes, conns, jnp.asarray(inputs)))
    for parts in (2, 3, 4):
        pieces = np.array_split(np.arange(n_positions), parts)
        split = np.concatenate([np.asarray(query(nodes, conns, jnp.asarray(inputs[p])))
                                for p in pieces], axis=1)
        assert whole.tobytes() == split.tobytes(), f"{n_positions} positions in {parts} parts"
