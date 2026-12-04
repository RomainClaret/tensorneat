"""HyperNEAT and HyperNEATFeedForward run on the masked aggregation API of gradient support.

Gradient support (90349ab) made aggregation functions take ``(z, mask)`` and the genomes pass a
``valid_mask`` to every node's ``forward``; ``HyperNEATNode`` and ``HyperNEATConn`` were not
updated, so tracing either algorithm raised TypeError. These run upstream's two XOR examples, small,
for two generations each.
"""
import jax
import jax.numpy as jnp
import pytest

from tensorneat.algorithm.hyperneat import (FullSubstrate, HyperNEAT, HyperNEATFeedForward,
                                             MLPSubstrate)
from tensorneat.algorithm.hyperneat.hyperneat import HyperNEATConn, HyperNEATNode
from tensorneat.algorithm.neat import NEAT
from tensorneat.common import ACT, AGG
from tensorneat.genome import DefaultGenome
from tensorneat.pipeline import Pipeline
from tensorneat.problem.func_fit import XOR3d


def _cppn_neat() -> NEAT:
    return NEAT(pop_size=20, species_size=5, survival_threshold=0.2,
                genome=DefaultGenome(num_inputs=4, num_outputs=1, init_hidden_layers=(),
                                     output_transform=ACT.tanh))


def _two_generations(algorithm) -> jnp.ndarray:
    pipeline = Pipeline(algorithm=algorithm, problem=XOR3d(), generation_limit=2,
                        fitness_target=-1e-6, verbose=False)
    state = pipeline.setup()
    step = jax.jit(pipeline.step)
    for _ in range(2):
        state, _, fitnesses = step(state)
    return fitnesses


@pytest.mark.parametrize("make", [
    lambda: HyperNEAT(
        substrate=FullSubstrate(input_coors=((-1, -1), (-0.33, -1), (0.33, -1), (1, -1)),
                                hidden_coors=((-1, 0), (0, 0), (1, 0)),
                                output_coors=((0, 1),)),
        neat=_cppn_neat(), activation=ACT.tanh, activate_time=10, output_transform=ACT.sigmoid),
    lambda: HyperNEATFeedForward(
        substrate=MLPSubstrate(layers=[4, 5, 5, 1], coor_range=(-5.0, 5.0, -5.0, 5.0)),
        neat=_cppn_neat(), activation=ACT.tanh, output_transform=ACT.sigmoid),
], ids=["recurrent", "feedforward"])
def test_hyperneat_traces_and_scores(make):
    fitnesses = _two_generations(make())
    assert fitnesses.shape == (20,) and bool(jnp.isfinite(fitnesses).all())


def test_hyperneat_node_masks_its_inputs():
    node = HyperNEATNode(aggregation=AGG.sum, activation=ACT.identity)
    inputs = jnp.array([0.5, jnp.nan, 0.25])
    assert float(node.forward(None, None, inputs, is_output_node=True)) == pytest.approx(0.75)
    mask = jnp.array([True, False, False])
    assert float(node.forward(None, None, inputs, True, mask)) == pytest.approx(0.5)


def test_hyperneat_conn_is_nan_safe():
    conn = HyperNEATConn()
    assert float(conn.forward(None, jnp.array([jnp.nan]), 2.0)) == 0.0
    assert float(conn.forward(None, jnp.array([0.5]), jnp.nan)) == 0.0
    assert float(conn.forward(None, jnp.array([0.5]), 2.0)) == 1.0
