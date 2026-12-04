"""Shared settings for TensorNEAT's tests.

``test_genome.py`` and ``test_nan_fitness.py`` import ``algorithm.neat`` as a top-level package, from
before the ``src`` layout, and cannot be collected; they are set aside, not edited.

``emr_neat`` builds NEAT as EMR-HyperNEAT builds it for its CPPNs (emr-hyperneat's
``emrhyperneat_base.py``, the defaults it applies to every run, and its configuration schema), so the
downstream contract and the trajectory digests exercise the settings that downstream code runs.
"""
from typing import Callable

import jax.numpy as jnp
import pytest

from tensorneat.algorithm import NEAT
from tensorneat.common import ACT, AGG
from tensorneat.genome import DefaultGenome
from tensorneat.genome.gene.conn import DefaultConn
from tensorneat.genome.gene.node import DefaultNode
from tensorneat.genome.operations import DefaultCrossover, DefaultDistance, DefaultMutation

collect_ignore = ["test_genome.py", "test_nan_fitness.py"]

# EMR-HyperNEAT's CPPN: inputs (x1, y1, x2, y2, bias), one output, the schema's node and connection
# limits, tanh output; its NEAT operators and selection as the engine sets them.
EMR_GENOME = dict(num_inputs=5, num_outputs=1, max_nodes=50, max_conns=100)
EMR_NEAT = dict(species_size=10, max_stagnation=20, species_elitism=15,
                spawn_number_change_rate=0.5, genome_elitism=15, survival_threshold=0.2,
                min_species_size=1, compatibility_threshold=3.0, species_fitness_func=jnp.max,
                species_number_calculate_by="rank", verbose=False)


def build_emr_neat(pop_size: int, **overrides) -> NEAT:
    """NEAT as EMR-HyperNEAT configures it for its CPPNs; ``overrides`` replace NEAT arguments."""
    genome = DefaultGenome(
        **EMR_GENOME,
        node_gene=DefaultNode(
            bias_init_mean=0.0, bias_init_std=1.0, bias_mutate_power=0.5, bias_mutate_rate=0.7,
            bias_replace_rate=0.1, bias_lower_bound=-30.0, bias_upper_bound=30.0,
            aggregation_default=AGG.sum, aggregation_options=(AGG.sum,),
            activation_default=ACT.tanh, activation_options=(ACT.tanh, ACT.sin, ACT.gauss),
            activation_replace_rate=0.5,
        ),
        conn_gene=DefaultConn(
            weight_init_mean=0.0, weight_init_std=1.0, weight_mutate_power=0.5,
            weight_mutate_rate=0.8, weight_replace_rate=0.1, weight_lower_bound=-30.0,
            weight_upper_bound=30.0,
        ),
        mutation=DefaultMutation(conn_add=0.5, conn_delete=0.5, node_add=0.2, node_delete=0.2),
        crossover=DefaultCrossover(),
        distance=DefaultDistance(compatibility_disjoint=1.0, compatibility_weight=0.5),
        output_transform=ACT.tanh,
    )
    return NEAT(genome=genome, pop_size=pop_size, **{**EMR_NEAT, **overrides})


def build_default_neat(pop_size: int, **overrides) -> NEAT:
    """NEAT with this package's own defaults, on a 3-input, 1-output genome."""
    return NEAT(genome=DefaultGenome(num_inputs=3, num_outputs=1, max_nodes=50, max_conns=100),
                pop_size=pop_size, **{"verbose": False, **overrides})


@pytest.fixture(scope="session")
def emr_neat() -> Callable[..., NEAT]:
    return build_emr_neat


@pytest.fixture(scope="session")
def default_neat() -> Callable[..., NEAT]:
    return build_default_neat
