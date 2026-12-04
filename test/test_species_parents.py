"""Parents and elites of small species (flyingdoubleG's c4fc7ce), behind member_parents_only.

On, a species' parents and elites come from its own members and at least min(2, members) survive.
Off (the default), the behavior before: the pair test below pins both.
"""
import jax
import jax.numpy as jnp

from tensorneat.algorithm.neat.species import SpeciesController
from tensorneat.common import State


def _one_member_species_pair(member_parents_only):
    """Species 0 has a single member (individual 3); species 1 has everyone else."""
    pop_size = 20
    controller = SpeciesController.__new__(SpeciesController)
    controller.member_parents_only = member_parents_only
    controller.pop_size = pop_size
    controller.species_size = 2
    controller.species_arange = jnp.arange(2)
    controller.survival_threshold = 0.1
    controller.genome_elitism = 2
    idx2species = jnp.where(jnp.arange(pop_size) == 3, 0.0, 1.0)
    species_state = State(species_keys=jnp.array([0.0, 1.0]), idx2species=idx2species)
    fitness = jnp.arange(pop_size, dtype=jnp.float32)
    spawn_number = jnp.array([3, pop_size - 3])
    winner, loser, elite_mask = controller._create_crossover_pair(
        species_state, jax.random.key(0), spawn_number, fitness
    )
    return idx2species, winner, loser, elite_mask


def test_crossover_parents_stay_within_small_species():
    idx2species, winner, loser, elite_mask = _one_member_species_pair(True)

    # Every parent of species 0's offspring is its only member, and only one elite is kept
    assert winner[:3].tolist() == [3, 3, 3]
    assert loser[:3].tolist() == [3, 3, 3]
    assert elite_mask[:3].tolist() == [True, False, False]

    # Species 1 has 19 members: parents come from it, and at least two of them survive
    assert bool((idx2species[winner[3:]] == 1).all())
    assert bool((idx2species[loser[3:]] == 1).all())
    assert len(set(winner[5:].tolist()) | set(loser[5:].tolist())) >= 2


def test_by_default_small_species_keep_the_old_parents_and_elites():
    idx2species, winner, loser, elite_mask = _one_member_species_pair(False)
    # Two elites although the species has one member: the second copies individual 19, of species
    # 1; the third child's parent probabilities are 0/0, and its parents are the best member
    assert winner[:3].tolist() == [3, 19, 3]
    assert loser[:3].tolist() == [3, 19, 3]
    assert elite_mask[:3].tolist() == [True, True, False]
    assert int(idx2species[19]) == 1


def test_neat_passes_the_option_to_its_species_controller():
    from tensorneat.algorithm import NEAT
    from tensorneat.genome import DefaultGenome

    genome = DefaultGenome(num_inputs=2, num_outputs=1, max_nodes=10, max_conns=20)
    assert NEAT(genome=genome, pop_size=4).species_controller.member_parents_only is False
    on = NEAT(genome=genome, pop_size=4, member_parents_only=True)
    assert on.species_controller.member_parents_only is True
