"""Bit-level digests of TensorNEAT's genome operations and evolution, recorded at 49c193d.

Each case runs a genome operation or NEAT on fixed inputs and digests every array it produces, NaN
positions and NaN payload bits included:

- ``transform`` and ``forward`` of evolved genomes (EMR-HyperNEAT's settings, population 150 after
  5 ``tell`` calls, saved once in trajectory_population.npz) on a grid of CPPN inputs, batched as
  EMR-HyperNEAT queries them (over inputs, then over genomes);
- the same for hand-built genomes at the edges: a hidden node with no input, an output with no
  input, two connections with one key, a connection to an absent node, a genome at ``max_nodes``;
- 20 ``tell`` calls at populations 50, 150 and 1000, under EMR-HyperNEAT's settings and under this
  package's defaults: the initial population, then after each call the population, the species
  state, the generation and the random key.

A ``tell`` case's fitness is a fixed function of the genomes themselves and the forward cases read
the saved population, so a change to ``forward`` shows in the forward cases only and a change to
evolution in the ``tell`` cases only.

A digest holds only in the environment it was recorded in (jax and jaxlib versions, machine,
XLA_FLAGS, x64); elsewhere the test skips. To record, at the step whose behavior is the reference:

    TN_DIGEST_RECORD=1 python -m pytest test/test_trajectory_digest.py
"""
import hashlib
import json
import os
import platform
from pathlib import Path
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tensorneat.common import State

RECORD = Path(__file__).with_name("trajectory_digests.json")
POPULATION = Path(__file__).with_name("trajectory_population.npz")
RECORDING = os.environ.get("TN_DIGEST_RECORD") == "1"
TELLS = 20
POPULATIONS = (50, 150, 1000)
EDGE_CASES = ("hidden_without_input", "output_without_input", "duplicate_key",
              "connection_to_absent_node", "full_max_nodes")
CASES = (["forward/evolved"] + [f"forward/{name}" for name in EDGE_CASES]
         + [f"tell/{kind}_p{p}" for kind in ("emr", "default") for p in POPULATIONS])


def environment() -> Dict[str, object]:
    import jaxlib
    return {"jax": jax.__version__, "jaxlib": jaxlib.__version__, "machine": platform.machine(),
            "system": platform.system(), "xla_flags": os.environ.get("XLA_FLAGS", ""),
            "x64": bool(jax.config.x64_enabled)}


def sha(*arrays) -> str:
    """sha256 over each array's dtype, shape and bytes."""
    h = hashlib.sha256()
    for array in arrays:
        a = np.asarray(array)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def cppn_inputs() -> jnp.ndarray:
    """(x1, y1, x2, y2, bias) at every corner and center of [-1, 1]^4: 81 points, bias 1."""
    axis = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    grid = np.stack(np.meshgrid(axis, axis, axis, axis, indexing="ij"), -1).reshape(-1, 4)
    return jnp.asarray(np.hstack([grid, np.ones((len(grid), 1), dtype=np.float32)]))


def fitness_of(nodes: jnp.ndarray, conns: jnp.ndarray) -> jnp.ndarray:
    """A fixed function of each genome: the sum of its weights plus a tenth of its node count."""
    weights = jnp.where(jnp.isnan(conns[:, :, 2]), 0.0, conns[:, :, 2])
    return jnp.sum(weights, axis=1) + 0.1 * jnp.sum(~jnp.isnan(nodes[:, :, 0]), axis=1)


def state_digest(state) -> str:
    s = state.species
    return sha(state.pop_nodes, state.pop_conns, s.species_keys, s.best_fitness, s.last_improved,
               s.member_count, s.idx2species, s.center_nodes, s.center_conns, s.next_species_key,
               state.generation, state.randkey)


def evolve(neat, seed: int, tells: int) -> Tuple[State, List[str]]:
    """Set NEAT up and tell it ``tells`` times; the state and a digest per step."""
    state = neat.setup(State(randkey=jax.random.PRNGKey(seed)))
    tell, fit = jax.jit(neat.tell), jax.jit(fitness_of)
    digests = [state_digest(state)]
    for _ in range(tells):
        nodes, conns = neat.ask(state)
        state = tell(state, fit(nodes, conns))
        digests.append(state_digest(state))
    return state, digests


def query_digest(neat, state, nodes, conns) -> str:
    """Transform each genome and forward it at every CPPN input, as EMR-HyperNEAT queries CPPNs."""
    inputs = cppn_inputs()

    def query(state, nodes, conns):
        transformed = jax.vmap(neat.transform, in_axes=(None, (0, 0)))(state, (nodes, conns))
        forward = jax.vmap(lambda t: jax.vmap(lambda x: neat.genome.forward(state, t, x))(inputs))
        return transformed, forward(transformed)

    transformed, outputs = jax.jit(query)(state, jnp.asarray(nodes), jnp.asarray(conns))
    return sha(*transformed, outputs)


def edge_genome(name: str) -> Tuple[np.ndarray, np.ndarray]:
    """One hand-built genome in EMR-HyperNEAT's shape: inputs 0-4, output 5, 50 and 100 rows.

    Node rows are [index, bias, response, aggregation, activation] (activation 0 tanh, 1 sin,
    2 gauss); connection rows [in, out, weight].
    """
    nodes = [[i, 0.0, 1.0, 0, 0] for i in range(5)] + [[5, 0.1, 1.0, 0, 0]]
    conns: List[List[float]] = []
    if name == "hidden_without_input":
        nodes.append([6, 0.2, 1.0, 0, 1])
        conns = [[0, 5, 0.5], [1, 5, -0.4], [6, 5, 0.7]]
    elif name == "output_without_input":
        nodes.append([6, 0.2, 1.0, 0, 2])
        conns = [[0, 6, 0.5], [1, 6, 0.3]]
    elif name == "duplicate_key":
        conns = [[0, 5, 0.5], [0, 5, -0.3], [1, 5, 0.2]]
    elif name == "connection_to_absent_node":
        conns = [[0, 5, 0.5], [2, 9, 0.4], [3, 5, -0.6]]
    elif name == "full_max_nodes":
        nodes += [[i, 0.01 * i, 1.0, 0, i % 3] for i in range(6, 50)]
        conns = ([[0, 6, 0.9]] + [[i, i + 1, 0.9] for i in range(6, 49)]
                 + [[49, 5, 0.8], [1, 5, 0.3], [3, 20, -0.5], [4, 30, 0.6]])
    node_rows = np.full((50, 5), np.nan, dtype=np.float32)
    conn_rows = np.full((100, 3), np.nan, dtype=np.float32)
    node_rows[:len(nodes)] = nodes
    conn_rows[:len(conns)] = conns
    return node_rows, conn_rows


@pytest.fixture(scope="module")
def digests(emr_neat, default_neat) -> Tuple[Dict[str, object], Dict[str, object]]:
    """(recorded, computed); records them instead when TN_DIGEST_RECORD=1."""
    recorded = None
    if not RECORDING:
        if not RECORD.exists() or not POPULATION.exists():
            pytest.fail(f"no recorded digests at {RECORD.name} and {POPULATION.name}")
        record = json.loads(RECORD.read_text())
        if record["environment"] != environment():
            pytest.skip(f"digests recorded in {record['environment']}, this is {environment()}")
        recorded = record["digests"]

    computed: Dict[str, object] = {}
    neat = emr_neat(150)
    if RECORDING:
        evolved, _ = evolve(neat, seed=0, tells=5)
        pop_nodes, pop_conns = (np.asarray(a) for a in neat.ask(evolved))
        np.savez_compressed(POPULATION, nodes=pop_nodes, conns=pop_conns)
    saved = np.load(POPULATION)
    state = neat.setup(State(randkey=jax.random.PRNGKey(0)))
    computed["forward/evolved"] = query_digest(neat, state, saved["nodes"], saved["conns"])
    for name in EDGE_CASES:
        nodes, conns = edge_genome(name)
        computed[f"forward/{name}"] = query_digest(neat, state, nodes[None], conns[None])
    for kind, build in (("emr", emr_neat), ("default", default_neat)):
        for p in POPULATIONS:
            computed[f"tell/{kind}_p{p}"] = evolve(build(p), seed=0, tells=TELLS)[1]

    if RECORDING:
        RECORD.write_text(json.dumps({"environment": environment(), "digests": computed},
                                     indent=1) + "\n")
        pytest.skip(f"recorded {len(computed)} digests in {RECORD.name}")
    return recorded, computed


@pytest.mark.parametrize("case", CASES)
def test_digest_matches_the_record(case: str, digests) -> None:
    recorded, computed = digests
    expected, got = recorded[case], computed[case]
    if isinstance(expected, list):
        first = next((i for i, (a, b) in enumerate(zip(expected, got)) if a != b), None)
        assert first is None and len(got) == len(expected), (
            f"{case}: first differing step {first} (0 is the initial population)")
    else:
        assert got == expected
