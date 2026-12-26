"""The species bookkeeping under jax_enable_x64, with nothing patched.

Under x64 the species state is float64 (setup builds it from Python floats), while the generation
counter is float32 and the fitness may be float32 or float64. lax.cond needs both branches in one
dtype, but check_stagnation, the stagnation update and count_members traced branches of different
dtypes, and the first tell raised "cond branches must have equal output types"; the spawn counts'
rounding error, an int64 sum under x64, was scattered into the int32 counts, a FutureWarning in
jax 0.6 and an error later. x64 is a process-wide setting, so the tells run in a subprocess, with
that scatter warning an error.
"""
import json
import os
import subprocess
import sys

import tensorneat

SCRIPT = """
import json, warnings
import jax, jax.numpy as jnp, numpy as np
import tensorneat
from tensorneat.algorithm import NEAT
from tensorneat.algorithm.neat import species
from tensorneat.common import State
from tensorneat.genome import DefaultGenome

assert jax.config.x64_enabled and species.jax is jax  # x64 on, the species module untouched
# only the scatter warning this step removes is an error, so an unrelated FutureWarning from a
# newer jax or numpy cannot fail the test
warnings.filterwarnings("error", message="scatter inputs have incompatible types",
                        category=FutureWarning)
runs = []
for spawn, fitness_dtype in (("rank", "float32"), ("fitness", "float64")):
    neat = NEAT(genome=DefaultGenome(num_inputs=2, num_outputs=1, max_nodes=8, max_conns=16),
                pop_size=16, species_size=4, max_stagnation=1, species_elitism=1,
                compatibility_threshold=0.5, species_number_calculate_by=spawn)
    state = neat.setup(State(randkey=jax.random.PRNGKey(0)))
    tell = jax.jit(neat.tell)
    counts = []
    for generation in range(3):
        fitness = np.random.default_rng(generation).random(16).astype(fitness_dtype)
        state = tell(state, jnp.asarray(fitness))
        s = state.species
        members = np.asarray(s.idx2species)
        keys = np.asarray(s.species_keys)
        assert set(members.tolist()) <= set(keys[~np.isnan(keys)].tolist())
        counts.append(float(np.nansum(np.asarray(s.member_count))))
    runs.append({"spawn": spawn, "fitness": fitness_dtype, "counts": counts,
                 "generation": float(state.generation),
                 "dtypes": [str(getattr(s, name).dtype) for name in (
                     "species_keys", "best_fitness", "last_improved", "member_count")]})
print("RESULT", json.dumps({"tensorneat": tensorneat.__file__, "runs": runs}))
"""


def test_species_tells_trace_and_run_under_x64_without_warnings():
    source_root = os.path.dirname(os.path.dirname(tensorneat.__file__))
    env = {key: value for key, value in os.environ.items() if key != "JAX_PLATFORM_NAME"}
    env.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [source_root, env.get("PYTHONPATH")]))
    result = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True,
                            text=True, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(text for text in result.stdout.splitlines() if text.startswith("RESULT "))
    out = json.loads(line[len("RESULT "):])

    assert out["tensorneat"] == tensorneat.__file__  # the subprocess tested this tree
    for run in out["runs"]:
        assert run["counts"] == [16.0, 16.0, 16.0], run  # the member counts sum to the population
        assert run["generation"] == 3.0, run
        assert run["dtypes"] == ["float64"] * 4, run  # the species state stays float64
