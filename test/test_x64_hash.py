"""hash_array under float32 and float64: what the hash-based crossover needs in both precisions.

The crossover of ce27fa9 finds homologous genes by hashing their keys with ``hash_array``. Under
jax_enable_x64 a genome is float64, and a float64 value bitcasts to two uint32 words, so the
hash's loop carry changed shape and every ``tell`` raised a TypeError (EMR-HyperNEAT's x64 mode).
Float32 arrays must hash exactly as before: the crossover's choices depend on the hash order.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import enable_x64

from tensorneat.common import I_INF, hash_array
from tensorneat.genome.operations.crossover.default import _find_homologous_indices

MASK = 0xFFFFFFFF


def reference_hash(words: np.ndarray) -> int:
    """The hash's recurrence over uint32 words, in plain Python integers."""
    h = 0
    for w in words.reshape(-1).tolist():
        h ^= (w + 0x9E3779B9 + ((h << 6) & MASK) + (h >> 2)) & MASK
    return h


def brute_force_homologs(keys1: np.ndarray, keys2: np.ndarray) -> np.ndarray:
    """For each valid row of keys1, the first row of keys2 with the same keys, else I_INF."""
    out = np.full(len(keys1), I_INF, dtype=np.int64)
    for i, row in enumerate(keys1):
        if np.isnan(row[0]):
            continue
        hits = [j for j, other in enumerate(keys2) if not np.isnan(other[0]) and (other == row).all()]
        if hits:
            out[i] = hits[0]
    return out


def test_float32_arrays_hash_as_before():
    rng = np.random.default_rng(0)
    for _ in range(20):
        arr = rng.normal(size=rng.integers(1, 8)).astype(np.float32)
        assert int(hash_array(jnp.asarray(arr))) == reference_hash(arr.view(np.uint32))


def test_float64_arrays_hash_all_their_words():
    with enable_x64():
        a = jnp.array([1.0, 2.0], dtype=jnp.float64)
        b = a.at[1].set(jnp.nextafter(2.0, 3.0))  # differs from a in the low word only
        ha, hb = hash_array(a), hash_array(b)
        assert ha.dtype == jnp.uint32 and ha.shape == ()
        words = np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint32))  # shape (2, 2)
        assert int(ha) == reference_hash(words)
        assert int(ha) != int(hb)


def test_homologous_genes_are_found_in_float64():
    rng = np.random.default_rng(1)
    keys2 = rng.integers(0, 6, size=(12, 2)).astype(np.float64)
    keys2[[3, 9]] = np.nan
    keys1 = keys2[rng.permutation(12)].copy()
    keys1[0] = [7.0, 7.0]  # no homolog
    with enable_x64():
        found = np.asarray(jax.jit(_find_homologous_indices)(jnp.asarray(keys1), jnp.asarray(keys2)))
    np.testing.assert_array_equal(found, brute_force_homologs(keys1, keys2))
