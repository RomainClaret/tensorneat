"""The features this fork adds to TensorNEAT, and how they stay compatible with upstream's API.

- ``XOR(num_inputs, bias_value, bias_func, error_method)``: n-bit parity, with an optional bias
  column; ``XOR()`` is upstream's 2-input XOR, same arrays.
- ``XOR2d`` (upstream's original XOR) and ``XOR2d_bias`` (with a bias column of ones).
- ``FuncFit(error_method="pureples")``: PUREPLES' fitness, 1 - the squared error summed over outputs
  and averaged over cases (higher is better, 1 at a perfect fit).
- ``verbose``: off by default on ``NEAT`` (it prints the population in ``ask`` and the state in
  ``tell``); on by default on ``Pipeline``, whose prints are upstream's own.
- The GEENNS prototype modules that never ran are removed.
"""
import importlib

import jax.numpy as jnp
import numpy as np
import pytest

from tensorneat.algorithm import NEAT
from tensorneat.common import State
from tensorneat.genome import DefaultGenome
from tensorneat.pipeline import Pipeline
from tensorneat.problem.func_fit import XOR, XOR2d, XOR2d_bias


def test_xor_default_is_upstreams_two_input_xor():
    problem = XOR()
    np.testing.assert_array_equal(problem.inputs, [[0, 0], [0, 1], [1, 0], [1, 1]])
    np.testing.assert_array_equal(problem.targets, [[0], [1], [1], [0]])
    assert problem.inputs.dtype == problem.targets.dtype == np.float32
    assert problem.input_shape == (4, 2) and problem.output_shape == (4, 1)


def test_xor_with_more_inputs_and_a_bias_column():
    problem = XOR(num_inputs=3, bias_value=1.0)
    assert problem.input_shape == (8, 4)
    np.testing.assert_array_equal(problem.inputs[:, 3], np.ones(8))
    np.testing.assert_array_equal(problem.targets[:, 0], problem.inputs[:, :3].sum(axis=1) % 2)


def test_xor2d_and_xor2d_bias():
    np.testing.assert_array_equal(XOR2d().inputs, XOR().inputs)
    np.testing.assert_array_equal(XOR2d_bias().inputs[:, :2], XOR().inputs)
    np.testing.assert_array_equal(XOR2d_bias().inputs[:, 2], np.ones(4))


def _pureples_fitness(predict) -> float:
    """Fitness of a network predicting ``predict(x)`` on XOR, under PUREPLES' error."""
    problem = XOR(error_method="pureples")
    return float(problem.evaluate(State(), None, lambda state, params, x: predict(x), None))


def test_pureples_fitness_rewards_accuracy():
    exact = _pureples_fitness(lambda x: jnp.array([jnp.sum(x) % 2]))
    half = _pureples_fitness(lambda x: jnp.array([0.5]))
    wrong = _pureples_fitness(lambda x: jnp.array([1.0 - jnp.sum(x) % 2]))
    assert exact == pytest.approx(1.0)
    assert half == pytest.approx(0.75)
    assert wrong == pytest.approx(0.0)
    assert exact > half > wrong


def test_verbose_defaults():
    genome = DefaultGenome(num_inputs=2, num_outputs=1, max_nodes=10, max_conns=20)
    assert NEAT(genome=genome, pop_size=4).verbose is False
    assert Pipeline(algorithm=NEAT(genome=genome, pop_size=4), problem=XOR(), seed=0).verbose is True


def test_the_geenns_prototypes_are_gone():
    algorithm = importlib.import_module("tensorneat.algorithm")
    assert not hasattr(algorithm, "geennsHyperNEAT")
    assert not hasattr(importlib.import_module("tensorneat.genome"), "GeennsRecurrentGenome")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("tensorneat.algorithm.eshyperneat")
