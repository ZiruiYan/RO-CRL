from abc import ABC, abstractmethod
from typing import Any, Iterable, Literal

import numpy as np
import numpy.typing as npt

type FloatArray = npt.NDArray[np.floating]


class BoxSCM:
    """Truncated linear uniform structural causal model

    ### Graph model
    Sample all 'valid' edges i.i.d. from Bernoulli(`fill_rate`).

    ### Weight model
    Weights are sampled from Uniform([0.25, 1]).

    ### Noise model
    Noises are uniformly sampled from Uniform([0, 1])."""
    def __init__(
        self,
        n: int,
        fill_rate: float = 0.5,
        randomize_top_order: bool = True,
        type_int: Literal["hard int"] | Literal["soft int"] = "hard int",
        var_change_mech: Literal["increase", "scale"] = "scale",
        var_change: float = 0.25,
        rng: np.random.Generator | int | None = None,
    ) -> None:
        assert n > 0
        self.n = n
        self.fill_rate = fill_rate
        self.type_int = type_int
        self.var_change_mech = var_change_mech
        self.var_change = var_change

        self.rng = np.random.default_rng(rng)

        if randomize_top_order:
            top_order = self.rng.permutation(self.n)
        else:
            top_order = np.arange(self.n, dtype=np.int64)
        self.top_order = top_order
        self.top_order_inverse = np.arange(self.n)
        self.top_order_inverse[self.top_order] = np.arange(self.n)

        adj_mat = np.triu(
            self.rng.random((self.n, self.n)) <= self.fill_rate, 1)

        self.adj_mat = adj_mat[self.top_order_inverse, :][:, self.top_order_inverse]
        self.pa = [np.nonzero(self.adj_mat[:, i])[0] for i in range(self.n)]
        self.ch = [np.nonzero(self.adj_mat[i, :])[0] for i in range(self.n)]

        self.variances = 0.25 + 0.75 * self.rng.random(self.n)

        self.weight_vectors = [
            np.empty((len(self.pa[i]),)) for i in range(self.n)
        ]
        for i in range(self.n):
            k = len(self.pa[i])
            self.weight_vectors[i] = (0.25 + 0.75 * self.rng.random((k,)))

        self._weight_mat = np.zeros((self.n, self.n))
        for i in range(self.n):
            self._weight_mat[i, self.pa[i]] = self.weight_vectors[i]

    def _tr_mat(self, nodes_int: frozenset[int]) -> FloatArray:
        b_a = self._weight_mat.copy()
        v_a = self.variances.copy() ** 0.5
        for node_int in nodes_int:
            b_a[node_int] *= 0 if self.type_int == "hard int" else 0.1
            if self.var_change_mech == "scale":
                v_a[node_int] *= self.var_change
            else:  # "increase"
                v_a[node_int] += self.var_change
        return np.linalg.inv(np.eye(self.n) - b_a) @ np.diagflat(v_a ** 0.5)

    # def _cov_mat(self, nodes_int: frozenset[int]) -> FloatArray:
    #     tr_mat = self._tr_mat(nodes_int)
    #     return tr_mat @ tr_mat.T

    # def _prec_mat(self, nodes_int: frozenset[int]) -> FloatArray:
    #     cov_mat = self._cov_mat(nodes_int)
    #     return np.linalg.inv(cov_mat)

    def sample(
        self,
        nodes_int: Iterable[int] = frozenset(),
        shape: tuple[int, ...] = (),
    ) -> FloatArray:
        nodes_int = frozenset(nodes_int)
        assert nodes_int.issubset(set(range(self.n)))
        noise = self.rng.random(shape + (self.n,))
        sample = noise @ self._tr_mat(nodes_int).T
        return sample


class LinGSCM:
    """Linear Gausian structural causal model

    ### Graph model
    Sample all 'valid' edges i.i.d. from Bernoulli(`fill_rate`).

    ### Weight model
    Weights are sampled from Uniform([0.25, 1]).

    ### Noise model
    Noises are zero mean independent Gaussian with variances sampled
    independently across nodes from Uniform([0.25, 1])."""
    def __init__(
        self,
        n: int,
        fill_rate: float = 0.5,
        randomize_top_order: bool = True,
        type_int: Literal["hard int"] | Literal["soft int"] = "hard int",
        var_change_mech: Literal["increase", "scale"] = "scale",
        var_change: float = 0.25,
        rng: np.random.Generator | int | None = None,
    ) -> None:
        assert n > 0
        self.n = n
        self.fill_rate = fill_rate
        self.type_int = type_int
        self.var_change_mech = var_change_mech
        self.var_change = var_change

        self.rng = np.random.default_rng(rng)

        if randomize_top_order:
            top_order = self.rng.permutation(self.n)
        else:
            top_order = np.arange(self.n, dtype=np.int64)
        self.top_order = top_order
        self.top_order_inverse = np.arange(self.n)
        self.top_order_inverse[self.top_order] = np.arange(self.n)

        adj_mat = np.triu(
            self.rng.random((self.n, self.n)) <= self.fill_rate, 1)

        self.adj_mat = adj_mat[self.top_order_inverse, :][:, self.top_order_inverse]
        self.pa = [np.nonzero(self.adj_mat[:, i])[0] for i in range(self.n)]
        self.ch = [np.nonzero(self.adj_mat[i, :])[0] for i in range(self.n)]

        self.variances = 0.25 + 0.75 * self.rng.random(self.n)

        self.weight_vectors = [
            np.empty((len(self.pa[i]),)) for i in range(self.n)
        ]
        for i in range(self.n):
            k = len(self.pa[i])
            self.weight_vectors[i] = (
                # np.sign(self.rng.random((k,)) - 0.5) *
                (0.25 + 0.75 * self.rng.random((k,))))

        self._weight_mat = np.zeros((self.n, self.n))
        for i in range(self.n):
            self._weight_mat[i, self.pa[i]] = self.weight_vectors[i]

    def _tr_mat(self, nodes_int: frozenset[int]) -> FloatArray:
        b_a = self._weight_mat.copy()
        v_a = self.variances.copy() ** 0.5
        for node_int in nodes_int:
            b_a[node_int] *= 0 if self.type_int == "hard int" else 0.5
            if self.var_change_mech == "scale":
                v_a[node_int] *= self.var_change
            else:  # "increase"
                v_a[node_int] += self.var_change
        return np.linalg.inv(np.eye(self.n) - b_a) @ np.diagflat(v_a ** 0.5)

    def _cov_mat(self, nodes_int: frozenset[int]) -> FloatArray:
        tr_mat = self._tr_mat(nodes_int)
        return tr_mat @ tr_mat.T

    def _prec_mat(self, nodes_int: frozenset[int]) -> FloatArray:
        cov_mat = self._cov_mat(nodes_int)
        return np.linalg.inv(cov_mat)

    def sample(
        self,
        nodes_int: Iterable[int] = frozenset(),
        shape: tuple[int, ...] = (),
    ) -> FloatArray:
        nodes_int = frozenset(nodes_int)
        assert nodes_int.issubset(set(range(self.n)))
        noise = self.rng.standard_normal(shape + (self.n,))
        sample = noise @ self._tr_mat(nodes_int).T
        return sample


### Test
if __name__ == "__main__":
    n = 6
    degree = 2
    fill_rate = n * degree / ((n * (n - 1)) / 2)
    n_samples = 100
    scm = BoxSCM(n, fill_rate)
    samples = scm.sample((n_samples,))
    assert samples.shape == (n_samples, n, 1)
    print(samples[:10, :, 0])
