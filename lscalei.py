from typing import Optional, Tuple
from itertools import permutations
import numpy as np
import numpy.typing as npt

type FloatArray = npt.NDArray[np.floating]
type IntArray = npt.NDArray[np.int_]
type BoolArray = npt.NDArray[np.bool]


def l_scale_i(
    n: int,
    x_samples: FloatArray,
    actions_as_list: list[list[int]],
    hard_intervention: bool,
    gamma: float,
    dim_reduction: bool = True,
    hard_graph_postprocess: bool = False,
) -> Tuple[
    Tuple[FloatArray, BoolArray],
    Optional[Tuple[FloatArray, BoolArray]],
]:
    assert x_samples.ndim == 2
    n_samples, d = x_samples.shape
    print(f"{n = }, {d = }, {n_samples = }")
    assert len(actions_as_list) == n_samples

    actions = list(map(frozenset, actions_as_list))

    if dim_reduction:
        x_svd = np.linalg.svd(x_samples[:n+d], full_matrices=False)
        dec_colbt = x_svd.Vh[:n]
        print(f"{dec_colbt.shape = }")
        x_samples = x_samples @ dec_colbt.T

    # Get the reduced data for actions in mca0
    mca0 = [frozenset([])] + [frozenset([i]) for i in range(n)]
    x_by_mca0 = {a: np.stack([x_samples[i] for i in range(len(actions)) if actions[i] == a]) for a in mca0}

    # This parameter controls the error upper bounds
    min_count = min([len(v) for v in x_by_mca0.values()])

    # We can express the algorithm entirely in terms of covariance & sample prec difference matrices
    x_covs = np.stack([np.cov(x_by_mca0[a], rowvar=False) for a in mca0])
    # x_precs = np.stack([np.linalg.inv(x_covs[i]) for i in range(n + 1)])
    x_precs = np.stack([np.linalg.pinv(x_covs[i]) for i in range(n + 1)])
    rxs = x_precs[1:] - x_precs[0]

    # Run algorithm steps
    enc_est_s = _get_encoder(rxs)

    # Normalize enc estimate
    zhat_covs = enc_est_s @ x_covs @ enc_est_s.T
    enc_est_s /= zhat_covs[0].diagonal()[:, None] ** 0.5
    zhat_covs = enc_est_s @ x_covs @ enc_est_s.T

    # manual pinv construction
    enc_est_s_svd = np.linalg.svd(enc_est_s, full_matrices=False)
    enc_est_s_pt = enc_est_s_svd.U @ np.diagflat(1 / enc_est_s_svd.S) @ enc_est_s_svd.Vh
    rzs = enc_est_s_pt @ rxs @ enc_est_s_pt.T
    dag_est_s, top_order = _get_graph(rzs, gamma)

    # Pack final results when using soft interventions
    if dim_reduction:
        enc_est_s = enc_est_s @ dec_colbt
    soft_results = enc_est_s, dag_est_s

    # Optional hard intervention routine
    hard_results = None
    if hard_intervention:
        # print(f"{zhat_covs.shape}")
        unmix_mat, dag_est_h = _unmixing_procedure(
            zhat_covs[1:],
            rzs,
            top_order,
            gamma)
        enc_est_h = unmix_mat @ enc_est_s
        hard_results = enc_est_h, dag_est_h

    return soft_results, hard_results


def _get_encoder(rxs: FloatArray) -> FloatArray:
    n, _, d = rxs.shape
    enc_est = np.zeros((n, d))
    for i in range(n):
        enc_est[i] = np.linalg.svd(rxs[i], full_matrices=False).Vh[0]
    return enc_est


def _get_graph(
    rzs: FloatArray,
    gamma: float = 0.1,
    hard_intervention: bool = False,
) -> Tuple[BoolArray, IntArray]:
    n, _, _ = rzs.shape
    dag_est_wo_th = np.stack([np.linalg.vector_norm(rzs[i], axis=0) for i in range(n)]).T

    #### DEBUG ####
    # print("Prec diff before thresholding:", dag_est_wo_th.round(2), sep='\n')
    #### DEBUG ####

    dag_est = dag_est_wo_th > gamma
    np.fill_diagonal(dag_est, False)
    dag_est, top_order = _closest_dag(dag_est)
    if not hard_intervention:
        dag_est = _transitive_closure(dag_est)
    return dag_est, top_order


def _unmixing_procedure(
    z_covs: FloatArray,
    rzs: FloatArray,
    top_order: IntArray,
    gamma: float = 0.1,
) -> tuple[FloatArray, BoolArray]:
    n = z_covs.shape[0]

    unmix_mat = np.eye(n)
    for k in range(n):
        ck = unmix_mat @ z_covs[top_order[k]]
        a_mat = ck[np.ix_(top_order[:k], top_order[:k])]
        b_vec = ck[top_order[:k], top_order[k]]
        unmix_mat[top_order[k], top_order[:k]] = np.linalg.solve(a_mat, -b_vec)

    # Re-estimate the graph
    unmix_it = np.linalg.inv(unmix_mat).T
    # print(f"{unmix_it.shape}")
    # print(f"{rzs.shape}")
    rzs = unmix_it @ rzs @ unmix_it.T
    dag_est, _top_order = _get_graph(rzs, gamma, hard_intervention=True)

    return unmix_mat, dag_est


def _transitive_closure(g: BoolArray) -> BoolArray:
    ATOL = 1e-7
    n = g.shape[0]
    series = np.linalg.inv(np.eye(n) - g.astype(np.floating))
    series_nz = np.abs(series) > ATOL
    np.fill_diagonal(series_nz, False)
    return series_nz

def _closest_dag(g: BoolArray) -> Tuple[BoolArray, IntArray]:
    n = g.shape[0]
    np.fill_diagonal(g, False)
    best_perm = np.arange(n)
    best_perm_trius = np.triu(g[np.ix_(best_perm, best_perm)], 1).sum()
    for perm in map(np.array, permutations(np.arange(n))):
        perm_trius = np.triu(g[np.ix_(perm, perm)], 1).sum()
        if perm_trius > best_perm_trius:
            best_perm_trius = perm_trius
            best_perm = perm
    inv_best_perm = np.arange(n)
    inv_best_perm[best_perm] = np.arange(n)
    g = g[np.ix_(best_perm, best_perm)]
    g = np.triu(g, 1)
    g = g[np.ix_(inv_best_perm, inv_best_perm)]
    return g, best_perm
