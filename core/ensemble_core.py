"""Exact lag constraints, minimum-energy coefficients and Eqs.38-40 D design."""
from __future__ import annotations
import numpy as np
from scipy.linalg import svd, eigh, cho_factor, cho_solve
from .cosmic_2l_core import canonicalize_columns, qam16_modulate, haar_unitary
def constraints(previous, ops, n):
    """Contract prior coefficient vectors with cached operators to form the current R."""
    block = ops[n] if isinstance(ops, (list, tuple)) else ops[n, :n]
    ks = block.shape[-1]
    if n == 0:
        return np.zeros((0, ks), complex)
    return np.einsum('ia,ilab->ilb', np.asarray(previous).conj(), block, optimize=True).reshape(-1, ks)


def kernel(R, ks):
    """Use an SVD rank test to return the entire admissible coefficient null space."""
    if len(R) == 0:
        return (np.eye(ks, dtype=complex), 0)
    _, s, vh = svd(R, full_matrices=True, check_finite=False)
    rank = int(np.count_nonzero(s > max(R.shape) * np.finfo(float).eps * s[0]))
    return (vh[rank:].conj().T, rank)


def energy_solution(R, D, d, floor=1e-10, B=None):
    """Solve the data-preserving minimum-energy problem through positive null-space overlap."""
    if B is None:
        B, rank = kernel(R, len(D))
    else:
        rank = len(D) - B.shape[1]
    O = B.conj().T @ D
    M = O.conj().T @ O
    ev = eigh(M, eigvals_only=True, check_finite=False)
    if ev[0] <= floor:
        raise RuntimeError(f'Infeasible overlap eigenvalue {ev[0]:.3e}')
    alpha = B @ O @ cho_solve(cho_factor(M, check_finite=False), d, check_finite=False)
    return (alpha, alpha - D @ d, rank, float(ev[0]), float(ev[-1] / ev[0]))


def objective_gradient(D, bases, floor=1e-08, gradient=True):
    """Evaluate the sampled inverse-trace objective and its real complex-matrix gradient."""
    cost, grad, minimum = (0.0, np.zeros_like(D), 1.0)
    identity = np.eye(D.shape[1])
    for B in bases:
        O = B.conj().T @ D
        M = O.conj().T @ O
        ev = eigh(M, eigvals_only=True, check_finite=False)
        minimum = min(minimum, float(ev[0]))
        if ev[0] <= floor:
            return (np.inf, grad, minimum)
        inv = cho_solve(cho_factor(M, check_finite=False), identity, check_finite=False)
        cost += np.trace(inv).real - D.shape[1]
        if gradient:
            grad -= 2 * B @ O @ (inv @ inv)
    return (float(cost / len(bases)), grad / len(bases), minimum)


def optimize(D0, bases, iterations=12, initial='best'):
    """Choose a training-only feasible start and accept decreasing QR-retracted tangent steps."""
    meanP = sum((B @ B.conj().T for B in bases)) / len(bases)
    _, V = eigh(meanP, check_finite=False)
    eigenD = V[:, -D0.shape[1]:]
    costs = [objective_gradient(D, bases, gradient=False)[0] for D in (D0, eigenD)]
    selected = 0 if initial == 'random' else int(np.argmin(costs))
    D = (D0 if selected == 0 else eigenD).copy()
    history = [costs[selected]]
    if not np.isfinite(history[0]):
        raise RuntimeError('No feasible training initialization')
    for _ in range(iterations):
        cost, G, _ = objective_gradient(D, bases)
        tangent = G - D @ ((D.conj().T @ G + G.conj().T @ D) / 2)
        norm = np.linalg.norm(tangent)
        if norm < 1e-07:
            break
        tangent /= max(float(norm), 1.0)
        accepted = False
        for step in (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001):
            trial = np.linalg.qr(D - step * tangent)[0]
            value = objective_gradient(trial, bases, gradient=False)[0]
            if value < cost - 1e-10:
                D = trial
                history.append(value)
                accepted = True
                break
        if not accepted:
            break
    final, _, minimum = objective_gradient(D, bases, gradient=False)
    return (D, dict(random_trace=costs[0], eigen_trace=costs[1], selected_initialization=['random', 'mean_projector'][selected], initial_trace=history[0], final_trace=final, min_training_eigenvalue=minimum, iterations=len(history) - 1, history=history))


def transmit(config, ops, bases, data, cosmic=False):
    """Build actual sequential coefficients and normalize each antenna to its fixed energy budget."""
    previous = []
    alphas = []
    scales = []
    rows = []
    for n, d in enumerate(data):
        R = constraints(previous, ops, n)
        if cosmic:
            B, rank = kernel(R, config.key_dimension)
            B = canonicalize_columns(B[:, :config.cosmic_dimensions[n]])
            alpha = B @ d
            u = np.zeros_like(alpha)
            mineig = cond = 1.0
        else:
            B = None
            alpha, u, rank, mineig, cond = energy_solution(R, bases[n], d)
        gamma = float(np.sqrt(config.energy_per_antenna / np.vdot(alpha, alpha).real))
        previous.append(gamma * alpha)
        alphas.append(alpha)
        scales.append(gamma)
        rows.append(dict(antenna=n + 1, rank=rank, auxiliary_energy=float(np.vdot(u, u).real), data_energy=float(np.vdot(d, d).real), scale_squared=gamma ** 2, min_overlap_eigenvalue=mineig, overlap_condition=cond, constraint_residual=float(np.linalg.norm(R @ alpha) / max(np.linalg.norm(alpha), 1e-30)), data_leakage=0.0 if cosmic else float(np.linalg.norm(bases[n].conj().T @ u)), transmitted_energy=float(np.vdot(previous[-1], previous[-1]).real), scaled_auxiliary_energy=gamma ** 2 * float(np.vdot(u, u).real), basis=B))
    return (alphas, np.asarray(scales), rows)


def cosmic_receive(config, ops, alpha, scales, channel, noise):
    """Reconstruct each sequential reference basis from earlier noisy coefficient estimates."""
    detected = []
    previous = []
    for n in range(config.n_antennas):
        estimate = alpha[n] + noise[n] / (channel[n] * scales[n])
        R = constraints(previous, ops, n)
        B, _ = kernel(R, config.key_dimension)
        B = canonicalize_columns(B[:, :config.cosmic_dimensions[n]])
        detected.append(B.conj().T @ estimate)
        previous.append(scales[n] * estimate)
    return detected

