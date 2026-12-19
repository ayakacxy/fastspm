"""Numba kernels for nonlinear deformation gradients, matching terms, and FMG packing."""

from numba import njit, prange
import numpy as np


@njit(cache=True, parallel=True)
def _maximum_gradient(field):
    # Each derivative is bounded by the four parallel edges in the cell.
    nx, ny, nz = field.shape[:3]
    largest = 0.
    for plane in prange(nx - 1):
        i = np.int64(plane)
        local = 0.
        for j in range(ny - 1):
            for k in range(nz - 1):
                bound = 0.
                for axis in range(3):
                    peak = 0.
                    for a in range(2):
                        for b in range(2):
                            x = i if axis == 0 else i + a
                            y = j if axis == 1 else j + (a if axis == 0 else b)
                            z = k if axis == 2 else k + b
                            squared = 0.
                            for c in range(3):
                                delta = field[x + (axis == 0), y + (axis == 1), z + (axis == 2), c] - field[x, y, z, c]
                                squared += delta * delta
                            peak = max(peak, squared)
                    bound += peak
                local = max(local, bound)
        largest = max(largest, local)
    return np.sqrt(largest)



@njit(cache=True, parallel=True)
def _warped_points(selected, field, indices, matrix):
    result = np.empty((len(indices), 3), dtype=np.float64)
    for row in prange(len(indices)):
        index = indices[row]
        x = np.float64(selected[row, 0] + field[index, 0])
        y = np.float64(selected[row, 1] + field[index, 1])
        z = np.float64(selected[row, 2] + field[index, 2])
        for c in range(3):
            result[row, c] = matrix[c, 0]*x + matrix[c, 1]*y + matrix[c, 2]*z + matrix[c, 3]
    return result



@njit(cache=True, parallel=True)
def _matching_term(base, derivatives, likelihood, weights, matrix, indices, gradient):
    cost = 0.
    for row in prange(len(base)):
        joint = observation = 0.
        for k in range(6):
            prior = base[row, k] * weights[k]
            joint += prior
            observation += prior * likelihood[row, k]
        probability = observation / joint
        # spm_preproc8 uses eps in the derivative denominator and eps^2
        # per tissue in the baseline log likelihood.
        eps = np.finfo(np.float64).eps
        cost -= np.log(probability + (6 * eps**2 if derivatives.shape[0] else 0.))
        if derivatives.shape[0]:
            for axis in range(3):
                slope = 0.
                for k in range(6):
                    slope += derivatives[row, k, axis] * weights[k] * (likelihood[row, k] - probability)
                for c in range(3):
                    gradient[indices[row], c] += slope * matrix[axis, c] / (joint * (probability + eps))
    return cost



@njit(cache=True, parallel=True)
def _pack_fmg(gradient, momentum, hessian, rhs):
    # Write the six outer products and force directly into SPM's component planes.
    nx, ny, nz = gradient.shape[:3]
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                x, y, z = gradient[i, j, k]
                hessian[i, j, k, 0] = x*x
                hessian[i, j, k, 1] = y*y
                hessian[i, j, k, 2] = z*z
                hessian[i, j, k, 3] = x*y
                hessian[i, j, k, 4] = x*z
                hessian[i, j, k, 5] = y*z
                for c in range(3):
                    rhs[i, j, k, c] = gradient[i, j, k, c] - momentum[i, j, k, c]

