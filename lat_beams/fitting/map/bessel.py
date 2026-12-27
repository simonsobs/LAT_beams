r"""
Fit and evaluate a Bessel+multipole beam model with an $r^{-3}$ wing.

The full beam model is:

$$
M(r,\theta)
=
[1-w(r,\theta)]
\left[
b_{\rm core}
+
\sum_{n_0 = 0}^{n_{bessel}}
\sum_{n_1 = 0}^{n_0}
\frac{J_{n_0}(\ell_{\max}r)}{\ell_{\max}r}
\frac{J_{n_1}(\ell_{\max}r)}{\ell_{\max}r}
\left(
a_{n_0,n_1,0}
+
\sum_{m=1}^{n_{multipole}}
\left[
a_{n_0,n_1,m,c}\cos(m\theta)
+
a_{n_0,n_1,m,s}\sin(m\theta)
\right]
\right)
\right]
+
w(r,\theta)
\frac{\exp[F(\theta)c_a]}{r^3}
+
b,
$$

where

$$
F(\theta)
=
\left[
1,\,
\cos\theta,\,
\sin\theta,\,
\ldots,\,
\cos(N\theta),\,
\sin(N\theta)
\right],
$$

and

$$
r_0(\theta)=\exp[F(\theta)c_{r_0}]
$$

The wing transition is

$$
w(r,\theta)
=
\begin{cases}
0, & r \leq r_0-\delta/2,\\
10u^3-15u^4+6u^5,
    & r_0-\delta/2 < r < r_0+\delta/2,\\
1, & r \geq r_0+\delta/2,
\end{cases}
$$

with

$$
\delta=\frac{0.3r_0}{p},
\qquad
u=\frac{r-(r_0-\delta/2)}{\delta}.
$$

`fit_bessel_map` fits the model using variable projection. For
fixed wing parameters, the Bessel-core coefficients and offsets are
solved with a weighted linear least-squares problem, while the wing
parameters are optimized nonlinearly. The nonlinear fit uses an
analytic Jacobian, Fourier regularization, and a penalty against
negative model values.

If requested, the fit covariance is computed from the joint
Gauss-Newton Hessian, including the linear-nonlinear cross-covariance.
`bessel_profile_covariance` propagates this covariance to radial
profiles and beam window functions.

See the individual function docstrings for details.
"""

from typing import Optional, cast

import numba
import numpy as np
import scipy.linalg
import scipy.optimize
from astropy import units as u
from healpy.sphtfunc import beam2bl
from jaxtyping import Float
from np_cache import np_lru_cache
from numpy.typing import NDArray
from pixell import curvedsky, enmap
from pixell.enmap import ndmap
from scipy.interpolate import PchipInterpolator
from sotodlib.core import AxisManager, IndexAxis, LabelAxis

from ...beam_utils import norm_prof_to_ref, radial_profile_lin
from ..core import bessel_term_cached
from .cov import (
    apply_harm_noise,
    empirical_profile_covariance,
    estimate_noise_ps2d,
    invscale,
)


def _bessel_core_matrix(
    r: Float[NDArray, "n_pixels"],
    theta: Float[NDArray, "n_pixels"],
    ell_max: float,
    n_bessel: int,
    idx: NDArray[np.integer],
) -> Float[NDArray, "n_pixels n_core"]:
    """Construct Bessel/multipole columns in the order specified by `idx`."""
    terms = np.column_stack(
        [
            cast(NDArray[np.floating], bessel_term_cached(r, ell_max, n))
            for n in range(n_bessel)
        ]
    )
    X = np.empty((len(r), len(idx)))
    for j, (n0, n1, m, term) in enumerate(idx):
        angular = 1.0 if m == 0 else (np.sin(m * theta) if term else np.cos(m * theta))
        X[:, j] = terms[:, n0] * terms[:, n1] * angular
    return np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def solve_linear_system(
    params: Float[NDArray, "n_params"],
    r: Float[NDArray, "n_pixels"],
    y: Float[NDArray, "n_pixels"],
    w: Float[NDArray, "n_pixels"],
    B_core: Float[NDArray, "n_pixels n_core"],
    Bs: Float[NDArray, "n_pixels n_linear"],
    F_mat_T: Float[NDArray, "n_pixels n_ang"],
    scale: Float[NDArray, "n_linear"],
    n_core: int,
    linear_ridge: float,
) -> tuple[
    Float[NDArray, "n_linear"],
    Float[NDArray, "n_pixels"],
    Float[NDArray, "n_pixels"],
    Float[NDArray, "n_pixels"],
    Float[NDArray, "n_pixels"],
    tuple[NDArray[np.floating], bool],
]:
    r"""
    Solve the profiled linear system for fixed nonlinear parameters.

    For fixed wing parameters the beam model is linear in the
    Bessel-core coefficients and global offset. The solved
    coefficients satisfy

    $$
    (X^T X + R)c = X^T y',
    $$

    where

    $$
    X = \left[ (1-w_{\rm wing})B_{\rm core}, 1 \right]
    $$

    and

    $$
    y' = y - w_{\rm wing}W
    $$

    Parameters
    ----------
    params : Float[NDArray, "n_params"]
        Nonlinear wing parameter vector.
    r : Float[NDArray, "n_pixels"]
        Radii of fitting pixels.
    y : Float[NDArray, "n_pixels"]
        Weighted data vector.
    w : Float[NDArray, "n_pixels"]
        Pixel weights.
    B_core : Float[NDArray, "n_pixels n_core"]
        Unweighted Bessel design matrix.
    Bs : Float[NDArray, "n_pixels n_linear"]
        Scaled weighted design matrix.
    F_mat_T : Float[NDArray, "n_pixels n_ang"]
        Fourier design matrix.
    scale : Float[NDArray, "n_linear"]
        Column scaling factors.
    n_core : int
        Number of Bessel coefficients.
    linear_ridge : float
        Ridge regularization strength.

    Returns
    -------
    linear : Float[NDArray, "n_linear"]
        Solved linear parameters.
    model_weighted : Float[NDArray, "n_pixels"]
        Weighted beam model.
    pure_core : Float[NDArray, "n_pixels"]
        Core component.
    pure_wing : Float[NDArray, "n_pixels"]
        Wing component.
    wing_weight : Float[NDArray, "n_pixels"]
        Transition weight.
    cho : tuple[NDArray[np.floating], bool]
        Cholesky factorization of the normal matrix.
    """
    n_ang = (len(params) - 1) // 2

    loga_coeff = params[:n_ang]
    logr_coeff = params[n_ang : 2 * n_ang]
    p_val = params[-1]

    pure_wing, wing_weight = fast_wing_transition(
        r, loga_coeff, logr_coeff, p_val, F_mat_T
    )
    q = 1.0 - wing_weight

    X = np.column_stack([Bs[:, :-1] * q[:, None], Bs[:, -1]])
    wing_weighted = pure_wing * wing_weight * w
    rhs = y - wing_weighted
    A = X.T @ X

    A[:n_core, :n_core] += linear_ridge * np.eye(n_core)
    b = X.T @ rhs
    cho = scipy.linalg.cho_factor(A, lower=True, check_finite=False)
    linear_scaled = scipy.linalg.cho_solve(cho, b, check_finite=False)
    linear = linear_scaled / scale
    pure_core = B_core @ linear[:-1]
    global_offset = linear[-1]

    model = q * pure_core + wing_weight * pure_wing + global_offset

    return (
        linear,
        model * w,
        pure_core,
        pure_wing,
        wing_weight,
        cho,
    )


@numba.jit(nopython=True, fastmath=True, cache=True)
def fast_wing_transition(
    r_fit: Float[NDArray, "n_pixels"],
    loga_coeff: Float[NDArray, "n_ang"],
    logr_coeff: Float[NDArray, "n_ang"],
    p_val: float,
    F_mat_T: Float[NDArray, "n_pixels n_ang"],
) -> tuple[Float[NDArray, "n_pixels"], Float[NDArray, "n_pixels"]]:
    r"""
    The wing parameterization and transition equations are given in the
    module docstring. This function evaluates them at the supplied radial
    coordinates and Fourier design matrix.

    The transition sharpness is clipped to $0.5 \leq p \leq 20$, and the
    radius and amplitude are floored/capped as needed for numerical stability.

    Parameters
    ----------
    r_fit : Float[NDArray, "n_pixels"]
        Radial coordinates of the fitted pixels, in radians.
    loga_coeff : Float[NDArray, "n_ang"]
        Fourier coefficients of $\log a(\theta)$.
    logr_coeff : Float[NDArray, "n_ang"]
        Fourier coefficients of $\log r_0(\theta)$.
    p_val : float
        Logarithm of the transition sharpness, $\log p$.
    F_mat_T : Float[NDArray, "n_pixels n_ang"]
        Transposed Fourier design matrix with shape
        `(n_pixels, n_fourier)`.

    Returns
    -------
    pure_wing : Float[NDArray, "n_pixels"]
        Unblended wing model $a(\theta)/r^3$ at each fitted pixel.
    wing_weight : Float[NDArray, "n_pixels"]
        Core-to-wing mixing weight, ranging from 0 to 1.
    """
    loga = F_mat_T @ loga_coeff
    logr = F_mat_T @ logr_coeff
    a = np.exp(loga)
    r0 = np.exp(logr)
    p = max(0.5, min(20.0, np.exp(p_val)))

    n_fit = len(r_fit)
    pure_wing = np.empty(n_fit)
    wing_weight = np.empty(n_fit)

    for i in range(n_fit):
        r = max(r_fit[i], 1e-5)
        r0_i = max(r0[i], 1e-4)
        delta = 0.3 * r0_i / p
        r_lo = r0_i - 0.5 * delta
        r_hi = r0_i + 0.5 * delta

        if r <= r_lo:
            weight = 0.0
        elif r >= r_hi:
            weight = 1.0
        else:
            u = (r - r_lo) / delta
            weight = u**3 * (10.0 + u * (-15.0 + 6.0 * u))

        wing_weight[i] = weight
        wing = min(a[i], 1e20) / r**3
        pure_wing[i] = wing if np.isfinite(wing) else 0.0

    return pure_wing, wing_weight


def wing_model_derivatives(
    r: Float[NDArray, "n_pixels"],
    F_mat_T: Float[NDArray, "n_pixels n_ang"],
    loga_coeff: Float[NDArray, "n_ang"],
    logr_coeff: Float[NDArray, "n_ang"],
    p_val: float,
    core: Float[NDArray, "n_pixels"],
) -> tuple[
    Float[NDArray, "n_pixels"],
    Float[NDArray, "n_pixels"],
    Float[NDArray, "n_pixels"],
    Float[NDArray, "n_pixels n_ang"],
    Float[NDArray, "n_pixels n_ang"],
    Float[NDArray, "n_pixels"],
]:
    r"""
    Evaluate the wing model and its derivatives.

    The blended beam model is

    $$
    M = (1 - w_{\rm wing}) C + w_{\rm wing} W
    $$

    where

    $$
    W(r,\theta) = \frac{a(\theta)}{r^3}.
    $$

    This helper returns the wing model, transition weight,
    and derivatives of the blended model with respect to all
    nonlinear wing parameters.

    Parameters
    ----------
    r : Float[NDArray, "n_pixels"]
        Pixel radii in radians.
    F_mat_T : Float[NDArray, "n_pixels n_ang"]
        Fourier design matrix.
    loga_coeff : Float[NDArray, "n_ang"]
        Fourier coefficients of $\log a(\theta)$.
    logr_coeff : Float[NDArray, "n_ang"]
        Fourier coefficients of $\log r_0(\theta)$.
    p_val : float
        Logarithm of the transition sharpness.
    core : Float[NDArray, "n_pixels"]
        Core model evaluated on the same pixels.

    Returns
    -------
    pure_wing : Float[NDArray, "n_pixels"]
        Unblended wing model.
    wing_weight : Float[NDArray, "n_pixels"]
        Transition weight.
    q : Float[NDArray, "n_pixels"]
        Core weight
    dmodel_a : Float[NDArray, "n_pixels n_ang"]
        Derivative of the blended model with respect
        to the wing-amplitude coefficients.
    dmodel_r0 : Float[NDArray, "n_pixels n_ang"]
        Derivative of the blended model with respect
        to the transition-radius coefficients.
    dmodel_p : Float[NDArray, "n_pixels 1"]
        Derivative of the blended model with respect
        to log p.
    """
    pure_wing, wing_weight = fast_wing_transition(
        r, loga_coeff, logr_coeff, p_val, F_mat_T
    )
    q = 1.0 - wing_weight
    logr = F_mat_T @ logr_coeff
    r0 = np.exp(logr)
    p = np.clip(np.exp(p_val), 0.5, 20.0)
    rr = np.maximum(r, 1e-5)
    r0_safe = np.maximum(r0, 1e-4)
    ratio = rr / r0_safe
    u = 0.5 + (p / 0.3) * (ratio - 1.0)
    inside = (u > 0.0) & (u < 1.0)
    dsdu = np.zeros_like(u)
    ui = u[inside]
    dsdu[inside] = 30.0 * ui**2 * (1.0 - ui) ** 2
    du_dlogr0 = -(p / 0.3) * ratio
    du_dlogp = (p / 0.3) * (ratio - 1.0)
    dw_dlogr0 = dsdu * du_dlogr0
    dw_dlogp = dsdu * du_dlogp
    dw_dlogr0[~inside] = 0.0
    dw_dlogp[~inside] = 0.0
    dwing_dloga = pure_wing[:, None] * F_mat_T
    wing_minus_core = pure_wing - core
    dmodel_a = wing_weight[:, None] * dwing_dloga
    dmodel_r0 = wing_minus_core[:, None] * dw_dlogr0[:, None] * F_mat_T
    dmodel_p = wing_minus_core * dw_dlogp

    return pure_wing, wing_weight, q, dmodel_a, dmodel_r0, dmodel_p


def bessel_beam(
    posmap: Float[ndmap, "2 nx ny"],
    xi0: float,
    eta0: float,
    ell_max: float,
    amps: Float[NDArray, "n_bessel n_bessel n_multipoles 2"],
    bessel_off: float,
    wing_params: Float[NDArray, "n_wing_params"],
    off: float,
    base_beams: Optional[Float[NDArray, "n_terms nx ny"]] = None,
    f_basis: Optional[tuple[Float[NDArray, "nx*ny 1+2*n_terms"], list, list]] = None,
) -> Float[ndmap, "nx ny"]:
    r"""
    Evaluate a fitted Bessel-core plus smooth $r^{-3}$-wing beam model.

    The full model and its parameterization are described in the module
    docstring. In particular, the Bessel core is evaluated using the
    normalized terms

    $$
    \frac{J_n(\ell_{\max}r)}{\ell_{\max}r}
    $$

    which are then summed up as the multipole expansion of the pairwise products
    of the Bessel terms.

    The wing and transition is evaluated by `fast_wing_transition`
    using the same implementation as the fitting code.

    Parameters
    ----------
    posmap : Float[ndmap, "2 nx ny"]
        Two-dimensional coordinate maps ``(eta, xi)`` in radians.
    xi0 : float
        Beam center in the ``xi`` coordinate, in radians.
    eta0 : float
        Beam center in the ``eta`` coordinate, in radians.
    ell_max : float
        Maximum multipole used to construct the Bessel basis.
    amps : Float[NDArray, "n_bessel n_bessel n_multipoles 2"]
        Bessel/multipole coefficients. The final axis contains cosine and
        sine coefficients.
    bessel_off : float
        Additive offset applied to the Bessel core.
    wing_params : Float[NDArray, "n_params"]
        Nonlinear wing parameters passed to `fast_wing_transition`.
    off : float
        Global additive model offset.

    Returns
    -------
    ndmap
        Model evaluated on the same two-dimensional grid as ``posmap``.
    """

    n_bessel = amps.shape[0]
    n_multipoles = amps.shape[2]
    n_ang = 1 + 2 * n_multipoles

    eta, xi = posmap
    xi_rel = xi - xi0
    eta_rel = eta - eta0
    theta = np.arctan2(eta_rel, xi_rel)
    r = np.hypot(xi_rel, eta_rel)

    orig_shape = r.shape
    r_flat = r.ravel()
    theta_flat = theta.ravel()
    n_pixels = r_flat.size

    # Fourier basis for the angular dependence.
    if f_basis is None:
        F_mat = np.empty((n_ang, n_pixels), dtype=float)
        F_mat[0] = 1.0
        cos_m_theta, sin_m_theta = [], []
        if n_multipoles:
            m = np.arange(1, n_multipoles + 1)[:, None]
            cos_m_theta = np.cos(m * theta_flat)
            sin_m_theta = np.sin(m * theta_flat)

            for i in range(n_multipoles):
                F_mat[1 + 2 * i] = cos_m_theta[i]
                F_mat[2 + 2 * i] = sin_m_theta[i]
        F_mat_T = F_mat.T
    else:
        F_mat_T, cos_m_theta, sin_m_theta = f_basis

    # Construct the Bessel pair basis.
    n0, n1 = np.triu_indices(n_bessel)
    if base_beams is None:
        b_terms = np.column_stack(
            [bessel_term_cached(r_flat, ell_max, n) for n in range(n_bessel)]  # type: ignore
        )
        base_beams = np.nan_to_num(
            b_terms[:, n0] * b_terms[:, n1],
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    if base_beams is None:
        raise ValueError("Didn't compute base beams?")

    # Reconstruct the pure Bessel/multipole core.
    core_flat = np.full(n_pixels, bessel_off, dtype=float)

    for pair_idx, (i0, i1) in enumerate(zip(n0, n1)):
        pair_beam = base_beams[:, pair_idx]

        for m_idx in range(n_multipoles):
            c = amps[i0, i1, m_idx, 0]
            if c != 0:
                angular = 1.0 if m_idx == 0 else cos_m_theta[m_idx - 1]
                core_flat += c * pair_beam * angular

            if m_idx > 0:
                s = amps[i0, i1, m_idx, 1]
                if s != 0:
                    core_flat += s * pair_beam * sin_m_theta[m_idx - 1]

    # Evaluate the wing and transition using the same implementation as
    # the fitting code.
    _, wing_weight = fast_wing_transition(
        r_flat,
        wing_params[:n_ang],
        wing_params[n_ang : 2 * n_ang],
        wing_params[-1],
        F_mat_T,
    )

    loga = F_mat_T @ wing_params[:n_ang]
    a = np.exp(loga)

    pure_wing = np.nan_to_num(
        a / np.maximum(r_flat, 1e-5) ** 3,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    model = ((1.0 - wing_weight) * core_flat + wing_weight * pure_wing + off).reshape(
        orig_shape
    )
    return ndmap(model.reshape(orig_shape), posmap.wcs)


def bessel_beam_from_aman(
    posmap: Float[ndmap, "2 nx ny"],
    aman: AxisManager,
    base_beams: Optional[Float[NDArray, "n_terms nx ny"]] = None,
    f_basis: Optional[tuple[Float[NDArray, "nx*ny 1+2*n_terms"], list, list]] = None,
) -> Float[ndmap, "nx ny"]:
    """
    Evaluate a fitted Bessel beam from an `AxisManager`.

    Parameters
    ----------
    posmap : Float[ndmap, "2 nx ny"]
        Two-dimensional beam-coordinate maps `(eta, xi)` in radians.
    aman : AxisManager
        Fitted parameter container produced by `fit_bessel_map`.

    Returns
    -------
    beam_model : Float[ndmap, "nx ny"]
        Beam model evaluated on `posmap` using the fitted parameters.
    """
    xi0 = cast(u.Quantity, aman.gauss.xi0)
    eta0 = cast(u.Quantity, aman.gauss.eta0)

    ell_max = cast(float, aman.bessel.ell_max.value)
    amps = cast(NDArray[np.floating], aman.bessel.amps.value)
    bessel_off = cast(float, aman.bessel.bessel_off.value)
    wing_params = cast(NDArray[np.floating], aman.bessel.wing_params.value)
    off = cast(float, aman.bessel.off.value)

    return bessel_beam(
        posmap,
        float(xi0.to(u.radian).value),
        float(eta0.to(u.radian).value),
        ell_max,
        amps,
        bessel_off,
        wing_params,
        off,
        base_beams,
        f_basis=f_basis,
    )


def fit_bessel_map(
    imap: Float[ndmap, "nx ny"],
    ivar: Float[ndmap, "nx ny"],
    posmap: Float[ndmap, "2 nx ny"],
    guess: AxisManager,
    map_units: str = "pW",
    n_bessel: int = 10,
    n_multipoles: int = 5,
    d: u.Quantity = 6 * u.m,
    lmd: u.Quantity = 3.3 * u.mm,
    mask_size: float = np.inf,
    n_sigma: float = 5,
    skip_multipoles: list[int] = [],
    calc_cov: bool = False,
    n_opt_pixels: int = 6000,
    linear_ridge: float = 1e-6,
    fourier_penalty: float = 0.01,
    negative_penalty: float = 10.0,
) -> tuple[AxisManager, Float[ndmap, "nx ny"]]:
    r"""
    Fit a Bessel+multipole core plus a smooth positive $r^{-3}$ wing.

    The detailed model definition is implemented by `bessel_beam`; this
    function is mainly concerned with setting up and solving the fit.

    The fit separates the parameters into nonlinear wing parameters and
    linear Bessel-core coefficients. For fixed nonlinear parameters, the
    model is linear in the Bessel coefficients, so those coefficients are
    solved analytically at every nonlinear iteration. This is a
    variable-projection-style fit: `least_squares` only searches over the
    wing parameters while the linear parameters are eliminated by a small
    weighted least-squares solve.

    The nonlinear parameters are the Fourier coefficients describing the
    wing amplitude and transition radius, plus the logarithm of the
    transition sharpness:

    $$
    \mathbf{p} =
    \left[
        \log a_k,\,
        \log r_{0,k},\,
        \log p
    \right]
    $$

    At each nonlinear iteration the wing parameters are evaluated on the
    optimization pixels. The resulting wing weight is `w_wing`, and the
    weighted design matrix for the linear solve is

    $$
    X =
    \begin{bmatrix}
        (1-w_{\rm wing}) B_1 &
        \cdots &
        (1-w_{\rm wing}) B_{N_{\rm core}} &
        1
    \end{bmatrix}
    $$

    The wing contribution is moved to the right-hand side:

    $$
    \mathbf{y}' = \mathbf{y} - w_{\rm wing}\mathbf{W}
    $$

    The linear coefficients are then found from

    $$
    (X^T X + R)\mathbf{c} = X^T\mathbf{y}'
    $$

    where `R` is a small ridge applied only to the Bessel-core
    coefficients. The solve is performed with a Cholesky factorization.

    The Bessel design matrix is expensive to construct, so it is computed
    once for all valid pixels and then reused throughout the nonlinear
    optimization. In particular, the individual Bessel terms and all
    pairwise products are stored in `base_beams`. The angular Fourier
    factors are also computed once and stored in `cos_m_theta`,
    `sin_m_theta`, and `F_mat_T`.

    The Bessel design matrix is column-scaled before the linear solve.
    If `B` is the unscaled design matrix and `w` contains the pixel
    weights, the stored matrix is

    $$
    B_s =
    \frac{B \odot w}{s},
    \qquad
    s_j =
    \left\|
        (B_{\cdot j} \odot w)
    \right\|_2
    $$

    This keeps the columns of the normal matrix reasonably conditioned.
    The solved coefficients are transformed back to the original
    normalization by dividing by the same scale factors.

    Only `n_opt_pixels` pixels are used during the nonlinear optimization.
    The selection is deterministic and is spread across radial bins and
    approximately uniformly in angle. This is mainly a speed optimization:
    the expensive nonlinear search only needs a representative sample of
    the map. After the nonlinear parameters have converged, the linear
    coefficients are solved one final time using every valid fitting pixel.

    The nonlinear residual contains three pieces: the weighted map
    residual, Fourier regularization, and a penalty against negative
    model values:

    $$
    \mathbf{r} =
    \begin{bmatrix}
        \mathbf{M}_w-\mathbf{y}_w \\
        \mathrm{fourier_penalty}\,\mathbf{q} \\
        P_{\rm neg}
    \end{bmatrix}
    $$

    The Fourier regularization acts only on the non-constant angular
    coefficients:

    $$
    \mathbf{q} =
    \begin{bmatrix}
        \log a_1,\ldots,\log a_{N-1},
        \log r_{0,1},\ldots,\log r_{0,N-1}
    \end{bmatrix}
    $$

    The negative-model penalty is

    $$
    P_{\rm neg} = 10 \sqrt{ \sum_i \left[ \max(0,-M_i)w_i \right]^2 }
    $$

    An analytic Jacobian is supplied to `scipy.optimize.least_squares`,
    avoiding finite-difference evaluations of the nonlinear residual.

    For the wing amplitude,

    $$
    W = \frac{a}{r^3}
    $$

    and since the amplitude is parameterized as `log(a)`, its derivative
    with respect to a Fourier coefficient is

    $$
    \frac{\partial W_i} {\partial \log a_k} = W_i F_{ik}
    $$

    The transition coordinate can be written as

    $$
    u = \frac{1}{2} + \frac{p}{0.3} \left( \frac{r}{r_0}-1 \right)
    $$

    Inside the transition region the wing weight is the quintic
    smoothstep

    $$
    s(u) = 10u^3 - 15u^4 + 6u^5
    $$

    with derivative

    $$
    \frac{ds}{du} = 30u^2(1-u)^2
    $$

    For the logarithmic transition-radius and sharpness parameters,

    $$
    \frac{\partial u}{\partial\log r_0}
    =
    -\frac{p}{0.3}\frac{r}{r_0}
    $$

    and

    $$
    \frac{\partial u}{\partial\log p}
    =
    \frac{p}{0.3}
    \left(
        \frac{r}{r_0}-1
    \right)
    $$

    Therefore

    $$
    \frac{\partial w_{\rm wing}}
    {\partial\log r_0}
    =
    \frac{ds}{du}
    \frac{\partial u}{\partial\log r_0},
    $$

    and

    $$
    \frac{\partial w_{\rm wing}}
    {\partial\log p}
    =
    \frac{ds}{du}
    \frac{\partial u}{\partial\log p}.
    $$

    For the blended model

    $$
    M =
    (1-w_{\rm wing})C
    +
    w_{\rm wing}W
    +
    {\rm off}
    $$

    the derivative with respect to a transition parameter is

    $$
    \frac{\partial M}{\partial q}
    =
    \frac{\partial w_{\rm wing}}{\partial q}
    (W-C)
    +
    w_{\rm wing}
    \frac{\partial W}{\partial q}
    $$

    The Jacobian returned to `least_squares` is the Jacobian of the
    residual, so the map-model derivatives are additionally multiplied
    by the pixel weights. The regularization rows have derivatives
    `fourier_penalty` with respect to their corresponding Fourier coefficients.

    The linear coefficients are held fixed when constructing this
    Jacobian. In other words, the Jacobian differentiates the current
    profiled model while not differentiating through the Cholesky solve.
    This keeps the Jacobian cheap and avoids having to differentiate the
    variable-projection solve itself.

    If `calc_cov=True`, the nonlinear covariance is estimated from the
    Jacobian at the final solution:

    $$
    C_{\rm wing}
    =
    \sigma^2
    (J^T J)^+
    $$

    where `+` denotes the pseudoinverse and

    $$
    \sigma^2 =
    \frac{\chi^2}{N_{\rm dof}}
    $$

    The linear covariance is computed from the final full-pixel Cholesky
    factorization:

    $$
    C_{\rm linear,scaled}
    =
    \sigma^2
    (X^T X + R)^{-1}
    $$

    and transformed back from the column-scaled basis using

    $$
    C_{\rm linear}
    =
    D^{-1}
    C_{\rm linear,scaled}
    D^{-1}
    $$

    where `D` is the diagonal matrix of column scales.

    Parameters
    ----------
    imap : Float[ndmap, "nx ny"]
        Input map to fit.
    ivar : Float[ndmap, "nx ny"]
        Inverse-variance map corresponding to `imap`.
    posmap : Float[ndmap, "2 nx ny"]
        Position maps `(eta, xi)` in radians.
    guess : AxisManager
        Initial source position, FWHM, and offset estimates.
    map_units : str, optional
        Units of the input map and fitted linear coefficients.
    n_bessel : int, optional
        Number of Bessel basis functions.
    n_multipoles : int, optional
        Number of angular multipoles.
    d : u.Quantity, optional
        Telescope aperture diameter.
    lmd : u.Quantity, optional
        Wavelength corresponding to the observation frequency.
    mask_size : float, optional
        Radius of the fitting region in radians.
    n_sigma : float, optional
        Threshold used when estimating the initial transition radius.
    skip_multipoles : list[int], optional
        Multipoles omitted from the linear Bessel model.
    calc_cov : bool, optional
        Calculate nonlinear and linear covariance estimates.
    n_opt_pixels : int, optional
        Number of representative pixels used during nonlinear
        optimization. Set to `None` to use all valid pixels.
    linear_ridge : float, default:1e-6 
        Ridge regularization applied to the linear Bessel solve.
    fourier_penalty : float, default: 0.01 
        Regularization weight applied to non-constant Fourier coefficients.
    negative_penalty : float, default: 10.0 
        Weight of the negative-model penalty.

    Returns
    -------
    aman : AxisManager
        Fitted parameters and diagnostics. The wrapped fields are:

        - `ell_max`: scalar dimensionless value.
        - `mask_size`: scalar quantity with units of radians.
        - `n_sigma`: scalar dimensionless value.
        - `bessel_idx`: `(n_linear_core, 4)` integer array containing
          `(n0, n1, m, sin/cos)` indices.
        - `amps`: `(n_bessel, n_bessel, n_multipoles, 2)` array with map
          units.
        - `bessel_off`: scalar map-unit offset.
        - `off`: scalar map-unit global offset.
        - `wing_params`: `(2 * n_ang + 1,)` dimensionless nonlinear
          parameter vector.
        - `wing_p`: scalar dimensionless transition sharpness.
        - `chi2`: scalar fit statistic.
        - `dof`: scalar number of degrees of freedom.
        - `wing_success`: scalar boolean optimization status.
        - `n_opt_pixels`: scalar number of optimization pixels.
        - `n_fit_pixels`: scalar number of valid fitting pixels.

        If `calc_cov=True`, the following are also wrapped:

        - `wing_cov`: `(2 * n_ang + 1, 2 * n_ang + 1)` nonlinear
          covariance matrix.
        - `wing_errors`: `(2 * n_ang + 1,)` nonlinear parameter errors.
        - `core_cov`: `(n_linear, n_linear)` linear covariance matrix.

    beam_model : Float[ndmap, "nx ny"]
        Final fitted model evaluated on the full input position map.
    """
    ell_max = np.pi * (d / lmd).decompose().value

    eta, xi = posmap
    eta0 = float(cast(u.Quantity, guess.eta0).to(u.radian).value)
    xi0 = float(cast(u.Quantity, guess.xi0).to(u.radian).value)

    xi = xi - xi0
    eta = eta - eta0

    theta = np.arctan2(eta, xi)
    r = np.hypot(xi, eta)

    fwhm = 0.5 * (
        float(cast(u.Quantity, guess.fwhm_xi).to(u.radian).value)
        + float(cast(u.Quantity, guess.fwhm_eta).to(u.radian).value)
    )

    ivar = ivar.copy()
    ivar[r == 0] = 0
    map_unit = u.Unit(map_units)

    aman = AxisManager()
    bessel_ax = IndexAxis("bessel", n_bessel)
    multipole_ax = IndexAxis("multipole", n_multipoles)
    term_ax = LabelAxis("term", ["cos", "sin"])

    aman.wrap("ell_max", ell_max * u.dimensionless_unscaled)
    aman.wrap("mask_size", mask_size * u.radian)
    aman.wrap("n_sigma", n_sigma * u.dimensionless_unscaled)

    # Full fitting mask.
    fit_msk = (
        np.isfinite(imap)
        * np.isfinite(ivar)
        * (ivar > 0)
        * (r < 1.5 * mask_size)
        * (r > 1e-12)
    )

    r_fit = np.asarray(r[fit_msk], dtype=float)
    theta_fit = np.asarray(theta[fit_msk], dtype=float)
    map_fit = np.asarray(imap[fit_msk], dtype=float)
    w = np.sqrt(np.asarray(ivar[fit_msk], dtype=float))
    y = map_fit * w

    n_pixels = len(r_fit)

    if n_pixels == 0:
        raise ValueError("No valid pixels found for Bessel fit.")

    # Background.
    outer_mask = (r > mask_size) * np.isfinite(imap) * np.isfinite(ivar) * (ivar > 0)

    if np.any(outer_mask):
        background = np.median(np.asarray(imap[outer_mask], dtype=float))
    else:
        background = guess.off.value

    # Multipole bookkeeping.
    skip_set = set(skip_multipoles)
    n_fourier = n_multipoles
    n_ang = 1 + 2 * n_fourier
    m_arr = np.arange(1, n_fourier + 1)

    cos_m_theta = np.cos(m_arr[:, None] * theta_fit)
    sin_m_theta = np.sin(m_arr[:, None] * theta_fit)

    triu_indices = np.triu_indices(n_bessel)

    # Construct the unweighted core design matrix.
    idx_list = []
    for n0, n1 in zip(*triu_indices):
        for m in range(n_multipoles):
            if m in skip_set:
                continue
            idx_list.append((n0, n1, m, 0))
            if m > 0:
                idx_list.append((n0, n1, m, 1))
    B_core = _bessel_core_matrix(
        r_fit, theta_fit, ell_max, n_bessel, np.asarray(idx_list, dtype=int)
    )
    n_core = B_core.shape[1]
    B = np.column_stack([B_core, np.ones_like(r_fit)])
    n_linear = B.shape[1]

    core_names = [
        f"n{n0}_n{n1}_m{m}_{'sin' if term else 'cos'}" for n0, n1, m, term in idx_list
    ]
    linear_names = core_names + ["offset"]
    core_ax = LabelAxis("core", core_names)
    linear_ax = LabelAxis("linear", linear_names)
    bessel_index_ax = LabelAxis("bessel_index", ["n0", "n1", "m", "term"])
    wing_names = ["loga_m0"] + [
        f"loga_m{m}_{t}" for m in range(1, n_fourier + 1) for t in ("cos", "sin")
    ]
    wing_names += ["logr_m0"] + [
        f"logr_m{m}_{t}" for m in range(1, n_fourier + 1) for t in ("cos", "sin")
    ]
    wing_names += ["log_p"]
    wing_ax = LabelAxis("wing_param", wing_names)
    fit_ax = LabelAxis("fit_param", linear_names + wing_names)

    # Column scaling.
    B_weighted = B * w[:, None]
    scale = np.linalg.norm(B_weighted, axis=0)
    scale[scale == 0] = 1.0
    Bs = B_weighted / scale

    # Fourier matrix for the wing parameters.
    F_mat = np.zeros((n_ang, n_pixels))
    F_mat[0] = 1.0

    for idx_f, m in enumerate(range(1, n_fourier + 1)):
        F_mat[1 + 2 * idx_f] = cos_m_theta[idx_f]
        F_mat[2 + 2 * idx_f] = sin_m_theta[idx_f]

    F_mat_T = F_mat.T.copy()
    aman.wrap(
        "bessel_idx",
        np.asarray(idx_list, dtype=int),
        [(0, core_ax), (1, bessel_index_ax)],
    )

    # Choose optimization pixels.
    if n_opt_pixels is None or n_opt_pixels >= n_pixels:
        opt_idx = np.arange(n_pixels)
    else:
        n_rbins = 60
        n_per_bin = max(1, int(np.ceil(n_opt_pixels / n_rbins)))
        r_edges = np.linspace(
            np.min(r_fit),
            np.max(r_fit),
            n_rbins + 1,
        )
        opt_chunks = []
        for ibin in range(n_rbins):
            sel = np.flatnonzero(
                (r_fit >= r_edges[ibin])
                * (
                    r_fit < r_edges[ibin + 1]
                    if ibin < n_rbins - 1
                    else r_fit <= r_edges[ibin + 1]
                )
            )
            if len(sel) == 0:
                continue
            if len(sel) <= n_per_bin:
                opt_chunks.append(sel)
                continue
            order = sel[np.argsort(theta_fit[sel])]
            take = np.linspace(
                0,
                len(order) - 1,
                n_per_bin,
            ).astype(int)
            opt_chunks.append(order[take])
        opt_idx = np.concatenate(opt_chunks)
        if len(opt_idx) > n_opt_pixels:
            take = np.linspace(
                0,
                len(opt_idx) - 1,
                n_opt_pixels,
            ).astype(int)
            opt_idx = opt_idx[take]
    opt_idx = np.unique(opt_idx)

    # Optimization subset.
    r_opt = r_fit[opt_idx]
    theta_opt = theta_fit[opt_idx]
    w_opt = w[opt_idx]
    y_opt = y[opt_idx]
    B_core_opt = B_core[opt_idx]
    Bs_opt = Bs[opt_idx]
    F_mat_T_opt = F_mat_T[opt_idx]

    # Initial transition radius.
    r0_init = min(0.9 * mask_size, 3.0 * fwhm)

    valid_profile = (
        np.isfinite(map_fit)
        * np.isfinite(w)
        * (map_fit != 0)
        * (r_fit < mask_size)
        * (r_fit > fwhm)
    )

    if np.any(valid_profile):
        r_prof = r_fit[valid_profile]
        y_prof = map_fit[valid_profile]

        sort_r = np.sort(np.unique(r_fit))
        pixel_size = np.median(np.diff(sort_r)) if len(sort_r) > 1 else 0.05 * fwhm

        bin_size = 4.0 * pixel_size
        r_min = np.min(r_prof)
        r_max = np.max(r_prof)

        bins = np.arange(r_min, r_max + bin_size, bin_size)
        if len(bins) > 2:
            digitized = np.digitize(r_prof, bins)
            r_binned = []
            y_binned = []
            for i in range(1, len(bins)):
                bin_mask = digitized == i
                if np.any(bin_mask):
                    r_binned.append(np.median(r_prof[bin_mask]))
                    y_binned.append(np.median(y_prof[bin_mask]))
            r_prof_clean = np.asarray(r_binned)
            y_prof_clean = np.asarray(y_binned)
        else:
            r_prof_clean = r_prof
            y_prof_clean = y_prof
        central = np.asarray(
            imap[(r < fwhm) * np.isfinite(imap)],
            dtype=float,
        )
        if central.size:
            peak_val = np.max(central)
        else:
            peak_val = np.nanmax(np.asarray(imap))
        threshold = negative_penalty ** (-n_sigma) * peak_val
        below_threshold = r_prof_clean[y_prof_clean <= threshold]
        if len(below_threshold):
            r0_init = np.percentile(below_threshold, 10)
        r0_init = np.clip(
            r0_init,
            1.2 * fwhm,
            0.9 * mask_size,
        )

    # Initial wing amplitude.
    annulus_mask = (r_fit >= 0.95 * r0_init) * (r_fit <= 1.05 * r0_init)
    if np.any(annulus_mask):
        y_at_r0 = np.median(map_fit[annulus_mask]) - background
        y_at_r0 = max(y_at_r0, 0.0)
    else:
        y_at_r0 = 0.0

    if y_at_r0 <= 0:
        central = np.asarray(
            imap[(r < fwhm) * np.isfinite(imap)],
            dtype=float,
        )
        if central.size:
            y_at_r0 = max(np.max(central) - background, 0.0) * 1e-3
    a_init = max(y_at_r0 * r0_init**3, 1e-15)

    params0 = np.zeros(2 * n_ang + 1)
    params0[0] = np.log(a_init)
    params0[n_ang] = np.log(r0_init)
    params0[-1] = np.log(3.0)

    # Bounds.
    lower = np.full_like(params0, -np.inf)
    upper = np.full_like(params0, np.inf)
    lower[n_ang] = np.log(max(1.2 * fwhm, 1e-8))
    if np.isfinite(mask_size):
        upper[n_ang] = np.log(min(max(0.9 * mask_size, 2 * fwhm), 0.9 * mask_size))

    lower[-1] = np.log(0.5)
    upper[-1] = np.log(20.0)

    @np_lru_cache(maxsize=4)
    def solve_linear_opt(params):
        return solve_linear_system(
            params,
            r_opt,
            y_opt,
            w_opt,
            B_core_opt,
            Bs_opt,
            F_mat_T_opt,
            scale,
            n_core,
            linear_ridge,
        )

    def jacobian(params):
        """
        Calculate the analytic Jacobian.
        """
        _, _, pure_core, pure_wing, wing_weight, _ = solve_linear_opt(params)

        loga_coeff = params[:n_ang]
        logr_coeff = params[n_ang : 2 * n_ang]
        p_val = params[-1]

        n_data = len(r_opt)
        (
            _,
            wing_weight,
            _,
            dmodel_a,
            dmodel_r0,
            dmodel_p,
        ) = wing_model_derivatives(
            r_opt,
            F_mat_T_opt,
            loga_coeff,
            logr_coeff,
            p_val,
            pure_core,
        )

        n_params = len(params)
        n_reg = 2 * (n_ang - 1)
        J = np.zeros((n_data + n_reg + 1, n_params), dtype=float)

        J[:n_data, :n_ang] = dmodel_a * w_opt[:, None]
        J[:n_data, n_ang : 2 * n_ang] = dmodel_r0 * w_opt[:, None]
        J[:n_data, -1] = dmodel_p * w_opt

        reg_start = n_data
        J[reg_start : reg_start + n_ang - 1, 1:n_ang] = fourier_penalty * np.eye(
            n_ang - 1
        )

        reg_start += n_ang - 1
        J[
            reg_start : reg_start + n_ang - 1,
            n_ang + 1 : 2 * n_ang,
        ] = fourier_penalty * np.eye(n_ang - 1)

        model_no_offset = (1.0 - wing_weight) * pure_core + wing_weight * pure_wing
        negative = np.maximum(0.0, -model_no_offset)
        neg_norm = np.sqrt(np.sum((negative * w_opt) ** 2))

        if neg_norm > 0.0:
            dmodel_no_offset = np.zeros((n_data, n_params), dtype=float)
            dmodel_no_offset[:, :n_ang] = dmodel_a
            dmodel_no_offset[:, n_ang : 2 * n_ang] = dmodel_r0
            dmodel_no_offset[:, -1] = dmodel_p

            active = model_no_offset < 0.0
            weights = np.zeros_like(model_no_offset)
            weights[active] = negative[active] * w_opt[active] ** 2

            J[-1, :] = (
                -negative_penalty
                * (weights[:, None] * dmodel_no_offset).sum(axis=0)
                / neg_norm
            )

        return J

    def residual(params):
        """
        Evaluate the nonlinear least-squares residual.
        """
        _, model_weighted, pure_core, pure_wing, wing_weight, _ = solve_linear_opt(
            params
        )
        res = model_weighted - y_opt
        loga_coeff = params[:n_ang]
        logr_coeff = params[n_ang : 2 * n_ang]

        reg_array = fourier_penalty * np.concatenate([loga_coeff[1:], logr_coeff[1:]])

        model_no_offset = (1.0 - wing_weight) * pure_core + wing_weight * pure_wing
        negative = np.maximum(0.0, -model_no_offset)

        neg_penalty = np.array(
            [negative_penalty * np.sqrt(np.sum((negative * w_opt) ** 2))]
        )

        return np.nan_to_num(
            np.concatenate([res, reg_array, neg_penalty]),
            nan=1e5,
            posinf=1e5,
            neginf=-1e5,
        )

    # Nonlinear optimization.
    result = scipy.optimize.least_squares(
        residual,
        params0,
        method="trf",
        bounds=(lower, upper),
        max_nfev=60,
        ftol=1e-5,
        xtol=1e-5,
        gtol=1e-5,
        jac=jacobian,  # type: ignore
        loss="soft_l1",
    )

    linear, *_ = solve_linear_system(
        result.x, r_fit, y, w, B_core, Bs, F_mat_T, scale, n_core, linear_ridge
    )
    coeff, off = linear, linear[-1]

    amps = np.zeros((n_bessel, n_bessel, n_multipoles, 2))
    for idx, value in zip(idx_list, coeff[:-1]):
        amps[idx] = value
    dof = np.sum(fit_msk) - n_linear - len(result.x)

    aman.wrap(
        "amps",
        amps * map_unit,
        [(0, bessel_ax), (1, bessel_ax), (2, multipole_ax), (3, term_ax)],
    )
    aman.wrap("linear_coeffs", coeff * map_unit, [(0, linear_ax)])
    aman.wrap("off", off * map_unit)
    aman.wrap("bessel_off", 0 * map_unit)  # Keep for compatibility.

    aman.wrap("wing_params", result.x * u.dimensionless_unscaled, [(0, wing_ax)])
    aman.wrap("wing_p", np.exp(result.x[-1]) * u.dimensionless_unscaled)

    aman.wrap("chi2", np.sum(result.fun**2))
    aman.wrap("dof", dof)
    aman.wrap("wing_success", result.success)
    aman.wrap("n_opt_pixels", len(opt_idx))
    aman.wrap("n_fit_pixels", n_pixels)
    aman.wrap("n_core", n_core)
    aman.wrap("xi0", xi0 * u.radian)
    aman.wrap("eta0", eta0 * u.radian)

    beam_model = bessel_beam(
        posmap,
        xi0,
        eta0,
        ell_max,
        amps,
        0,
        result.x,
        off,
    )

    if calc_cov:
        resid = imap - beam_model
        sigma2 = np.sum((resid[fit_msk] * w) ** 2) / dof

        ps2d = estimate_noise_ps2d(
            resid,
            ivar,
            guess,
            window=None,
            smooth_scale=1.0,
            floor_fraction=1e-3,
        )

        full_cov = compute_full_covariance(
            params=result.x,
            linear=linear,
            B_core=B_core,
            w=w,
            F_mat_T=F_mat_T,
            r_fit=r_fit,
            scale=scale,
            n_core=n_core,
            n_ang=n_ang,
            n_pixels=n_pixels,
            sigma2=sigma2,
            ps2d=ps2d,
            ivar=ivar,
            fit_msk=fit_msk,
            include_corr=True,
            linear_ridge=linear_ridge,
            fourier_penalty=fourier_penalty,
            negative_penalty=negative_penalty,
        )

        n_linear = n_core + 1
        core_cov = full_cov[:n_linear, :n_linear]
        wing_cov = full_cov[n_linear:, n_linear:]
        core_wing_cov = full_cov[:n_linear, n_linear:]
        wing_errors = np.sqrt(np.maximum(0.0, np.diag(wing_cov)))

        aman.wrap("full_cov", full_cov, [(0, fit_ax), (1, fit_ax)])
        aman.wrap("core_cov", core_cov, [(0, linear_ax), (1, linear_ax)])
        aman.wrap("wing_cov", wing_cov, [(0, wing_ax), (1, wing_ax)])
        aman.wrap("core_wing_cov", core_wing_cov, [(0, linear_ax), (1, wing_ax)])
        aman.wrap("wing_errors", wing_errors, [(0, wing_ax)])
        aman.wrap("sigma2", sigma2)
        aman.wrap("ps2d", ps2d)

    return aman, beam_model


def compute_full_covariance(
    params: Float[NDArray, "n_nonlinear"],
    linear: Float[NDArray, "n_linear"],
    B_core: Float[NDArray, "n_pixels n_core"],
    w: Float[NDArray, "n_pixels"],
    F_mat_T: Float[NDArray, "n_pixels n_ang"],
    r_fit: Float[NDArray, "n_pixels"],
    scale: Float[NDArray, "n_linear"],
    n_core: int,
    n_ang: int,
    n_pixels: int,
    sigma2: float,
    ps2d: Float[ndmap, "nx ny"],
    ivar: Float[ndmap, "nx ny"],
    fit_msk: NDArray[np.bool_],
    include_corr: bool = True,
    linear_ridge: float = 1e-6,
    fourier_penalty: float = 0.01,
    negative_penalty: float = 10.0,
) -> Float[NDArray, "n_params n_params"]:
    r"""
    Calculate the joint covariance of the linear and nonlinear fit
    parameters, including their cross-covariance, using a correlated-noise
    model estimated from the full map.
    
    The fitted model can be written as
    
    $$
    M = (1 - w_{\rm wing}) C + w_{\rm wing} W + {\rm off}
    $$
    
    where `C` is the Bessel core, `W` is the pure $r^{-3}$ wing, and
    `w_wing` is the smooth transition supplied by
    `fast_wing_transition`.
    
    The linear parameters are the Bessel coefficients and global offset,
    while the nonlinear parameters are the Fourier coefficients describing
    the wing amplitude and transition radius, together with `log(p)`.
    
    At the final solution, the linear parameters are conditionally
    optimized for the nonlinear parameters. For covariance estimation,
    we construct the joint Gauss--Newton Hessian using the partial
    derivatives of the model with respect to all parameters.
    
    Unlike a diagonal inverse-variance approximation, the noise covariance
    is modeled as
    
    $$
    N = D N_{\rm harm} D,
    \qquad
    D = \operatorname{diag}\left(\sqrt{1/\mathrm{ivar}}\right),
    $$
    
    where $N_{\rm harm}$ is a stationary correlated-noise covariance
    represented by its two-dimensional Fourier power spectrum `ps2d`.
    The inverse-noise-weighted Hessian is
    
    $$
    H = J^T N^{-1} J.
    $$
    
    The inverse-noise operator is applied using `pixell.enmap` harmonic
    transforms. In particular, the Jacobian columns are embedded in
    full-map arrays, set to zero outside `fit_msk`, and transformed to
    harmonic space. The inverse harmonic noise spectrum is applied to
    these transforms before returning to map space. The resulting
    operation accounts for correlations between fitting pixels and
    pixels outside the fitting region, under the assumed stationary
    harmonic-noise model modulated by the inverse-variance envelope.
    
    The power spectrum `ps2d` must be estimated consistently with the
    `pixell.enmap` harmonic transforms used here, including their Fourier
    mode ordering, normalization, and pixel-area conventions. It should
    represent the correlated-noise spectrum in map units squared, rather
    than the spectrum of the fitted source itself.
    
    The joint Hessian also includes the existing Fourier regularization,
    linear ridge, and negative-model penalty. These terms regularize the
    fit and discourage negative model values, respectively.
    
    In block form, the Hessian is
    
    $$
    H =
    \begin{pmatrix}
        H_{cc} & H_{cq} \\
        H_{cq}^T & H_{qq}
    \end{pmatrix},
    $$
    
    where $c$ denotes the linear parameters and $q$ denotes the nonlinear
    parameters. The resulting full covariance includes the linear/nonlinear
    cross-covariance,
    
    $$
    C_{cq} = \operatorname{Cov}(c,q).
    $$
    
    This is different from simply combining `core_cov` and `wing_cov`,
    which implicitly assumes $C_{cq}=0$.
    
    The covariance is computed as
    
    $$
    C_{\rm full} = \sigma^2 H^+,
    $$
    
    where $H^+$ denotes the pseudoinverse of the regularized Hessian and
    `sigma2` is the supplied overall residual-variance scale.
    
    Note that this correlated-noise correction applies to the covariance
    calculation; it does not by itself change the diagonal-weighted
    objective used during fitting. The resulting covariance is therefore
    an approximation when the fit itself has not been performed using
    the same correlated-noise weighting.
    
    Parameters
    ----------
    params : Float[NDArray, "n_nonlinear"]
        Final nonlinear parameters. Shape `(2 * n_ang + 1,)`.
    linear : Float[NDArray, "n_linear"]
        Final full-pixel linear solution containing the Bessel coefficients
        followed by the global offset. Shape `(n_linear,)`.
    B_core : Float[NDArray, "n_pixels n_core"]
        Unweighted Bessel design matrix on fitting pixels.
    w : Float[NDArray, "n_pixels"]
        Square root of the inverse-variance map on fitting pixels.
        Used for the negative-model penalty.
    F_mat_T : Float[NDArray, "n_pixels n_ang"]
        Transposed Fourier design matrix on fitting pixels.
    r_fit : Float[NDArray, "n_pixels"]
        Radius of each fitting pixel.
    scale : Float[NDArray, "n_linear"]
        Column scaling used for the linear solve.
    n_core : int
        Number of Bessel-core linear coefficients.
    n_ang : int
        Number of angular Fourier coefficients.
    n_pixels : int
        Number of fitting pixels.
    sigma2 : float
        Overall residual-variance scale used in the covariance estimate.
    ps2d : enmap
        Full-map two-dimensional correlated-noise power spectrum,
        estimated using `estimate_noise_ps2d`. Its shape, Fourier ordering,
        and normalization must be consistent with the `pixell.enmap`
        harmonic transforms used by the inverse-noise operator.
    ivar : enmap
        Full-map inverse-variance map.
    fit_msk : NDArray[np.bool_]
        Boolean mask selecting fitting pixels in the full map. Must have
        the same shape as `ivar`.
    include_corr : bool, default: True
        If True then include the correlated noise.
        If False then just use ivar.
    linear_ridge : float, default:1e-6 
        Ridge regularization applied to the linear Bessel solve.
    fourier_penalty : float, default: 0.01 
        Regularization weight applied to non-constant Fourier coefficients.
    negative_penalty : float, default: 10.0 
        Weight of the negative-model penalty.
    
    Returns
    -------
    full_cov : Float[NDArray, "n_params n_params"]
        Joint covariance of the linear and nonlinear parameters,
        including their cross-covariance. Shape
        `(n_linear + 2 * n_ang + 1, n_linear + 2 * n_ang + 1)`.
    """
    loga_coeff = params[:n_ang]
    logr_coeff = params[n_ang : 2 * n_ang]
    p_val = params[-1]
    core = B_core @ linear[:-1]
    n_linear = n_core + 1
    n_nonlinear = 2 * n_ang + 1
    n_params = n_linear + n_nonlinear

    # Wing derivatives
    (
        pure_wing,
        wing_weight,
        q,
        dmodel_a,
        dmodel_r0,
        dmodel_p,
    ) = wing_model_derivatives(r_fit, F_mat_T, loga_coeff, logr_coeff, p_val, core)

    # Linear model Jacobian
    X = np.column_stack([B_core * q[:, None], np.ones(n_pixels)])

    # Build the full jacobian
    J_nonlinear = np.column_stack([dmodel_a, dmodel_r0, dmodel_p])
    J_fit = np.column_stack([X, J_nonlinear])
    J_full = enmap.zeros(ivar.shape + (n_params,), ivar.wcs, dtype=np.float64)
    J_full[fit_msk] = J_fit

    # Apply the noise cov
    Ninv_J = apply_harm_noise(J_full, ivar, ps2d, include_corr)

    # Form the joint Hessian
    H = np.einsum("xyi,xyj->ij", np.asarray(J_full), np.asarray(Ninv_J), optimize=True)

    # Linear ridge
    ridge = linear_ridge * scale[:n_core] ** 2
    H[:n_core, :n_core] += np.diag(ridge)

    # Fourier regularization
    reg = fourier_penalty**2

    H[n_linear + 1 : n_linear + n_ang, n_linear + 1 : n_linear + n_ang] += reg * np.eye(
        n_ang - 1
    )
    H[
        n_linear + n_ang + 1 : n_linear + 2 * n_ang,
        n_linear + n_ang + 1 : n_linear + 2 * n_ang,
    ] += reg * np.eye(n_ang - 1)

    # Negative-model penalty
    model_no_offset = (1.0 - wing_weight) * core + wing_weight * pure_wing
    negative = np.maximum(0.0, -model_no_offset)
    neg_norm = np.sqrt(np.sum((negative * w) ** 2))
    if neg_norm > 0.0:
        dmodel = np.zeros((n_pixels, n_params), dtype=float)
        dmodel[:, :n_linear] = X
        dmodel[:, n_linear:] = J_nonlinear

        active = model_no_offset < 0.0
        weights = np.zeros_like(model_no_offset)
        weights[active] = negative[active] * w[active] ** 2

        dpenalty = (
            -negative_penalty / neg_norm * (weights[:, None] * dmodel).sum(axis=0)
        )
        H += np.outer(dpenalty, dpenalty)

    H = 0.5 * (H + H.T)  # Stupid floats
    H_inv = invscale(H, True)

    # We aready whittened
    if include_corr:
        sigma2 = 1

    return cast(NDArray[np.floating], sigma2 * H_inv)


def build_model_jacobian_from_fit(
    fit: AxisManager,
    linear: Float[NDArray, "n_linear"],
    wing_params: Float[NDArray, "n_wing_params"],
    base_beams: Float[NDArray, "n_pixels n_pairs"],
    F_mat_T: Float[NDArray, "n_pixels n_ang"],
    cos_m_theta: Float[NDArray, "n_multipoles n_pixels"],
    sin_m_theta: Float[NDArray, "n_multipoles n_pixels"],
    r_flat: Float[NDArray, "n_pixels"],
) -> Float[NDArray, "n_pixels n_params"]:
    r"""
    Construct the map-space Jacobian of the fitted beam model.

    The returned matrix contains the derivatives of the beam model with
    respect to every fitted parameter,

    $$
    J_{ij} = \frac{\partial M_i}{\partial p_j},
    $$

    evaluated on the supplied pixel grid.

    The parameter ordering matches the ordering used by
    `full_cov`:

    $$
    p =
    \Big[
        c_{\rm core},
        {\rm off},
        \log a,
        \log r_0,
        \log p
    \Big].
    $$

    The linear Jacobian columns are reconstructed from the
    stored Bessel index bookkeeping in `fit.bessel_idx`.
    The nonlinear wing derivatives are evaluated using
    `wing_model_derivatives`.

    Parameters
    ----------
    fit : AxisManager
        Output of `fit_bessel_map`.
    linear : Float[NDArray, "n_linear"]
        Linear fit parameters consisting of the
        Bessel-core coefficients followed by the global offset.
    wing_params : Float[NDArray, "n_wing_params"]
        Nonlinear wing parameter vector.
    base_beams : Float[NDArray, "n_pixels n_pairs"]
        Pairwise Bessel basis functions evaluated on the supplied pixel grid.
    F_mat_T : Float[NDArray, "n_pixels n_ang"]
        Fourier design matrix.
    cos_m_theta : Float[NDArray, "n_multipoles n_pixels"]
        Cosine angular basis functions.
    sin_m_theta : Float[NDArray, "n_multipoles n_pixels"]
        Sine angular basis functions.
    r_flat : Float[NDArray, "n_pixels"]
        Pixel radii in radians.

    Returns
    -------
    J_map : Float[NDArray, "n_pixels n_params"]
        Jacobian of the beam model with respect to the full fit parameter vector.
    """
    idx = np.asarray(fit.bessel_idx)
    n_linear = len(linear)
    n_ang = (len(wing_params) - 1) // 2
    loga_coeff = wing_params[:n_ang]
    logr_coeff = wing_params[n_ang : 2 * n_ang]
    p_val = wing_params[-1]
    n_pix = len(r_flat)

    # Reconstruct the core model and linear Jacobian block
    X = np.empty((n_pix, n_linear), dtype=float)
    core = np.zeros(n_pix, dtype=float)
    n_bessel = fit.amps.shape[0]
    pair_lookup = {
        (n0, n1): i for i, (n0, n1) in enumerate(zip(*np.triu_indices(n_bessel)))
    }

    # Temporary core reconstruction.
    for col, ((n0, n1, m, term), coeff) in enumerate(zip(idx, linear[:-1])):
        pair_idx = pair_lookup[(n0, n1)]
        basis = base_beams[:, pair_idx]

        if m == 0:
            angular = 1.0
        elif term == 0:
            angular = cos_m_theta[m - 1]
        else:
            angular = sin_m_theta[m - 1]
        core += coeff * basis * angular

    (
        _,
        _,
        q,
        dmodel_a,
        dmodel_r0,
        dmodel_p,
    ) = wing_model_derivatives(
        r_flat,
        F_mat_T,
        loga_coeff,
        logr_coeff,
        p_val,
        core,
    )

    # Linear Jacobian columns
    for col, (n0, n1, m, term) in enumerate(idx):
        pair_idx = pair_lookup[(n0, n1)]
        basis = base_beams[:, pair_idx]
        if m == 0:
            angular = 1.0
        elif term == 0:
            angular = cos_m_theta[m - 1]
        else:
            angular = sin_m_theta[m - 1]
        X[:, col] = q * basis * angular

    # Global offset derivative
    X[:, -1] = 1.0
    J_map = np.column_stack(
        [
            X,
            dmodel_a,
            dmodel_r0,
            dmodel_p,
        ]
    )
    return J_map


def _qu_to_eb(
    qu: Float[ndmap, "2 ny nx"],
    lmax: int,
) -> Float[ndmap, "2 ny nx"]:
    r"""
    Convert Q/U leakage maps to E/B scalar maps with spherical harmonics.

    The input Q/U maps are analyzed as a spin-2 field, and the resulting
    E/B coefficients are synthesized as two spin-0 maps on the original
    geometry. Finite-patch boundaries can cause E/B mixing.

    Parameters
    ----------
    qu : Float[ndmap, "2 ny nx"]
        Input Q/U maps with the same polarization convention as `curvedsky`.
    lmax : int
        Maximum spherical harmonic multipole.

    Returns
    -------
    eb : Float[ndmap, "2 ny nx"]
        E/B scalar maps on the input geometry.
    """
    alm = curvedsky.map2alm(qu, lmax=lmax, spin=[2])
    eb = enmap.zeros(qu.shape, qu.wcs, dtype=np.float64)
    curvedsky.alm2map(alm, eb, spin=[0, 0])
    return eb


def _bessel_pol_profile_covariance(
    tfit: AxisManager,
    polfit: AxisManager,
    posmap: Float[ndmap, "2 ny nx"],
    R: NDArray[np.floating],
    radial_centers: Float[NDArray, "n_radial"],
    lmax: int,
    n_modes: int,
    profile_norm: float,
) -> AxisManager:
    r"""
    Propagate joint Q/U coefficient covariance into E/B radial profiles.

    The fitted Q/U maps are Fourier-rotated into E/B before azimuthal
    averaging. For each retained covariance eigenmode, the same linear
    map-to-E/B-to-profile operator is applied, preserving E/B
    cross-covariance. Profiles are normalized by the fixed T peak.
    The covariance is conditional on the temperature fit and does not
    include uncertainty in that normalization or in the T geometry.

    Returns
    -------
    out : AxisManager
        Contains E/B `profile`, `profile_cov`, `profile_sigma`,
        `profile_modes`, `bl`, `bl_cov`, `bl_sigma`, and `bl_modes`.
        The covariance matrices have shape `(2, n_radial, 2, n_radial)`
        or `(2, lmax+1, 2, lmax+1)`, respectively.
    """
    if not np.isfinite(profile_norm) or profile_norm == 0:
        raise ValueError("Temperature peak normalization must be finite and nonzero.")
    X, _, _ = _pol_design_matrix(posmap, tfit, bool(polfit.fit_wing))
    coeff = np.asarray(polfit.linear_coeffs.value)
    n_linear = coeff.shape[1]
    ny, nx = posmap.shape[-2:]
    model = enmap.ndmap((X @ coeff.T).T.reshape(2, ny, nx), posmap.wcs)
    eb = _qu_to_eb(model, lmax)
    profile = np.stack([R @ np.asarray(eb[i]).ravel() for i in range(2)]) / profile_norm

    cov = np.asarray(polfit.full_cov)
    if cov.shape != (2 * n_linear, 2 * n_linear):
        raise ValueError("Polarization coefficient covariance has incompatible shape.")
    evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
    order = np.argsort(evals)[::-1]
    evals, evecs = np.maximum(evals[order], 0), evecs[:, order]
    if n_modes > 0:
        evals, evecs = evals[:n_modes], evecs[:, :n_modes]
    n_actual = len(evals)
    profile_modes = np.empty((2, len(radial_centers), n_actual))
    for k in range(n_actual):
        delta = (X @ (evecs[:, k] * np.sqrt(evals[k])).reshape(2, n_linear).T).T
        delta = enmap.ndmap(delta.reshape(2, ny, nx), posmap.wcs)
        eb_delta = _qu_to_eb(delta, lmax)
        for comp in range(2):
            profile_modes[comp, :, k] = (
                R @ np.asarray(eb_delta[comp]).ravel() / profile_norm
            )

    profile_cov = np.einsum("ark,bsk->arbs", profile_modes, profile_modes)
    profile_sigma = np.sqrt(np.sum(profile_modes**2, axis=-1))
    ell = np.arange(lmax + 1)
    bl = np.stack([beam2bl(profile[i], radial_centers, lmax=lmax) for i in range(2)])
    bl_modes = np.empty((2, len(ell), n_actual))
    for comp in range(2):
        for k in range(n_actual):
            bl_modes[comp, :, k] = beam2bl(
                profile_modes[comp, :, k], radial_centers, lmax=lmax
            )
    bl_cov = np.einsum("alk,bmk->albm", bl_modes, bl_modes)
    bl_sigma = np.sqrt(np.sum(bl_modes**2, axis=-1))
    pol_ax = LabelAxis("pol", ["E", "B"])
    r_ax = IndexAxis("r", len(radial_centers))
    ell_ax = IndexAxis("ell", len(ell))
    mode_ax = IndexAxis("mode", n_actual)
    out = AxisManager(pol_ax, r_ax, ell_ax, mode_ax)
    out.wrap("r", 3600 * np.rad2deg(radial_centers), [(0, "r")])
    out.wrap("ell", ell, [(0, "ell")])
    out.wrap("profile", profile, [(0, "pol"), (1, "r")])
    out.wrap("profile_sigma", profile_sigma, [(0, "pol"), (1, "r")])
    out.wrap("profile_modes", profile_modes, [(0, "pol"), (1, "r"), (2, "mode")])
    out.wrap("profile_cov", profile_cov, [(0, "pol"), (1, "r"), (2, "pol"), (3, "r")])
    out.wrap("bl", bl, [(0, "pol"), (1, "ell")])
    out.wrap("bl_sigma", bl_sigma, [(0, "pol"), (1, "ell")])
    out.wrap("bl_modes", bl_modes, [(0, "pol"), (1, "ell"), (2, "mode")])
    out.wrap("bl_cov", bl_cov, [(0, "pol"), (1, "ell"), (2, "pol"), (3, "ell")])
    out.wrap("n_modes", n_actual)
    out.wrap("profile_norm", profile_norm)
    return out


def bessel_profile_covariance(
    fit: AxisManager,
    posmap: Float[ndmap, "2 nx ny"],
    lmax: int,
    n_modes: int,
    n_radial: int = 200,
    cov: Optional[Float[np.ndarray, "npar npar"]] = None,
    fits: Optional[list[AxisManager]] = None,
    ext_rad: float = np.inf,
    empir_from_model: bool = True,
    polfit: Optional[AxisManager] = None,
) -> tuple[AxisManager, Float[ndmap, "nx ny"], Optional[AxisManager]]:
    r"""
    Propagate the full fit and covariance into a radial beam profile and b_l and their covariances.
    The covariance is propagated using a linearized model,

    $$
    C_y = J_y C_p J_y^T
    $$

    where `p` is the vector of fitted parameters and `y` is either the
    radial profile or the window function.

    If `n_modes` is specified, the fit covariance is approximated as

    $$
    C_p \simeq V_N \Lambda_N V_N^T
    $$

    where the columns of `V_N` are the `n_modes` eigenvectors with the
    largest eigenvalues. The propagated covariance is then

    $$
    C_y \simeq (J_y V_N)\Lambda_N(J_y V_N)^T
    $$

    Parameters
    ----------
    fit : AxisManager
        Output from `fit_bessel_map`. Must contain `full_cov`, `amps`,
        `wing_params`, and `off`.
    posmap : Float[ndmap, "2 nx ny"]
        Beam-coordinate maps `(eta, xi)` used to evaluate the model.
    lmax : int
        Maximum multipole for the window function.
    n_modes : int
        Number of largest covariance modes to retain. If <= 0, all modes
        are retained. The nominal profile and window function are always
        computed from the full best-fit model.
    n_radial : int
        Number of radial bins used for the profile.
    cov : Optional[Float[np.ndarray, "npar npar"]], default: None
        Covariance to use. If not provided then `fit.full_cov` is used.
    fits : Optional[list[AxisManager]], default: None
        List of loaded fits (the root aman not aman.bessel).
        If provided will be used to compute an empirical covariance.
    ext_rad : float, default: np.inf
        Radius in radians of the mapmaker filter.
    empir_from_model : bool, default: True
        If True compute the empirical covariance from the per-obs models.
        If False use the data profiles instead.

    polfit : Optional[AxisManager], default: None
        Joint Q/U fit returned by `fit_bessel_pol_map`. If supplied,
        the E/B profiles and their joint covariance are saved in `out.pol`.
        The polarization coefficient covariance must be available.

    Returns
    -------
    prof_cov : AxisManager
        AxisManager containing the normalized radial profile, beam window
        function, covariance eigenmodes, and normalization information.
    model_no_off : Float[ndmap, "nx ny"]
        The model evaluated at posmap without the offset.
    prof_cov_empirical : Optional[AxisManager]
        Empirically estimated equivalent of prof_cov.
        See `empirical_profile_covariance` for detials.
        If we are unable to calculated this, due to `fits` being `None`
        or having only one element, then `None` is returned.
    """
    if cov is None:
        full_cov = np.asarray(fit.full_cov.copy())
    else:
        full_cov = cov.copy()

    wing_params = np.asarray(fit.wing_params.value)
    linear = np.asarray(fit.linear_coeffs.value)
    n_linear = len(linear)
    amps = np.asarray(fit.amps.value)
    off = float(np.asarray(fit.off.value))
    p = np.concatenate([linear, wing_params])

    if full_cov.shape != (len(p), len(p)):
        raise ValueError(
            f"full_cov has shape {full_cov.shape}, but the reconstructed parameter vector has length {len(p)}."
        )

    evals, evecs = np.linalg.eigh(full_cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    evals = np.maximum(evals, 0.0)
    if n_modes > 0:
        evals, evecs = evals[:n_modes], evecs[:, :n_modes]

    xi0 = float(cast(u.Quantity, fit.xi0).to(u.rad).value)
    eta0 = float(cast(u.Quantity, fit.eta0).to(u.rad).value)
    ell_max = float(cast(u.Quantity, fit.ell_max).value)

    eta, xi = posmap
    xi_rel = xi - xi0
    eta_rel = eta - eta0
    r_flat = np.hypot(xi_rel, eta_rel).ravel()
    theta_flat = np.arctan2(eta_rel, xi_rel).ravel()
    n_bessel = len(amps)
    n_multipoles = amps.shape[2]
    n_ang = 1 + 2 * n_multipoles
    n_pixels = r_flat.size

    F_mat = np.empty((n_ang, n_pixels), dtype=float)
    F_mat[0] = 1.0
    cos_m_theta, sin_m_theta = [], []
    if n_multipoles:
        m = np.arange(1, n_multipoles + 1)[:, None]
        cos_m_theta = np.cos(m * theta_flat)
        sin_m_theta = np.sin(m * theta_flat)

        for i in range(n_multipoles):
            F_mat[1 + 2 * i] = cos_m_theta[i]
            F_mat[2 + 2 * i] = sin_m_theta[i]
    F_mat_T = np.ascontiguousarray(F_mat.T)
    f_basis = F_mat_T, cos_m_theta, sin_m_theta
    b_terms = np.column_stack(
        [bessel_term_cached(r_flat, fit.ell_max, n) for n in range(n_bessel)]  # type: ignore
    )
    n0, n1 = np.triu_indices(n_bessel)
    base_beams = np.nan_to_num(
        b_terms[:, n0] * b_terms[:, n1],
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    model = bessel_beam(
        posmap,
        xi0,
        eta0,
        ell_max,
        amps,
        0.0,
        wing_params,
        off,
        base_beams=base_beams,
        f_basis=f_basis,
    )
    model_flat = np.asarray(model).ravel()
    radial_centers, profile, R = radial_profile_lin(
        model,
        posmap,
        xi0=xi0,
        eta0=eta0,
        n_bins=n_radial,
    )
    peak = np.argmax(model_flat)
    profile_norm = model_flat[peak] - off
    profile = (profile - off) / profile_norm

    J_map = build_model_jacobian_from_fit(
        fit,
        linear,
        wing_params,
        base_beams,
        F_mat_T,
        cos_m_theta,
        sin_m_theta,
        r_flat,
    )
    J_r = R @ J_map
    # Propagate the normalization by the fitted peak and background.
    offset_idx = n_linear - 1
    J_q = J_r.copy()
    J_q[:, offset_idx] -= 1.0
    J_n = J_map[peak].copy()
    J_n[offset_idx] -= 1.0
    J_profile = (J_q - profile[:, None] * J_n[None, :]) / profile_norm
    C_profile = J_profile @ full_cov @ J_profile.T
    evals_prof, evecs_prof = np.linalg.eigh(C_profile)
    order = np.argsort(evals_prof)[::-1]
    evals_prof = evals_prof[order]
    evecs_prof = evecs_prof[:, order]
    evals_prof = np.maximum(evals_prof, 0.0)
    if n_modes > 0:
        n_modes = min(n_modes, len(evals_prof))
        evals_prof = evals_prof[:n_modes]
        evecs_prof = evecs_prof[:, :n_modes]
    profile_modes = evecs_prof * np.sqrt(evals_prof)[None, :]  # *nmaps
    profile_sigma = np.sqrt(np.sum(profile_modes**2, axis=1))

    n_modes_actual = len(evals_prof)
    ell = np.arange(lmax + 1)
    bl = np.asarray(beam2bl(profile, radial_centers, lmax=lmax))
    bl_modes = np.empty((len(ell), n_modes_actual), dtype=float)

    # w = radial_centers * np.gradient(radial_centers)
    # area = np.sum(w)
    # mean_modes = np.sum(profile_modes * w[:, None], axis=0) / area
    # residual_modes = profile_modes - mean_modes[None, :]
    for i in range(n_modes_actual):
        bl_modes[:, i] = beam2bl(profile_modes[:, i], radial_centers, lmax=lmax)
        # bl_modes[:, i] = beam2bl(residual_modes[:, i], radial_centers, lmax=lmax)
    bl_sigma = np.sqrt(np.sum(bl_modes**2, axis=1))

    axes = [
        IndexAxis("r", n_radial),
        IndexAxis("ell", len(ell)),
        IndexAxis("mode", n_modes_actual),
        IndexAxis("param", len(p)),
        IndexAxis("param_mode", len(evals)),
    ]
    out = AxisManager(*axes)

    out.wrap("r", 3600 * np.rad2deg(radial_centers), [(0, "r")])
    out.wrap("profile", profile, [(0, "r")])
    out.wrap("profile_sigma", profile_sigma, [(0, "r")])
    out.wrap("profile_modes", profile_modes, [(0, "r"), (1, "mode")])
    out.wrap("ell", ell, [(0, "ell")])
    out.wrap("bl", bl, [(0, "ell")])
    out.wrap("bl_sigma", bl_sigma, [(0, "ell")])
    out.wrap("bl_modes", bl_modes, [(0, "ell"), (1, "mode")])
    out.wrap("cov_eigenvalues", evals, [(0, "param_mode")])
    out.wrap("cov_eigenvectors", evecs, [(0, "param"), (1, "param_mode")])
    out.wrap("profile_norm", profile_norm)
    out.wrap("lmax", lmax)
    out.wrap("n_modes", n_modes_actual)
    if polfit is not None:
        out.wrap(
            "pol",
            _bessel_pol_profile_covariance(
                fit,
                polfit,
                posmap,
                R,
                radial_centers,
                lmax,
                n_modes,
                profile_norm,
            ),
        )

    out_empir = None
    if fits is not None and len(fits) > 1:
        prof_interp = PchipInterpolator(radial_centers, profile)
        r_use = radial_centers
        if not empir_from_model:
            r_use = radial_centers[radial_centers < ext_rad]
        profiles = np.empty((len(fits), len(r_use)))
        for i, aman in enumerate(fits):
            aman_i = aman.copy()
            norm = aman.gauss.amp.value + aman.gauss.off.value - aman.bessel.off.value  # type: ignore
            if empir_from_model:
                aman_i.gauss.xi0 = xi0 * u.rad
                aman_i.gauss.eta0 = eta0 * u.rad
                fmodel = bessel_beam_from_aman(
                    posmap, aman_i, base_beams=base_beams, f_basis=f_basis
                )
                fmodel = np.asarray(fmodel).copy()
                fmodel -= float(aman_i.bessel.off.value)  # type: ignore
                fmodel /= norm
                prof_raw = R @ fmodel.ravel()
                prof_raw[0] = 1
                r_raw = radial_centers
            else:
                prof_raw = (aman_i.rprof.value - aman_i.bessel.off.value) / norm  # type: ignore
                r_raw = aman_i.r.to(u.rad).value  # type: ignore
            prof_i = PchipInterpolator(r_raw, prof_raw)
            prof = prof_i(r_use)
            amp, off, r_off, r_scale, _, _, _ = norm_prof_to_ref(
                r_use, prof, prof_interp, ext_rad * 0.25, False
            )
            prof = prof_i((r_use - r_off) / r_scale)
            profiles[i] = (prof - off) / amp
        out_empir = empirical_profile_covariance(profiles, r_use, lmax, n_modes)
        if out_empir is not None:
            out_empir.wrap("from_model", empir_from_model)

    return out, cast(ndmap, model - float(np.asarray(fit.off.value))), out_empir


def _pol_design_matrix(
    posmap: Float[ndmap, "2 ny nx"],
    tfit: AxisManager,
    fit_wing: bool = True,
) -> tuple[Float[NDArray, "ny*nx n_linear"], NDArray[np.integer], int]:
    r"""
    Construct the linear polarization design matrix using the fitted
    temperature center, Bessel basis and wing transition.

    The columns are `(1-w) B_j(r,theta)`, optionally followed by
    `w F_k(theta)/r**3`, and finally a constant offset. The Bessel
    coefficient ordering is inherited from `tfit.bessel_idx`.

    Returns
    -------
    X : Float[NDArray, "ny*nx n_linear"]
        Unweighted design matrix, flattened in map pixel order.
    idx : NDArray[np.integer]
        Core coefficient indices `(n0, n1, m, term)`.
    n_wing : int
        Number of signed wing columns.
    """
    xi0 = float(cast(u.Quantity, tfit.xi0).to_value(u.rad))
    eta0 = float(cast(u.Quantity, tfit.eta0).to_value(u.rad))
    ell_max = float(cast(u.Quantity, tfit.ell_max).value)
    params = np.asarray(tfit.wing_params.value)
    n_ang = (len(params) - 1) // 2
    idx = np.asarray(tfit.bessel_idx, dtype=int)
    eta, xi = posmap
    xi_rel = np.asarray(xi - xi0).ravel()
    eta_rel = np.asarray(eta - eta0).ravel()
    r = np.hypot(xi_rel, eta_rel)
    theta = np.arctan2(eta_rel, xi_rel)
    F = np.empty((len(r), n_ang))
    F[:, 0] = 1
    for m in range(1, (n_ang + 1) // 2):
        F[:, 2 * m - 1] = np.cos(m * theta)
        F[:, 2 * m] = np.sin(m * theta)
    _, wing_weight = fast_wing_transition(
        r, params[:n_ang], params[n_ang : 2 * n_ang], params[-1], F
    )
    core = _bessel_core_matrix(r, theta, ell_max, tfit.amps.shape[0], idx)
    core *= (1 - wing_weight)[:, None]
    cols = [core]
    if fit_wing:
        cols.append(wing_weight[:, None] * F / np.maximum(r[:, None], 1e-5) ** 3)
    cols.append(np.ones((len(r), 1)))
    return np.column_stack(cols), idx, n_ang if fit_wing else 0


def bessel_pol_beam(
    posmap: Float[ndmap, "2 ny nx"],
    tfit: AxisManager,
    polfit: AxisManager,
) -> Float[ndmap, "2 ny nx"]:
    r"""
    Evaluate the fitted signed Q/U leakage beams.

    Parameters
    ----------
    posmap : Float[ndmap, "2 ny nx"]
        Beam coordinates `(eta, xi)` in radians.
    tfit : AxisManager
        Temperature fit returned by `fit_bessel_map`.
    polfit : AxisManager
        Joint polarization fit returned by `fit_bessel_pol_map`.

    Returns
    -------
    model : Float[ndmap, "2 ny nx"]
        Q/U leakage model in input map units, including fitted offsets.
    """
    X, _, _ = _pol_design_matrix(posmap, tfit, bool(polfit.fit_wing))
    coeff = np.asarray(polfit.linear_coeffs.value)
    model = (X @ coeff.T).T.reshape((2,) + posmap.shape[-2:])
    return enmap.ndmap(model, posmap.wcs)


def fit_bessel_pol_map(
    imap: Float[ndmap, "3 ny nx"],
    icov: Float[ndmap, "3 3 ny nx"],
    posmap: Float[ndmap, "2 ny nx"],
    tfit: AxisManager,
    tmodel: Float[ndmap, "ny nx"],
    map_units: str = "pW",
    fit_wing: bool = True,
    linear_ridge: float = 1e-6,
    wing_ridge: float = 1e-4,
    mask_size: float = np.inf,
    calc_cov: bool = True,
) -> tuple[AxisManager, Float[ndmap, "2 ny nx"]]:
    r"""
    Fit temperature-to-polarization leakage with fixed T-beam geometry.

    Fits Q and U jointly using the full per-pixel TQU precision matrix.
    With the temperature residual fixed, the conditional objective is

    $$
    \chi^2 = \sum_i (d_i-m_i)^T W_i(d_i-m_i),
    $$

    where the T component of `m` is `tmodel`, and the Q/U components
    are linear in their Bessel-core, signed-wing and offset coefficients.
    The Q/U normal matrix uses the polarization block of `W`, while its
    right-hand side includes the cross term `W_{PT}(T-tmodel)`.
    No positivity constraint is applied to polarization leakage.

    Parameters
    ----------
    imap : Float[ndmap, "3 ny nx"]
        Observed `(T, Q, U)` maps for an unpolarized source.
    icov : Float[ndmap, "3 3 ny nx"]
        Per-pixel inverse covariance in TQU component order.
    posmap : Float[ndmap, "2 ny nx"]
        Position maps `(eta, xi)` in radians.
    tfit : AxisManager
        Temperature fit returned by `fit_bessel_map`.
    tmodel : Float[ndmap, "ny nx"]
        Fitted temperature model, including its offset.
    map_units : str, default: "pW"
        Units of fitted Q/U coefficients.
    fit_wing : bool, default: True
        Include independent signed Q/U wing Fourier coefficients.
    linear_ridge : float, default: 1e-6
        Ridge on column-normalized core coefficients.
    wing_ridge : float, default: 1e-4
        Ridge on column-normalized signed wing coefficients.
    mask_size : float, default: np.inf
        Maximum fit radius in radians, relative to the T-fit center.
    calc_cov : bool, default: True
        Store the inverse regularized normal matrix as `full_cov`.
        This is conditional on the fixed temperature geometry/model and
        assumes the supplied precision matrix is absolutely calibrated.

    Returns
    -------
    polfit : AxisManager
        Contains `linear_coeffs` with shape `(2, n_linear)`, `amps`,
        `wing_coeffs`, `off`, `chi2`, `dof`, and optionally `full_cov`.
    model : Float[ndmap, "2 ny nx"]
        Best-fit Q/U maps, including offsets.
    """
    if imap.shape[0] != 3 or icov.shape[:2] != (3, 3):
        raise ValueError("Expected TQU map and 3x3 inverse covariance.")
    if (
        imap.shape[-2:] != posmap.shape[-2:]
        or icov.shape[-2:] != imap.shape[-2:]
        or tmodel.shape != imap.shape[-2:]
    ):
        raise ValueError("Map geometries are incompatible.")
    if linear_ridge < 0 or wing_ridge < 0:
        raise ValueError("Ridge strengths must be nonnegative.")
    X, idx, n_wing = _pol_design_matrix(posmap, tfit, fit_wing)
    n_core = len(idx)
    n_linear = X.shape[1]
    eta, xi = posmap
    xi0 = float(cast(u.Quantity, tfit.xi0).to_value(u.rad))
    eta0 = float(cast(u.Quantity, tfit.eta0).to_value(u.rad))
    r = np.hypot(xi - xi0, eta - eta0).ravel()
    data = np.asarray(imap).reshape(3, -1).T
    W = np.asarray(icov, dtype=float).reshape(3, 3, -1).transpose(2, 0, 1).copy()
    W = 0.5 * (W + W.transpose(0, 2, 1))
    rt = data[:, 0] - np.asarray(tmodel).ravel()
    valid = (
        (r < mask_size)
        & np.all(np.isfinite(data), axis=1)
        & np.isfinite(rt)
        & np.all(np.isfinite(W), axis=(1, 2))
        & (W[:, 1, 1] > 0)
        & (W[:, 2, 2] > 0)
        & (W[:, 1, 1] * W[:, 2, 2] - W[:, 1, 2] ** 2 > 0)
    )
    if not np.any(valid):
        raise ValueError("No valid polarization fitting pixels.")
    X_full = X
    X = X[valid]
    W = W[valid]
    y = data[valid, 1:]
    rt = rt[valid]
    Wpp = W[:, 1:, 1:]
    rhs_pixel = np.einsum("nij,nj->ni", Wpp, y) + W[:, 1:, 0] * rt[:, None]

    # Column normalization keeps core and wing ridges dimensionless.
    norm = np.sqrt(np.einsum("ni,ni,n->i", X, X, np.trace(Wpp, axis1=1, axis2=2)))
    norm[norm == 0] = 1
    Xs = X / norm
    H = np.einsum("ni,nab,nj->aibj", Xs, Wpp, Xs, optimize=True)
    H = H.reshape(2 * n_linear, 2 * n_linear)
    b = np.einsum("ni,na->ai", Xs, rhs_pixel).ravel()
    ridge = np.full(n_linear, linear_ridge)
    ridge[n_core : n_core + n_wing] = wing_ridge
    ridge[-1] = 0
    H += np.diag(np.tile(ridge, 2))
    H = 0.5 * (H + H.T)
    try:
        cf = scipy.linalg.cho_factor(H, lower=True, check_finite=False)
        scaled = scipy.linalg.cho_solve(cf, b, check_finite=False)
        cov_scaled = (
            scipy.linalg.cho_solve(cf, np.eye(len(b)), check_finite=False)
            if calc_cov
            else None
        )
    except np.linalg.LinAlgError:
        scaled = np.linalg.lstsq(H, b, rcond=1e-12)[0]
        cov_scaled = np.linalg.pinv(H, rcond=1e-12) if calc_cov else None
    coeff = scaled.reshape(2, n_linear) / norm
    # Evaluate without redoing the basis: use the original full-pixel design.
    model = enmap.ndmap((X_full @ coeff.T).T.reshape((2,) + imap.shape[-2:]), imap.wcs)
    resid = y - X @ coeff.T
    chi2 = np.einsum("ni,nij,nj->", resid, Wpp, resid)
    chi2 += 2 * np.einsum("ni,ni->", resid, W[:, 1:, 0] * rt[:, None])
    chi2 += np.sum(W[:, 0, 0] * rt**2)
    pol_ax = LabelAxis("pol", ["Q", "U"])
    linear_ax = IndexAxis("linear", n_linear)
    aman = AxisManager(pol_ax, linear_ax)
    unit = u.Unit(map_units)
    aman.wrap("linear_coeffs", coeff * unit, [(0, "pol"), (1, "linear")])
    core_ax = IndexAxis("core", n_core)
    wing_ax = IndexAxis("wing", n_wing)
    aman.wrap("amps", coeff[:, :n_core] * unit, [(0, "pol"), (1, core_ax)])
    aman.wrap(
        "wing_coeffs",
        coeff[:, n_core : n_core + n_wing] * unit,
        [(0, "pol"), (1, wing_ax)],
    )
    aman.wrap("off", coeff[:, -1] * unit, [(0, "pol")])
    index_ax = LabelAxis("bessel_index", ["n0", "n1", "m", "term"])
    aman.wrap("bessel_idx", idx, [(0, "core"), (1, index_ax)])
    aman.wrap("fit_wing", np.bool_(fit_wing))
    aman.wrap("chi2", chi2)
    aman.wrap("dof", 2 * np.sum(valid) - 2 * n_linear)
    aman.wrap("n_fit_pixels", int(np.sum(valid)))
    if cov_scaled is not None:
        invnorm = np.tile(1 / norm, 2)
        cov = cov_scaled * invnorm[:, None] * invnorm[None, :]
        cov_ax = IndexAxis("param", len(cov))
        aman.wrap("full_cov", cov, [(0, cov_ax), (1, cov_ax)])
    return aman, model
