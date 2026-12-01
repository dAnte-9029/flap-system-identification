"""Right-endpoint quadrature in the fixed origin-heading frame."""
import numpy as np

DT = .020
POSITION_WEIGHT = 1.0 / 8.0


def local_displacement(ned, psi):
    """Rotate measured NED displacement by the inverse launch heading."""
    psi = np.asarray(psi).reshape(-1, 1)
    c, s = np.cos(psi), np.sin(psi)
    n, e, d = np.moveaxis(ned, -1, 0)
    return np.stack((c*n + s*e, -s*n + c*e, d), axis=-1).astype('f4')


def fit_position_scale(displacement, origin_velocity):
    """Train RMS departure from origin-velocity extrapolation; shared xy scale."""
    t = DT * np.arange(1, displacement.shape[1]+1)
    innovation = displacement - origin_velocity[:, None] * t[None, :, None]
    variance = np.square(innovation).mean((0, 1))
    variance[:2] = variance[:2].mean()
    scale = np.sqrt(variance)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError('Need finite positive train-only position scales')
    return scale.astype('f4')


def position_loss(physical_prediction, measured_local_displacement, scale):
    """Mean dimensionless 3D displacement MSE for normalized auxiliary loss."""
    predicted_displacement = (DT * physical_prediction[..., 2:5]).cumsum(1)
    return ((predicted_displacement-measured_local_displacement)/scale).square().mean()
