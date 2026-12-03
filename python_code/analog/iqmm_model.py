import numpy as np

from python_code.utils.constants import FFT_size


def apply_iq_mismatch(signal, gain_mismatch_dB=0.0, phi=0.0, center_bin=0.0):
    """
    Apply IQ imbalance impairment using alpha-beta model:
        y = alpha * x + beta * conj(x)

    Args:
        signal : complex ndarray
            Input baseband time-domain signal (time along the last axis)
        gain_mismatch_dB : float
            Gain mismatch between I and Q branches in dB (e.g. 0.5 dB)
        phi : float
            Phase mismatch in radians (e.g. 5 deg = np.deg2rad(5) = 0.0872665)
        center_bin : float
            FFT bin (may be half-integer) where the LO sits, i.e. the center of the image mirror.
            The REs occupy bins 0..num_res-1, so with center_bin=0 the image of bin k lands on bin -k,
            which is outside the band and gets discarded (only the DC bin is affected). Passing
            center_bin=(num_res-1)/2 puts the LO at the band center, so the image of RE k lands on
            RE num_res-1-k, as in a real direct-conversion receiver. Implemented as: shift the band
            down to DC, apply the IQ mismatch, shift back up - the alpha term is unchanged and the
            conj term gets the factor exp(j*2*pi*2*center_bin*n/FFT_size).

    Returns:
        distorted : complex ndarray
            Output signal with IQ imbalance
    """
    # Convert dB mismatch to linear epsilon
    epsilon = 10 ** (gain_mismatch_dB / 20.0) - 1

    alpha = np.cos(phi / 2) + 1j * epsilon * np.sin(phi / 2)
    beta = epsilon * np.cos(phi / 2) - 1j * np.sin(phi / 2)

    conj_term = np.conj(signal)
    if center_bin != 0:
        n = np.arange(signal.shape[-1])
        conj_term = conj_term * np.exp(1j * 2 * np.pi * 2 * center_bin * n / FFT_size)

    return alpha * signal + beta * conj_term
