import os
from python_code import conf

from python_code.utils.constants import NUM_SAMPLES_PER_SLOT, SAMPLING_RATE, CP, FIRST_CP, FFT_size
import matplotlib.pyplot as plt
import numpy as np

# Passed to Sionna's time_lag_discrete_time_channel() instead of its own default (3us, sized
# for a generic 100ns-nominal-delay-spread model per Sionna's own docstring - oversized for
# some models here, undersized for others). 1us was chosen jointly with SAMPLING_RATE (see
# constants.py) to capture ~96-97% of TDL-C-300's actual channel power (95%/99% points are
# 651ns/1892ns) while keeping the resulting filter length comfortably inside CP at
# SAMPLING_RATE=15.36e6 (~+7 taps of margin) - the weakest, farthest-out ~3-4% of multipath
# power is truncated rather than aliased into ISI/ICI. Revisit if a channel_model with a longer
# tail than TDL-C-300 gets used - this isn't re-derived per model/delay_spread.
MAXIMUM_DELAY_SPREAD = 1e-6

_cp_debug_printed = False
_ta_printed = False
# Receiver sampling offset, in samples after the zero-delay tap (index -l_min = 6), i.e. tap 8. Checked for
# TDL-C 300 ns with ekfis/ekfit over 8 seeds: at 24 REs taps 7-9 give the same BLER within the noise and 6 / 10
# are slightly worse, at 4 REs it makes no difference.
TA_AFTER_ZERO_DELAY = 2
# Set by conv_cir each time it generates a channel, logged by ekf.py's [ta] lines (None: no TDL channel yet)
last_channel_ta = None


def band_delay(H: np.ndarray) -> np.ndarray:
    """Delay (in samples, relative to the receiver sampling offset) that the channel shows over the
    allocated REs, one value per user: the phase slope from RE to RE, power-weighted and averaged
    over the rx antennas. H: (num_res, n_ants, n_users) complex. nan for a single RE."""
    if H.shape[0] < 2:
        return np.full(H.shape[2], np.nan)
    return -np.angle((H[1:] * H[:-1].conj()).sum(axis=(0, 1))) * FFT_size / (2 * np.pi)


if os.getenv("CUDA_VISIBLE_DEVICES") is None:
    gpu_num = 0 # Use "" to use the CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{gpu_num}"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Import Sionna
try:
    import sionna
except ImportError as e:
    # Install Sionna if package is not already installed
    import os
    if os.name == 'nt':  # Windows
        os.system("pip install sionna >nul 2>&1")
    else:  # Unix/Linux/macOS
        os.system("pip install sionna >/dev/null 2>&1")
    import sionna

if os.name == "posix":
    sionna.rt = None
    sionna.config.enable_rtx = False


import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except RuntimeError as e:
        print(e)
tf.get_logger().setLevel('ERROR')
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    except RuntimeError as e:
        print(e)
tf.get_logger().setLevel('ERROR')

try:
    from sionna.channel.tr38901 import TDL
    from sionna.channel import cir_to_time_channel, time_lag_discrete_time_channel
    from sionna.channel import ApplyTimeChannel
    _sn_config = sionna.config
except ImportError:  # Sionna >= 1.0 moved channel/config under sionna.phy
    from sionna.phy.channel.tr38901 import TDL
    from sionna.phy.channel import cir_to_time_channel, time_lag_discrete_time_channel
    from sionna.phy.channel import ApplyTimeChannel
    from sionna.phy import config as _sn_config
from typing import Tuple


class TDLChannel:
    @staticmethod
    def _get_spatial_correlation_matrices(correlation_level: str, num_tx_ant: int, num_rx_ant: int):
        """
        Generate spatial correlation matrices for TX and RX based on 3GPP TS 38.101-4 correlation model.

        Args:
            correlation_level: One of 'none', 'low', 'medium', 'medium_a', 'high', or 'custom'
            num_tx_ant: Number of transmit antennas
            num_rx_ant: Number of receive antennas

        Returns:
            Tuple of (tx_correlation_matrix, rx_correlation_matrix)

        Note:
            3GPP TS 38.101-4 defines correlation using α and β parameters.
            The correlation matrix is: R(n,m) = [(α^|n-m| + β^|n-m|)/2] for n≠m, and 1 for n=m
        """
        if correlation_level == 'none' or correlation_level is None:
            return None, None

        # 3GPP TS 38.101-4 correlation parameters
        # Format: (α, β)
        correlation_params = {
            'low': (0.0, 0.0),           # Low correlation
            'medium': (0.3, 0.9),        # Medium correlation
            'medium_a': (0.3, 0.3874),   # Medium Correlation A
            'high': (0.9, 0.9)           # High correlation
        }

        # Check for custom correlation parameters
        if correlation_level == 'custom':
            # Get custom α and β from config
            alpha = getattr(conf, 'spatial_correlation_alpha', 0.0)
            beta = getattr(conf, 'spatial_correlation_beta', 0.0)
        else:
            params = correlation_params.get(correlation_level)
            if params is None:
                print(f"Warning: Unknown correlation level '{correlation_level}', using 'none'")
                return None, None
            alpha, beta = params

        # Generate correlation matrices using 3GPP model
        def generate_correlation_matrix_3gpp(num_ant, alpha, beta):
            """
            Generate correlation matrix according to 3GPP TS 38.101-4
            R(n,m) = [(α^|n-m| + β^|n-m|)/2] for n≠m
            R(n,n) = 1
            """
            R = np.zeros((num_ant, num_ant), dtype=np.complex128)
            for i in range(num_ant):
                for j in range(num_ant):
                    if i == j:
                        R[i, j] = 1.0
                    else:
                        distance = abs(i - j)
                        R[i, j] = (alpha ** distance + beta ** distance) / 2.0
            return tf.constant(R, dtype=tf.complex64)

        # tx_corr = generate_correlation_matrix_3gpp(num_tx_ant, alpha, beta)
        tx_corr = tf.eye(num_tx_ant, dtype=tf.complex64)
        rx_corr = generate_correlation_matrix_3gpp(num_rx_ant, alpha, beta)

        return tx_corr, rx_corr

    @staticmethod
    def conv_cir(y_in: np.ndarray, conv_size: int, noise_var: float, num_slots: int, external_channel: tf.Tensor, seed: int) -> Tuple[np.ndarray, tf.Tensor]:
        # Set random seed for reproducibility
        _sn_config.seed = seed

        # Get spatial correlation matrices if configured
        spatial_corr_level = getattr(conf, 'spatial_correlation', 'none')
        tx_corr, rx_corr = TDLChannel._get_spatial_correlation_matrices(
            spatial_corr_level,
            y_in.shape[0],
            conf.n_ants
        )

        # Create TDL channel with optional spatial correlation
        tdl_params = {
            'model': conf.channel_model,
            'delay_spread': float(conf.delay_spread),
            'carrier_frequency': float(conf.carrier_frequency),
            'num_tx_ant': y_in.shape[0],
            'num_rx_ant': conf.n_ants,
            'min_speed': conf.speed
        }

        # Add spatial correlation if configured (use separate tx/rx matrices)
        if rx_corr is not None:
            tdl_params['rx_corr_mat'] = rx_corr
        if tx_corr is not None:
            tdl_params['tx_corr_mat'] = tx_corr

        tdl = TDL(**tdl_params)


        # num_time_samples = NUM_SAMPLES_PER_SLOT * num_slots
        num_time_samples = NUM_SAMPLES_PER_SLOT
        bandwidth  = SAMPLING_RATE


        l_min, l_max = time_lag_discrete_time_channel(bandwidth, maximum_delay_spread=MAXIMUM_DELAY_SPREAD)
        l_tot = l_max-l_min+1

        global _cp_debug_printed
        if not _cp_debug_printed:
            # One-time check: if l_tot (the channel filter's tap support, which pads real
            # multipath delay with the sinc-interpolation filter's own ringing) exceeds the
            # cyclic prefix, some tail energy wraps into the next OFDM symbol instead of being
            # absorbed by the CP - genuine ISI/ICI, a property of (model, delay_spread, CP)
            # alone, independent of num_res (so it'd affect every RE's frequency response, not
            # just ones near a particular num_res boundary).
            margin = min(CP, FIRST_CP) - l_tot
            print(f"[CP-check] channel_model={conf.channel_model} delay_spread={conf.delay_spread*1e9:.0f}ns "
                  f"l_min={l_min} l_max={l_max} l_tot={l_tot} | CP={CP} FIRST_CP={FIRST_CP} | "
                  f"margin(min(CP,FIRST_CP)-l_tot)={margin} "
                  f"{'(CP INSUFFICIENT - ISI/ICI expected)' if margin < 0 else '(CP sufficient)'}",
                  flush=True)
            _cp_debug_printed = True

        if tf.size(external_channel) == 0:
            drift_index = getattr(conf, 'channel_drift_base_index', 0)
            # channel_drift_force_freeze (ekf.py only, set once in ekf.main()): without it,
            # drift_index==0 falls through to the plain tdl() branch below, which - unlike
            # generate_drift_channel(freeze_time=True) - lets the channel evolve continuously
            # across the slot via a real Doppler ramp. That makes group 0 the only group whose
            # channel isn't a frozen per-group snapshot (every later group has a nonzero
            # drift_index and always takes the generate_drift_channel path); this flag forces
            # index 0 through the same frozen path as every other group, for consistency within
            # a drift run. Left off by default because regular (non-ekf) evaluate.py runs stay at
            # drift_index==0 for their whole run, and rely on exactly this intra-slot ramp for
            # conf.speed to have any effect at all - freezing it there would silently zero out
            # mobility effects for every non-ekf run.
            if drift_index or getattr(conf, 'channel_drift_force_freeze', False):
                from python_code.channel.sionna.TDL_drift import generate_drift_channel
                h_time = generate_drift_channel(tdl_params, num_time_samples + l_tot - 1, bandwidth,
                                                seed=seed, channel_drift_index=drift_index,
                                                num_samples_per_slot=NUM_SAMPLES_PER_SLOT,
                                                batch_size=conv_size)
            else:
                cir = tdl(conv_size, num_time_samples+l_tot-1, bandwidth)
                h_time = cir_to_time_channel(bandwidth, *cir, l_min, l_max, normalize=True)
            if conf.plot_channel:
                colors = ['g', 'r', 'k', 'b', 'c', 'm', 'orange', 'purple']
                n_rx_ant = h_time.shape[2]
                for ant in range(n_rx_ant):
                    h_ant = abs(h_time[0, 0, ant, 0, 0, 0, :])
                    plt.plot(np.abs(h_ant), linestyle='-', color=colors[ant % len(colors)],
                             label=f'Ant {ant}, peak@ {np.argmax(h_ant)}')
                plt.title('TDL-'+conf.channel_model+', delay spread='+str(int(round(float(conf.delay_spread)*1e9)))+' nsec', fontsize=10)
                plt.xlabel('time (samples)', fontsize=10)
                plt.ylabel('h', fontsize=10)
                plt.legend(fontsize=7)
                plt.grid()
                plt.show()
        else:
            h_time = external_channel

        channel_time = ApplyTimeChannel(num_time_samples, l_tot=l_tot, add_awgn=True)
        y_tf = tf.convert_to_tensor(y_in)
        # Receiver sampling offset: a constant tap (see TA_AFTER_ZERO_DELAY), the same in every slot, seed and
        # run. Until 2026-12-24 it was the strongest tap of each slot, so when the strongest tap changed the
        # offset jumped by whole samples and every RE got a sudden phase rotation (2*pi*n*k/FFT_size) -
        # invisible to a receiver that re-estimates the channel per slot (LMMSE), but not to one that tracks
        # it across slots (ekf.py).
        TA = -int(l_min) + TA_AFTER_ZERO_DELAY
        global _ta_printed, last_channel_ta
        if not _ta_printed:
            print(f"[TA] receiver sampling offset = {TA} samples (zero-delay tap + {TA_AFTER_ZERO_DELAY}) in every slot", flush=True)
            _ta_printed = True
        if tf.size(external_channel) == 0:
            h_taps = np.asarray(h_time[0, 0, :, 0, :, 0, :])           # (n_ants, n_users, l_tot), first sample
            lags = np.arange(h_taps.shape[-1]) - TA
            H_band = np.einsum('aul,kl->kau', h_taps,
                               np.exp(-2j * np.pi * np.outer(np.arange(conf.num_res), lags) / FFT_size))
            last_channel_ta = {'strongest_tap': lags[(np.abs(h_taps) ** 2).sum(axis=0).argmax(axis=-1)],
                               'delay': band_delay(H_band)}
        no = tf.convert_to_tensor(float(noise_var))
        y_out = np.zeros([1,1,conf.n_ants,NUM_SAMPLES_PER_SLOT*num_slots],dtype=np.complex128)
        for slot in range(num_slots):
            y_reshaped = tf.reshape(y_tf[:,:,slot*num_time_samples:(slot+1)*num_time_samples], [conv_size, 1, y_in.shape[0], num_time_samples])
            y_reshaped = tf.cast(y_reshaped, h_time.dtype)
            y_out_cur_slot = channel_time([y_reshaped, h_time, no])
            y_out_cur_slot = y_out_cur_slot[:,:,:,TA:-l_tot+1+TA]
            y_out[:,:,:,slot*num_time_samples:(slot+1)*num_time_samples] = y_out_cur_slot.numpy()
        y_out = np.reshape(y_out, (1, conf.n_ants, int(NUM_SAMPLES_PER_SLOT*num_slots)))
        return y_out, h_time


