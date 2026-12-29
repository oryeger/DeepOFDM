"""Extended Kalman Filter tracking a subset of an nn.Module's trainable parameters via a
soft-syndrome (LDPC parity check) measurement - unsupervised, no ground-truth bits needed.
See ekf_syndrome.tex for the state-space model this implements:

    theta_i = f(theta_{i-1}) + w_i,     Q = sigma_q^2 I
    y_i     = h_i(theta_i) + v_i,       R = r_scale * diag(max(1 - h_i^2, r_floor)),   y_i = 1 (all checks satisfied)

f is either a random walk (f(theta) = theta) or an AR(1) pull toward the pretrained checkpoint
(f(theta) = alpha*theta + (1-alpha)*theta_pretrained). Both are affine, so F = alpha*I is a
known constant - no autodiff needed in predict(). h_i is whatever measurement_fn the caller
supplies to update() (built from SyndromeLoss.p_vector in escnn_trainer.py); its Jacobian H_i
is obtained via torch.func.jacrev, not hand-derived.

The tracked state is "whatever net.parameters() has requires_grad=True" - callers control
scope entirely through their own freeze logic (e.g. ESCNNDetector.set_load_freeze); this
module has no notion of which parameters those are or what network they belong to.
"""
import math
from typing import Callable, Dict

import torch
from torch import nn
from torch.func import jacrev

# Dense P is O(d^2) memory/compute per update; above this, escnn_load_freeze should be
# narrowed rather than tracking the whole network.
_DENSE_STATE_WARN_DIM = 4000

# r_scale (conf.escnn_ekf_r_scale) applies only to label measurements (genie bits, CRC-verified
# re-encoded bits, pilots). A syndrome measurement always uses this value instead (pure CM-EKF):
# with r_scale < 1 the filter over-trusts the near-zero checks of a slot that fails to decode.
SYNDROME_R_SCALE = 1.0


class EkfParamTracker:
    def __init__(self, net: nn.Module, dynamics: str = 'ar1', alpha: float = 0.99,
                 sigma_p0: float = 0.1, sigma_q: float = 0.01, r_floor: float = 0.4,
                 r_scale: float = 1.0, jacobian_chunk_size: int = 16, state_dtype: torch.dtype = None):
        if dynamics not in ('random_walk', 'ar1'):
            raise ValueError(f"EkfParamTracker: dynamics must be 'random_walk' or 'ar1', got {dynamics!r}")
        self.dynamics = dynamics
        self.alpha = float(alpha) if dynamics == 'ar1' else 1.0
        self.sigma_q2 = float(sigma_q) ** 2
        # Measurement noise: conditional-moments (Bernoulli) covariance, for every measurement type.
        # Each measurement row is the soft value h in [-1, 1] of a parity event - a syndrome check
        # p_m = prod tanh(L/2), or a bit agreement (2b-1)tanh(L/2), which is a degree-one check -
        # i.e. a Bernoulli event with mean (1+h)/2, whose variance in h-units is 1 - h^2. Hence
        # R = r_scale * diag(max(1 - h^2, r_floor)) at the linearization point: the covariance of
        # BONG-LIN / CM-EKF (Jones et al. 2024, Sec. 4.4; Gusakov et al. TSP 2026, eq. 26). A label
        # update is then a natural-gradient step on the BCE (not a Gauss-Newton step on a squared /
        # Brier loss, as with a constant R), and a syndrome update a step on -sum_m log((1+h_m)/2).
        # r_floor guards against R -> 0 for confident outputs (0.4 = TSP's 0.1 clip in probability
        # units, since 1 - h^2 = 4p(1-p) for a bit); r_scale (kappa) tempers the updates (1 = pure).
        # It applies to label measurements only - see SYNDROME_R_SCALE and update()'s r_scale.
        self.r_floor = float(r_floor)
        self.r_scale = float(r_scale)
        # jacrev vmaps this many measurement-vector rows through the backward pass at once;
        # None = all M rows at once (fastest, but memory ~ M * activation size - OOMs on
        # large M/d combinations). Lower this if update() runs out of memory.
        self.jacobian_chunk_size = jacobian_chunk_size

        self.param_names = [n for n, p in net.named_parameters() if p.requires_grad]
        if not self.param_names:
            raise ValueError("EkfParamTracker: net has no trainable parameters - check "
                              "escnn_load_freeze (EKF needs something left unfrozen to track)")
        params_by_name = dict(net.named_parameters())
        self._params = [params_by_name[n] for n in self.param_names]
        self.shapes = [p.shape for p in self._params]
        self.numels = [p.numel() for p in self._params]
        self.d = sum(self.numels)
        self._bound_net = net

        device, dtype = self._params[0].device, self._params[0].dtype
        # state_dtype (optional): keep theta/P in another dtype than the network's own parameters
        # (ekf.py's ONLY_DEEPSIC runs the filter in float64, as AURA does - its DeepSIC_Block.py sets
        # torch's default dtype to float64). _write_back casts back to the parameters' dtype.
        if state_dtype is not None:
            dtype = state_dtype
        theta0 = torch.cat([p.detach().flatten() for p in self._params]).to(device=device, dtype=dtype)
        self.theta_pretrained = theta0.clone()
        self.theta = theta0.clone()
        self.P = (float(sigma_p0) ** 2) * torch.eye(self.d, device=device, dtype=dtype)

        # DEBUG-STATE: which parameters are tracked, and the filter constants.
        print(f"[ekfdbg] tracker init: d={self.d} dynamics={self.dynamics} alpha={self.alpha} "
              f"sigma_p0={float(sigma_p0)} sigma_q={float(sigma_q)} r_floor={self.r_floor} r_scale={self.r_scale} syndrome_r_scale={SYNDROME_R_SCALE} "
              f"params=" + ",".join(f"{n}:{k}" for n, k in zip(self.param_names, self.numels)), flush=True)

        if self.d > _DENSE_STATE_WARN_DIM:
            print(f"[ekf] WARNING: tracked state dim d={self.d} - dense P is O(d^2) memory/compute "
                  f"per block. Consider a narrower escnn_load_freeze scope if this is too slow.",
                  flush=True)

    def _split(self, theta: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = {}
        idx = 0
        for name, shape, numel in zip(self.param_names, self.shapes, self.numels):
            out[name] = theta[idx:idx + numel].view(shape)
            idx += numel
        return out

    @torch.no_grad()
    def _write_back(self):
        for p, val in zip(self._params, self._split(self.theta).values()):
            p.copy_(val)

    def rebind(self, net: nn.Module):
        """Re-point at a freshly (re)constructed module with the same trainable-param layout
        (evaluate.py rebuilds self.detector every SNR via _initialize_detector+load_weights,
        so the old module's parameters are gone). theta_pretrained is refreshed to that new
        checkpoint - each SNR may load a different one. theta/P, the online-tracked state,
        carry over unchanged and get pushed into the new module immediately, so this SNR
        starts from where the filter left off, not from the freshly-loaded checkpoint. No-op
        if already bound to this exact module (called once per block; only actually rebinds
        on the first block of a new SNR)."""
        if net is self._bound_net:
            return
        params_by_name = dict(net.named_parameters())
        self._params = [params_by_name[n] for n in self.param_names]
        self._bound_net = net
        self.theta_pretrained = torch.cat([p.detach().flatten() for p in self._params]).to(
            device=self.theta.device, dtype=self.theta.dtype)
        self._write_back()

    def predict(self):
        """theta_{i|i-1} = f(theta_{i-1|i-1}),  P_{i|i-1} = alpha^2 P_{i-1|i-1} + Q."""
        a = self.alpha
        # DEBUG-STATE: state-evolution diagnostics, read by update()'s stats (no effect on the filter).
        with torch.no_grad():
            self._dbg_pdiag_post_prev = float(self.P.diagonal().mean())   # P_{i-1|i-1} mean diag
            self._dbg_pull_rms = float(((1.0 - a) * (self.theta - self.theta_pretrained)).norm()
                                       / math.sqrt(self.d)) if a != 1.0 else 0.0
        if a != 1.0:
            self.theta = a * self.theta + (1.0 - a) * self.theta_pretrained
            self.P.mul_(a * a)
        self.P.diagonal().add_(self.sigma_q2)

    def _step(self, measurement_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor], r_scale: float = None):
        """Kalman step for measurement_fn at the current prior (theta, P), without applying it.
        r_scale: this measurement's R multiplier (None = self.r_scale).
        Returns (dtheta, K, S, Kt, p_hat, H, dy), or None when measurement_fn returns nothing."""
        r_scale = self.r_scale if r_scale is None else float(r_scale)

        def h(theta):
            p = measurement_fn(self._split(theta))
            return p, p

        H, p_hat = jacrev(h, has_aux=True, chunk_size=self.jacobian_chunk_size)(self.theta)
        if p_hat.numel() == 0:
            return None
        dy = torch.ones_like(p_hat) - p_hat
        S = H @ self.P @ H.T
        S.diagonal().add_(r_scale * (1.0 - p_hat.detach() ** 2).clamp(min=self.r_floor))
        HP = H @ self.P                       # (M, d)
        Kt = torch.linalg.solve(S, HP)        # (M, d) = S^-1 H P
        K = Kt.T                              # (d, M)
        return K @ dy, K, S, Kt, p_hat, H, dy

    def aura_update(self, measurement_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
                    y: torch.Tensor, R: torch.Tensor, lin_at_predicted: bool = False) -> dict:
        """One predict + measurement update, step for step as AURA's full-weight (no latent)
        baseline does it - Gerson et al., AURA-Receiver repo, BONG_torch_version/BONG.py
        Update_BONG_lin_full_OU with SSM_predict.py predict_full_OU (used by ekf.py's ONLY_DEEPSIC):
            y_pred, H = h(theta), dh/dtheta at the PRE-predict mean (AURA evaluates model(obs) and
                        its jacrev at block.z_layers before applying the prediction);
                        lin_at_predicted=True linearizes at the predicted mean instead
            predict:    theta' = alpha*theta + (1-alpha)*theta_pretrained,  P' = alpha^2 P + sigma_q^2 I
                        (AURA's OU: gamma*m + (1-gamma)*m0, gamma^2 P + (1-gamma^2) P0 - identical with
                        alpha = gamma, P0 = sigma_p0^2 I, sigma_q^2 = (1-gamma^2) sigma_p0^2)
            S = R + H P' H^T,  C = P' H^T,  K = lstsq(S, C^T)^T
            theta <- theta' + K (y - y_pred),  P <- P' - K S K^T   (no symmetrization, as AURA)
        measurement_fn(param_dict) -> flat predicted measurement h(theta); y: the actual
        measurement (same shape); R: (M, M) measurement noise covariance."""
        def h(theta):
            out = measurement_fn(self._split(theta))
            return out, out

        if lin_at_predicted:
            self.predict()
            H, y_pred = jacrev(h, has_aux=True, chunk_size=self.jacobian_chunk_size)(self.theta)
        else:
            H, y_pred = jacrev(h, has_aux=True, chunk_size=self.jacobian_chunk_size)(self.theta)
            self.predict()
        y_pred = y_pred.detach()
        S = R + H @ self.P @ H.T
        C = self.P @ H.T
        K = torch.linalg.lstsq(S, C.T).solution.T
        dy = y - y_pred
        dtheta = K @ dy
        self.theta = self.theta + dtheta
        self.P = self.P - K @ S @ K.T
        self._write_back()
        return {'dtheta_rms': float(dtheta.norm() / math.sqrt(self.d)),
                'innov_rms': float(dy.norm() / math.sqrt(dy.numel()))}

    def update(self, measurement_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
               reference_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor] = None,
               r_scale: float = None) -> dict:
        """measurement_fn(param_dict) -> flat check-satisfaction vector p_i, differentiated
        w.r.t. param_dict's values (e.g. via torch.func.functional_call inside measurement_fn).
        Punctured-touching checks are expected to already be handled by measurement_fn
        (SyndromeLoss.p_vector excludes them in restricted mode / fills them via the
        erasure-peeling fallback), so no separate pruning happens here.

        y_i = 1 (all checks satisfied) is implicit: the innovation is 1 - p_i directly.

        reference_fn (diagnostic only, never applied): a second measurement function, e.g. the
        slot's true bits in ekfi's agreement form. Its Kalman step is computed from the same
        prior (theta, P) and the returned stats get 'cos_ref', the cosine similarity between the
        applied update and that reference update (+1 same direction, 0 unrelated, <0 opposed).
        Costs a second Jacobian and gain solve.

        r_scale: R multiplier of measurement_fn (None = self.r_scale, for labels). Callers pass
        SYNDROME_R_SCALE for a syndrome measurement. reference_fn is a label measurement, so it
        always uses self.r_scale."""
        r_scale = self.r_scale if r_scale is None else float(r_scale)
        step = self._step(measurement_fn, r_scale)
        if step is None:
            return {'skipped': True}
        dtheta, K, S, Kt, p_hat, H, dy = step
        cos_ref = None
        if reference_fn is not None:
            ref = self._step(reference_fn)
            if ref is not None:
                cos_ref = float(torch.nn.functional.cosine_similarity(dtheta, ref[0], dim=0, eps=1e-12))

        # DEBUG-STATE: diagnostics of this update, all computed at the prior (no effect on the filter).
        # Rows with p_hat < 0 are "wrong" rows (for a label measurement: wrong-sign bits). dth_wrong /
        # dth_right split the applied step into what the wrong / correct rows contribute (K is linear
        # in dy, so dtheta = dth_wrong + dth_right exactly). w = |H_i| / R_i is the per-row weight in the
        # information H^T R^-1 H - it shows whether R's floor leaves confident rows with ~0 weight.
        sqd = math.sqrt(self.d)
        with torch.no_grad():
            ph, Hd, dyd = p_hat.detach(), H.detach(), dy.detach()
            wrong = ph < 0
            R_vec = r_scale * (1.0 - ph ** 2).clamp(min=self.r_floor)
            floored = (1.0 - ph ** 2) < self.r_floor
            hn = Hd.norm(dim=1)
            w_row = hn / R_vec
            dth_wrong = K[:, wrong] @ dyd[wrong]
            dth_right = K[:, ~wrong] @ dyd[~wrong]

            def _m(x, sel):
                return float(x[sel].mean()) if bool(sel.any()) else float('nan')
            dbg = {
                'p_prior_std': math.sqrt(float(self.P.diagonal().mean())),
                'p_post_prev_std': math.sqrt(getattr(self, '_dbg_pdiag_post_prev', float('nan'))),
                'pull_rms': getattr(self, '_dbg_pull_rms', float('nan')),
                'n_wrong': int(wrong.sum()),
                'floored_wrong': _m(floored.float(), wrong),
                'floored_right': _m(floored.float(), ~wrong),
                'wrong_absp_gt_0p995': _m((ph.abs() > 0.995).float(), wrong),   # |L| > ~6 for a bit row
                'H_norm_wrong': _m(hn, wrong), 'H_norm_right': _m(hn, ~wrong),
                'w_wrong': _m(w_row, wrong), 'w_right': _m(w_row, ~wrong),
                'dth_wrong_rms': float(dth_wrong.norm() / sqd), 'dth_right_rms': float(dth_right.norm() / sqd),
            }

        self.theta = self.theta + dtheta
        self.P = self.P - K @ S @ Kt
        self.P = 0.5 * (self.P + self.P.T)    # guard against float asymmetry drift
        self._write_back()

        # DEBUG-STATE: posterior P, drift from the pretrained checkpoint, and the same measurement
        # re-evaluated at the updated theta (did one step fix the rows it was given?).
        with torch.no_grad():
            dbg['p_post_std'] = math.sqrt(float(self.P.diagonal().mean()))
            dbg['drift_rms'] = float((self.theta - self.theta_pretrained).norm() / sqd)
            p_after = measurement_fn(self._split(self.theta)).detach()
            dbg['frac_sat_after'] = float((p_after > 0).float().mean()) if p_after.numel() else float('nan')
            dbg['mean_p_after'] = float(p_after.mean()) if p_after.numel() else float('nan')
            dbg['still_wrong'] = _m((p_after < 0).float(), wrong)   # of the prior-wrong rows
            dbg['newly_wrong'] = _m((p_after < 0).float(), ~wrong)  # of the prior-correct rows

        return {'skipped': False, 'num_checks': int(p_hat.numel()),
                'mean_hard_sat': float((p_hat > 0).float().mean()),
                # Raw mean of p_hat itself (range [-1, 1], unlike mean_hard_sat's [0, 1]) -
                # keeps the confidence magnitude mean_hard_sat's >0 threshold throws away, so
                # e.g. "barely satisfied" (p~0.01) and "confidently satisfied" (p~0.99) don't
                # both just read as "satisfied".
                'mean_p': float(p_hat.mean()),
                # Size of this update: RMS change per tracked weight, ||dtheta|| / sqrt(d) - same
                # per-weight scale as sigma_q / sigma_p0 (and an SGD learning rate), so a collapse
                # toward 0 means the filter has effectively stopped updating.
                'dtheta_rms': float(dtheta.norm() / math.sqrt(self.d)),
                'cos_ref': cos_ref, 'dbg': dbg}
