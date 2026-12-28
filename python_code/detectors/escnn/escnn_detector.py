import torch
from torch import nn
import torch.nn.functional as F

from python_code import conf

HIDDEN_BASE_SIZE = 16


class FiLMLayer(nn.Module):
    """
    FiLM: Feature-wise Linear Modulation
    x:     (B, C, H, W)
    cond_vec:  (B, cond_dim)
    """
    def __init__(self, in_channels: int, cond_dim: int):
        super().__init__()
        self.gamma = nn.Linear(cond_dim, in_channels)
        self.beta = nn.Linear(cond_dim, in_channels)

        # Gamma → start at 1  (identity scaling)
        nn.init.constant_(self.gamma.weight, 0.0)
        nn.init.constant_(self.gamma.bias, 1.0)

        # Beta → start at ε = 1e-4  (small offset)
        nn.init.constant_(self.beta.weight, 0.0)
        nn.init.constant_(self.beta.bias, 1e-4)

    def forward(self, x, cond_vec):
        # x: (B, C, H, W), cond_vec: (B, cond_dim)
        gamma = self.gamma(cond_vec).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta = self.beta(cond_vec).unsqueeze(-1).unsqueeze(-1)    # (B, C, 1, 1)
        return gamma * x + beta


_PROB_EPS = 1e-7  # logit() clamp for the LLR-domain baselines: |LLR| <= ~16.1


class ESCNNDetector(nn.Module):
    def __init__(self, num_bits, n_users, user: int = 0):
        """
        cond_dim:
            Dimension of conditioning vector for FiLM (e.g. SNR features).
            If None, FiLM is disabled and the model behaves exactly like
            the original ESCNNDetector.

        user: index of the user this module refines (only used by the esllrsy/esllrs baselines,
            which need to locate that user's own primary-LLR channels in the input).

        Reviewer-ablation baselines (#11/#23), both flags False = unchanged ESCNN ('conv'):
          conf.esllrsy - element-wise scale over all inputs (rx samples and/or primary
                        LLRs, per no_probs/no_samples), then ONE 1x1 linear layer (per RE, no
                        neighbouring subcarriers, no nonlinearity) to this user's num_bits LLRs.
          conf.esllrs - element-wise scale over this user's own primary LLRs only:
                        L'[n, b] = w[n, b] * L[n, b]. No rx samples, no other users, no convs.
          Both baselines work in the LLR domain (primary probabilities -> logit) and are
          initialized to the identity, i.e. they start as the unaugmented primary.
        """
        super(ESCNNDetector, self).__init__()
        torch.manual_seed(42)
        esllrsy = bool(getattr(conf, 'esllrsy', False))
        esllrs = bool(getattr(conf, 'esllrs', False))
        if esllrsy and esllrs:
            raise ValueError("ESCNNDetector: esllrsy and esllrs are mutually exclusive")
        self.arch = 'esllrsy' if esllrsy else ('esllrs' if esllrs else 'conv')
        self.user = user
        self.num_bits = num_bits

        # --------- original channel computation ----------
        no_samples = getattr(conf, 'no_samples', False)
        if conf.no_probs and no_samples:
            raise ValueError("ESCNNDetector: no_probs and no_samples are mutually exclusive")
        if conf.no_probs:
            conv_num_channels = int(conf.n_ants * 2)              # samples only
        elif no_samples:
            conv_num_channels = int(num_bits * n_users)           # LLRs only
        else:
            conv_num_channels = int(num_bits * n_users + conf.n_ants * 2)

        hidden_size = HIDDEN_BASE_SIZE * num_bits

        # --------- original scaling parameter ------------
        # complex_scale: same parameter (name, size, freezing), but on the rx-sample channels each (I, Q) pair
        # holds one complex weight per antenna and RE (w_re in the I entry, w_im in the Q entry), so an RE can
        # also be rotated - see _apply_complex_scale. The prior channels keep the real scale.
        self.complex_scale = bool(conf.scale_input and getattr(conf, 'complex_scale', False))
        if conf.scale_input:
            self.scale = nn.Parameter(torch.ones(conv_num_channels * conf.num_res))
            if self.complex_scale:
                if no_samples:
                    raise ValueError("ESCNNDetector: complex_scale needs the rx samples (no_samples must be False)")
                with torch.no_grad():  # start at 1 + 0j, i.e. no change, like the real scale
                    self.scale.view(conv_num_channels, conf.num_res)[1:2 * conf.n_ants:2] = 0.0
        else:
            self.scale = None

        # --------- original conv layers ------------------
        self.fc1 = nn.Conv2d(
            in_channels=conv_num_channels,
            out_channels=hidden_size,
            kernel_size=(conf.kernel_size, 1),
            padding="same"
        )
        self.fc2 = nn.Conv2d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=(conf.kernel_size, 1),
            padding="same"
        )
        self.fc3 = nn.Conv2d(
            in_channels=hidden_size,
            out_channels=num_bits,
            kernel_size=(conf.kernel_size, 1),
            padding="same"
        )

        # --------- original activations ------------------
        self.activation1 = nn.ReLU()
        self.activation2 = nn.ReLU()
        self.activation3 = nn.Sigmoid()

        # --------- dropout (applied after each hidden ReLU) ------
        dropout_rate = getattr(conf, 'escnn_dropout', 0.0)
        self.dropout1 = nn.Dropout2d(dropout_rate) if dropout_rate > 0.0 else None
        self.dropout2 = nn.Dropout2d(dropout_rate) if dropout_rate > 0.0 else None

        # --------- FiLM integration (optional) -----------
        # cond_dim = conf.n_ants * 2 * conf.num_res
        cond_dim = conf.n_ants * 2
        if conf.use_film:
            # FiLM on the hidden feature maps (same C as fc1/fc2 outputs)
            self.film1 = FiLMLayer(hidden_size, cond_dim)
            self.film2 = FiLMLayer(hidden_size, cond_dim)
        else:
            self.film1 = None
            self.film2 = None

        self.stage = "base"  # default
        self._load_freeze_mode = "none"  # set by set_load_freeze, re-applied by set_stage below
        freeze_mode = getattr(conf, 'escnn_load_freeze', 'none')
        loading_weights = bool(getattr(conf, 'load_escnn_weights_tag', ''))
        # Bypass only applies from scratch (no loaded weights): scale/fc2 are skipped in forward().
        # When loading weights the frozen layers contribute their loaded values as before.
        self._bypass_scale = (not loading_weights) and freeze_mode in (
            "scale", "last_conv_only", "first_conv_only", "all")
        # 'escnn_two_layers' is an architecture, not only a freeze: fc2 is skipped with loaded weights too
        # (same network as training from scratch with 'second_conv').
        self._bypass_fc2 = freeze_mode == "escnn_two_layers" or ((not loading_weights) and freeze_mode in (
            "second_conv", "scale_only", "last_conv_only", "first_conv_only", "first_conv_and_scale_only", "all"))
        self.set_load_freeze(freeze_mode)

        # --------- reviewer-ablation baselines (esllrsy / esllrs) ---------
        # fc1/fc2/fc3/scale above stay constructed (unused) so set_stage/set_load_freeze and
        # save/load keep working unchanged.
        self.n_rx_ch = 0 if conf.no_probs or no_samples else int(conf.n_ants * 2)
        self.base_scale = None
        self.head_1x1 = None
        if self.arch != 'conv':
            if freeze_mode != 'none' or loading_weights or conf.use_film:
                raise ValueError(f"ESCNNDetector: {self.arch}=True supports only escnn_load_freeze='none', "
                                 f"no loaded weights and no FiLM")
            if self.arch == 'esllrs' and conf.no_probs:
                raise ValueError("ESCNNDetector: esllrs needs the primary LLRs (no_probs must be False)")
            own_start = (0 if conf.no_probs else self.n_rx_ch + user * num_bits)
            self.own_slice = slice(own_start, own_start + num_bits)
            if self.arch == 'esllrs':
                self.base_scale = nn.Parameter(torch.ones(num_bits * conf.num_res))
            else:  # esllrsy
                self.base_scale = nn.Parameter(torch.ones(conv_num_channels * conf.num_res))
                self.head_1x1 = nn.Conv2d(conv_num_channels, num_bits, kernel_size=(1, 1))
                with torch.no_grad():
                    self.head_1x1.weight.zero_()
                    self.head_1x1.bias.zero_()
                    if not conf.no_probs:  # identity on this user's own LLRs
                        for n in range(num_bits):
                            self.head_1x1.weight[n, own_start + n, 0, 0] = 1.0

    def _forward_baseline(self, rx_prob):
        """esllrsy / esllrs. rx_prob: (B, C_in, num_res, 1), with the primary
        probabilities in the channels after the 2*n_ants rx-sample channels (or alone when
        no_samples). Returns (sigmoid(llrs), llrs) like forward()."""
        def to_llr(p):
            p = p.clamp(_PROB_EPS, 1.0 - _PROB_EPS)
            return torch.log(p) - torch.log1p(-p)

        if self.arch == 'esllrs':
            llr_own = to_llr(rx_prob[:, self.own_slice, :, :])                     # (B, N, R, 1)
            w = self.base_scale.view(1, self.num_bits, -1, 1)
            llrs = w * llr_own
        else:  # esllrsy
            if conf.no_probs:
                x = rx_prob
            else:
                x = torch.cat((rx_prob[:, :self.n_rx_ch, :, :], to_llr(rx_prob[:, self.n_rx_ch:, :, :])), dim=1)
            x = x * self.base_scale.view(1, x.shape[1], -1, 1)
            llrs = self.head_1x1(x)
        return torch.sigmoid(llrs), llrs

    def _apply_complex_scale(self, rx_prob):
        """complex_scale: (w_re + j*w_im) * (I + jQ) per rx antenna and RE. rx_prob: (B, C_in, num_res, 1), whose
        first 2*n_ants channels are the rx samples, interleaved I, Q per antenna. The channels after them
        (prior probabilities) get the ordinary real element-wise scale."""
        n_rx = 2 * conf.n_ants
        w = self.scale.view(1, rx_prob.shape[1], rx_prob.shape[2], 1)
        i, q = rx_prob[:, 0:n_rx:2], rx_prob[:, 1:n_rx:2]
        w_re, w_im = w[:, 0:n_rx:2], w[:, 1:n_rx:2]
        rx_out = torch.stack((w_re * i - w_im * q, w_im * i + w_re * q), dim=2).flatten(1, 2)
        return torch.cat((rx_out, rx_prob[:, n_rx:] * w[:, n_rx:]), dim=1)

    def set_stage(self, stage: str):
        assert stage in ["base", "film", "scale_only"]
        self.stage = stage

        # backbone params: convs + scale
        backbone_params = []
        for m in [self.fc1, self.fc2, self.fc3]:
            backbone_params += list(m.parameters())
        if self.scale is not None:
            backbone_params.append(self.scale)

        # FiLM params
        film_params = []
        if self.film1 is not None:
            film_params += list(self.film1.parameters())
        if self.film2 is not None:
            film_params += list(self.film2.parameters())

        if stage == "base":
            # train backbone, freeze FiLM
            for p in backbone_params:
                p.requires_grad = True
            for p in film_params:
                p.requires_grad = False

        elif stage == "film":
            # freeze backbone, train FiLM
            for p in backbone_params:
                p.requires_grad = False
            for p in film_params:
                p.requires_grad = True

        elif stage == "scale_only":
            # freeze CNN (fc1, fc2, fc3), train only scale
            for m in [self.fc1, self.fc2, self.fc3]:
                for p in m.parameters():
                    p.requires_grad = False
            if self.scale is not None:
                self.scale.requires_grad = True
            for p in film_params:
                p.requires_grad = False

        # Re-apply any active load-freeze restriction on top - otherwise a transfer-learning
        # freeze set via set_load_freeze (e.g. 'scale' or 'last_conv') would get silently
        # undone the next time training runs and set_stage() re-enables everything.
        # (FiLM is deliberately left alone here so the separate stage="film" pass still works.)
        if self._load_freeze_mode == "scale" and self.scale is not None:
            self.scale.requires_grad = False
        elif self._load_freeze_mode == "last_conv":
            for p in self.fc3.parameters():
                p.requires_grad = False
        elif self._load_freeze_mode == "first_conv":
            for p in self.fc1.parameters():
                p.requires_grad = False
        elif self._load_freeze_mode in ("second_conv", "escnn_two_layers"):
            for p in self.fc2.parameters():
                p.requires_grad = False
        elif self._load_freeze_mode == "scale_only":
            for m in [self.fc1, self.fc2, self.fc3]:
                for p in m.parameters():
                    p.requires_grad = False
        elif self._load_freeze_mode == "last_conv_only":
            for m in [self.fc1, self.fc2]:
                for p in m.parameters():
                    p.requires_grad = False
            if self.scale is not None:
                self.scale.requires_grad = False
        elif self._load_freeze_mode == "first_conv_only":
            for m in [self.fc2, self.fc3]:
                for p in m.parameters():
                    p.requires_grad = False
            if self.scale is not None:
                self.scale.requires_grad = False
        elif self._load_freeze_mode == "first_conv_and_scale_only":
            for m in [self.fc2, self.fc3]:
                for p in m.parameters():
                    p.requires_grad = False
            # fc1 and scale stay trainable (set_stage('base') already enabled them)
        elif self._load_freeze_mode == "all":
            for p in self.parameters():
                p.requires_grad = False

    def set_load_freeze(self, mode: str):
        """
        Controls which parameters stay trainable. Applied both at construction (from
        conf.escnn_load_freeze, so it works even without loading weights) and again
        after loading saved weights for transfer learning.

        For scale / fc2: sets bypass flags so they are skipped entirely in forward()
        rather than contributing a frozen random transformation.
        For fc1 / fc3: freezes parameters (random init when called at construction,
        loaded weights when called after loading).

          'none'               - train everything
          'scale'              - bypass scale
          'first_conv'         - freeze fc1
          'second_conv'        - bypass fc2
          'escnn_two_layers'   - 2-layer ESCNN: fc2 always bypassed, also after loading weights (which must
                                 come from a 2-layer checkpoint, _frz=2l in its name); scale, fc1, fc3 train
          'last_conv'          - freeze fc3
          'scale_only'         - bypass scale+fc2, freeze fc1+fc3
          'last_conv_only'     - bypass scale+fc2, freeze fc1  (only fc3 trains)
          'first_conv_only'    - bypass scale+fc2, freeze fc3  (only fc1 trains)
          'first_conv_and_scale_only' - bypass fc2, freeze fc3  (fc1 and scale train)
          'all'                - bypass scale+fc2, freeze fc1+fc3
        """
        assert mode in ["none", "scale", "first_conv", "second_conv", "escnn_two_layers", "last_conv",
                         "scale_only", "last_conv_only", "first_conv_only",
                         "first_conv_and_scale_only", "all"]
        self._load_freeze_mode = mode
        for p in self.fc1.parameters():
            p.requires_grad = mode not in ("all", "scale_only", "last_conv_only", "first_conv")
        for p in self.fc2.parameters():
            p.requires_grad = mode not in ("all", "scale_only", "last_conv_only", "second_conv", "escnn_two_layers", "first_conv_only", "first_conv_and_scale_only")
        for p in self.fc3.parameters():
            p.requires_grad = mode not in ("all", "last_conv", "scale_only", "first_conv_only", "first_conv_and_scale_only")
        if self.scale is not None:
            self.scale.requires_grad = mode not in ("all", "scale", "last_conv_only", "first_conv_only")
        for film in (self.film1, self.film2):
            if film is not None:
                for p in film.parameters():
                    p.requires_grad = (mode == "none")

    def forward(self, rx_prob):
        """
        rx_prob: (B, C_in, H, W)
        cond_vec:   (B, cond_dim), required if FiLM is enabled
        Returns:
            soft_estimation, llrs   (same as original code)
        """
        if self.arch != 'conv':
            return self._forward_baseline(rx_prob)
        if conf.use_film:
            # FiLM conditioning expects the first 2*n_ants channels to be samples
            # (rx). In no_samples mode the input has no samples, so FiLM is not
            # well-defined here.
            if getattr(conf, 'no_samples', False):
                raise ValueError("ESCNNDetector: use_film is incompatible with no_samples mode")
            cond_slice = rx_prob[:, 0:2*conf.n_ants, :, :]
            cond_pooled = F.adaptive_avg_pool2d(cond_slice, 1)
            cond_vec = cond_pooled.squeeze(-1).squeeze(-1)  # Shape: (B, 16)
        else:
            cond_vec = None
        # ---------- original scaling logic ---------------
        if self.complex_scale and not self._bypass_scale:
            out1 = self.fc1(self._apply_complex_scale(rx_prob))
        elif conf.scale_input and not self._bypass_scale:
            rx = rx_prob
            # (B, C, H) -> flatten C*H
            rx_flattened = rx.reshape(rx.shape[0], rx.shape[1] * rx.shape[2], 1).squeeze(-1)
            rx_out_flattened = rx_flattened * self.scale
            rx_out = rx_out_flattened.unsqueeze(-1).reshape_as(rx)
            out1 = self.fc1(rx_out)
        else:
            out1 = self.fc1(rx_prob)

        # FiLM after first conv
        if conf.use_film and self.stage == "film":
            out1 = self.film1(out1, cond_vec)

        out1 = self.activation1(out1)
        if self.dropout1 is not None:
            out1 = self.dropout1(out1)

        # Second conv + activation (bypassed when fc2 is init-frozen)
        if not self._bypass_fc2:
            out2 = self.fc2(out1)
            if conf.use_film and self.stage == "film":
                out2 = self.film2(out2, cond_vec)
            out2 = self.activation2(out2)
            if self.dropout2 is not None:
                out2 = self.dropout2(out2)
        else:
            out2 = out1

        # Final conv head (LLRs) + sigmoid
        llrs = self.fc3(out2)
        soft_estimation = self.activation3(llrs)

        # IMPORTANT: keep same return signature as original
        return soft_estimation, llrs
