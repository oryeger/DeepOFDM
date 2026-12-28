import math
from datetime import datetime
from typing import List

import torch
from torch import nn
from torch.func import functional_call
from torch.utils.data import DataLoader, TensorDataset

from python_code import DEVICE, conf
from python_code.channel.modulator import BPSKModulator
from python_code.coding.ekf_tracker import EkfParamTracker
from python_code.detectors.deepsic.deepsic_detector import DeepSICDetector
from python_code.detectors.escnn.escnn_trainer import _ekfdbg_line
from python_code.detectors.trainer import Trainer
from python_code.utils.constants import HALF, TRAIN_PERCENTAGE
from python_code.utils.probs_utils import prob_to_BPSK_symbol
from python_code.utils.constants import SHOW_ALL_ITERATIONS
from python_code.utils.probs_utils import ensure_tensor_iterable
import numpy as np

Softmax = torch.nn.Softmax(dim=1)

class DeepSICTrainer(Trainer):

    def __init__(self, num_bits: int, n_users: int, n_ants: int):
        super().__init__(num_bits, n_users, n_ants)

    def __str__(self):
        return 'DeepSIC'

    def _initialize_detector(self, num_bits, n_users, n_ants):
        self.detector = [[[DeepSICDetector(num_bits, n_users).to(DEVICE) for _ in range(conf.iterations )] for _ in range(n_users)] for _ in
                         range(conf.num_res)]  # 2D list for Storing the DeepSIC Networks

    def _train_model(self, single_model: nn.Module, tx: torch.Tensor, rx: torch.Tensor, num_bits:int, epochs: int, network_id: str = "") -> list[float]:
        """
        Trains a DeepSIC Network and returns the total training loss.
        """
        single_model = single_model.to(DEVICE)
        self._deep_learning_setup(single_model)
        y_total = self._preprocess(rx)
        train_loss_vect = []
        val_loss_vect = []

        # Reshape tx to match the expected format
        if num_bits <= 1:
            tx_reshaped = tx
        else:
            tx_reshaped = tx.reshape(int(tx.numel() // num_bits), num_bits)

        # Split into train and validation sets
        split_pct = 50 if getattr(conf, 'escnn_use_primary_val_only', False) else TRAIN_PERCENTAGE
        train_samples = int(y_total.shape[0] * split_pct / 100)
        rx_train = y_total[:train_samples]
        rx_val = y_total[train_samples:]
        tx_train = tx_reshaped[:train_samples]
        tx_val = tx_reshaped[train_samples:]

        # Create DataLoader for mini-batch training
        # batch_size <= 0 means full-batch (no mini-batching)
        batch_size = conf.batch_size if hasattr(conf, 'batch_size') else 32
        if batch_size <= 0:
            batch_size = len(rx_train)  # Full batch
        shuffle = conf.shuffle if hasattr(conf, 'shuffle') else True
        train_dataset = TensorDataset(rx_train, tx_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)

        es_patience = int(getattr(conf, 'early_stopping_patience', -1))
        es_enabled = es_patience > 0
        best_val_loss = float('inf')
        epochs_since_best = 0
        best_state = None

        log_every = int(getattr(conf, 'log_train_every_epochs', 0))
        log_enabled = log_every > 0
        tag = f"[DeepSIC {network_id}]" if network_id else "[DeepSIC]"
        if log_enabled:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {tag} training start (train={len(rx_train)} val={len(rx_val)} epochs={epochs})", flush=True)

        stopped_early = False
        last_epoch = epochs
        for epoch in range(epochs):
            epoch_loss = 0.0
            num_batches = 0

            # Mini-batch training
            for batch_rx, batch_tx in train_loader:
                batch_rx = batch_rx.to(DEVICE)
                batch_tx = batch_tx.to(DEVICE)

                soft_estimation, llrs = single_model(batch_rx)

                loss = self._calculate_loss(llrs, batch_tx)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            avg_train_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            train_loss_vect.append(avg_train_loss)

            # Calculate validation loss
            with torch.no_grad():
                rx_val_device = rx_val.to(DEVICE)
                _, llrs_val = single_model(rx_val_device)
                val_loss = self._calculate_loss(llrs_val, tx_val.to(DEVICE))
                val_loss_vect.append(val_loss.item())

            if es_enabled:
                cur_val = val_loss.item()
                if cur_val < best_val_loss:
                    best_val_loss = cur_val
                    epochs_since_best = 0
                    best_state = {k: v.detach().clone() for k, v in single_model.state_dict().items()}
                else:
                    epochs_since_best += 1
                    if epochs_since_best > es_patience:
                        stopped_early = True
                        last_epoch = epoch + 1
                        if log_enabled:
                            msg = f"[{datetime.now().strftime('%H:%M:%S')}] {tag} epoch {epoch+1}/{epochs} train={avg_train_loss:.4f} val={val_loss.item():.4f} best_val={best_val_loss:.4f}"
                            print(msg, flush=True)
                        break

            if log_enabled and (epoch + 1) % log_every == 0:
                msg = f"[{datetime.now().strftime('%H:%M:%S')}] {tag} epoch {epoch+1}/{epochs} train={avg_train_loss:.4f} val={val_loss.item():.4f}"
                if es_enabled:
                    msg += f" best_val={best_val_loss:.4f}"
                print(msg, flush=True)

        if not stopped_early:
            last_epoch = epochs

        if es_enabled and best_state is not None:
            single_model.load_state_dict(best_state)

        if log_enabled:
            reason = "early stop" if stopped_early else "completed"
            final_val = best_val_loss if es_enabled else (val_loss_vect[-1] if val_loss_vect else float('nan'))
            print(f"[{datetime.now().strftime('%H:%M:%S')}] {tag} done @ epoch {last_epoch} ({reason}) val={final_val:.4f}", flush=True)

        return train_loss_vect, val_loss_vect

    def _train_models(self, model: List[List[List[DeepSICDetector]]], i: int, tx_all: List[torch.Tensor],
                      rx_all: List[torch.Tensor], num_bits: int, n_users: int, epochs: int):
        """Returns (train_loss_vect_users, val_loss_vect_users): one loss-per-epoch
        list per UE. DeepSIC trains a separate network per (RE, UE) pair; each UE's
        curve is taken from the last RE trained (the same single-RE representative
        the previous code used, just kept for every UE instead of only UE 0)."""
        train_loss_vect_users = [None] * n_users
        val_loss_vect_users = [None] * n_users
        for re in range(conf.num_res):
            for user in range(n_users):
                net_id = f"u={user} re={re} it={i}"
                train_loss_vect , val_loss_vect = self._train_model(model[re][user][i], tx_all[user][:,re], rx_all[user][:,:,re].to(DEVICE), num_bits, epochs, network_id=net_id)
                train_loss_vect_users[user] = train_loss_vect
                val_loss_vect_users[user] = val_loss_vect
        return train_loss_vect_users , val_loss_vect_users




    def _online_training(self, tx: torch.Tensor, rx_real: torch.Tensor, num_bits: int, n_users: int, iterations: int, epochs: int, first_half_flag: bool, probs_in: torch.Tensor):
        """
        Main training function for DeepSIC trainer. Initializes the probabilities, then propagates them through the
        network, training sequentially each network and not by end-to-end manner (each one individually).
        """

        initial_probs = self._initialize_probs(tx, num_bits, n_users)
        tx_all, rx_all = self._prepare_data_for_training(tx, rx_real, initial_probs, n_users, num_bits)
        # Training the DeepSIC network for each user for iteration=1
        train_loss_vect , val_loss_vect = self._train_models(self.detector, 0, tx_all, rx_all, num_bits, n_users, epochs)
        # Initializing the probabilities
        probs_vec = self._initialize_probs_for_training(tx, num_bits, n_users)
        # Training the DeepSIC for each user-symbol/iteration
        for i in range(1, iterations):
            # Generating soft symbols for training purposes
            probs_vec, llrs_mat = self._calculate_posteriors(self.detector, i, probs_vec, rx_real.to(device=DEVICE), num_bits, n_users)
            # Obtaining the DeepSIC networks for each user-symbol and the i-th iteration
            tx_all, rx_all = self._prepare_data_for_training(tx, rx_real.to(device=DEVICE), probs_vec, n_users , num_bits)
            # Training the DeepSIC networks for the iteration>1
            train_loss_cur , val_loss_cur =  self._train_models(self.detector, i, tx_all, rx_all, num_bits , n_users , epochs)
            if SHOW_ALL_ITERATIONS:
                for user in range(n_users):
                    train_loss_vect[user] = train_loss_vect[user] + train_loss_cur[user]
                    val_loss_vect[user] = val_loss_vect[user] + val_loss_cur[user]
        return train_loss_vect , val_loss_vect

    def _calculate_loss(self, est: torch.Tensor, tx: torch.IntTensor) -> torch.Tensor:
        """
        Cross Entropy loss - distribution over states versus the gt state label
        """
        if tx.dim() == 1:
            tx_rs = tx.unsqueeze(1)
        else:
            tx_rs = tx

        return self.criterion(input=est, target=tx_rs)

    @staticmethod
    def _preprocess(rx: torch.Tensor) -> torch.Tensor:
        return rx.float()

    def _forward(self, rx: torch.Tensor, num_bits: int, n_users: int, iterations: int, probs_in: torch.Tensor) -> tuple[List, List]:
        # detect and decode
        detected_word_list = [None] * iterations
        llrs_mat_list = [None] * iterations
        probs_vec = self._initialize_probs_for_infer(rx, num_bits, n_users)
        for i in range(iterations):
            probs_vec, llrs_mat_list[i] = self._calculate_posteriors(self.detector, i + 1, probs_vec, rx.to(device=DEVICE), num_bits , n_users)
            detected_word_list[i] = self._compute_output(probs_vec)
        return detected_word_list, llrs_mat_list


    def _compute_output(self, probs_vec):
        symbols_word = prob_to_BPSK_symbol(probs_vec.float())
        detected_word = BPSKModulator.demodulate(symbols_word)
        return detected_word

    def _prepare_data_for_training(self, tx: torch.Tensor, rx: torch.Tensor, probs_vec: torch.Tensor, n_users: int, num_bits: int) -> [
        torch.Tensor, torch.Tensor]:
        """
        Generates the data for each user
        """
        tx_all = []
        rx_all = []
        for k in range(n_users):
            if num_bits <= 1:
                idx = [user_i for user_i in range(n_users) if user_i != k]
            else:
                max_value = probs_vec.shape[1]
                all_values = list(range(max_value))
                idx = all_values

            if not(conf.no_probs):
                current_y_train = torch.cat((rx, probs_vec[:, idx]), dim=1)
            else:
                current_y_train = rx
            tx_all.append(tx[:, k])
            rx_all.append(current_y_train)
        return tx_all, rx_all

    def _initialize_probs_for_training(self, tx, num_bits, n_users):
        num_rows = int(tx.shape[0]//num_bits)
        num_cols = num_bits * n_users
        return HALF * torch.ones(num_rows,num_cols, conf.num_res).to(DEVICE)

    def _initialize_probs(self, tx, num_bits, n_users):
        num_rows = int(tx.shape[0]//num_bits)
        num_cols = num_bits * n_users
        rnd_init = torch.from_numpy(np.random.choice([0, 1], size=(num_rows,num_cols,conf.num_res)))
        return rnd_init

    def _calculate_posteriors(self, model: List[List[List[nn.Module]]], i: int, probs_vec: torch.Tensor,
                              rx: torch.Tensor, num_bits: int, n_users: int) -> torch.Tensor:
        """
        Propagates the probabilities through the learnt networks.
        """
        next_probs_vec = probs_vec.clone()
        llrs_out = torch.zeros_like(next_probs_vec)
        for re in range(conf.num_res):
            for user in range(n_users):
                if num_bits <= 1:
                    idx = [user_i for user_i in range(n_users) if user_i != user]
                    user_indexes = user
                    local_user_indexes = 0
                else:
                    max_value = probs_vec.shape[1]
                    all_values = list(range(max_value))

                    # Compute the excluded range for the current `i`
                    exclude_start = user*num_bits
                    exclude_end = (user+1)*num_bits
                    idx = np.setdiff1d(all_values, range(exclude_start,exclude_end))
                    user_indexes = np.setdiff1d(all_values, idx)
                    idx = all_values
                    local_user_indexes = range(0, num_bits)


                if not(conf.no_probs):
                    input = torch.cat((rx[:,:,re], probs_vec[:,idx,re]), dim=1)
                else:
                    input = rx[:, :, re]
                preprocessed_input = self._preprocess(input)
                with torch.no_grad():
                    output, llrs = model[re][user][i - 1](preprocessed_input)
                next_probs_vec[:, user_indexes,re] = output[:, local_user_indexes]
                llrs_out[:, user_indexes,re] = llrs
        return next_probs_vec, llrs_out

    def _initialize_probs_for_infer(self, rx: torch.Tensor, num_bits: int, n_users: int):
        return HALF * torch.ones(rx.shape[0], n_users*num_bits, conf.num_res).to(DEVICE).float()

    def state_dict_for_save(self) -> dict:
        """Nested {re: {user: {iter: state_dict}}} snapshot of every DeepSIC network, for
        merging into ESCNNTrainer.save_weights' combined checkpoint (see ESCNNTrainer.save_weights'
        extra_state)."""
        return {re: {user: {i: net.state_dict() for i, net in enumerate(nets)} for user, nets in enumerate(users)}
                for re, users in enumerate(self.detector)}

    def load_state_dict_from(self, state: dict):
        """Load weights previously produced by state_dict_for_save into the current
        (re, user, iteration) networks."""
        for re, users in enumerate(self.detector):
            for user, nets in enumerate(users):
                for i, net in enumerate(nets):
                    net.load_state_dict(state[re][user][i])

    def freeze(self):
        """Freeze every DeepSIC network's parameters and switch it to eval mode - used when
        DeepSIC provides a fixed, pretrained augmentation source (ekf.py) rather than being
        trained online."""
        for users in self.detector:
            for nets in users:
                for net in nets:
                    for p in net.parameters():
                        p.requires_grad_(False)
                    net.eval()

    def unfreeze_for_tracking(self):
        """Undo freeze()'s requires_grad=False (networks stay in eval mode) - ekf.py's ONLY_DEEPSIC
        mode tracks every DeepSIC weight with an EkfParamTracker, which tracks exactly the
        parameters that have requires_grad=True."""
        for users in self.detector:
            for nets in users:
                for net in nets:
                    for p in net.parameters():
                        p.requires_grad_(True)

    def _get_ekf_trackers(self):
        """DeepSIC counterpart of ESCNNTrainer._get_ekf_trackers: one EkfParamTracker per
        (RE, user, iteration) network, built once and kept across groups, with the same
        escnn_ekf_* settings. theta_pretrained (the ar1 anchor) is the loaded checkpoint."""
        if not hasattr(self, '_ekf_trackers'):
            dynamics = getattr(conf, 'escnn_ekf_dynamics', 'ar1')
            alpha = getattr(conf, 'escnn_ekf_alpha', 0.99)
            sigma_p0 = getattr(conf, 'escnn_ekf_sigma_p0', 0.1)
            sigma_q = getattr(conf, 'escnn_ekf_sigma_q', 0.01)
            r_floor = getattr(conf, 'escnn_ekf_r_floor', 0.4)
            r_scale = getattr(conf, 'escnn_ekf_r_scale', 1.0)
            chunk_size = getattr(conf, 'escnn_ekf_jacobian_chunk_size', 16)
            self._ekf_trackers = [[[EkfParamTracker(net, dynamics, alpha, sigma_p0, sigma_q, r_floor, r_scale, chunk_size)
                                    for net in nets] for nets in users] for users in self.detector]
        return self._ekf_trackers

    def ekf_predict_only(self):
        """DeepSIC counterpart of ESCNNTrainer.ekf_predict_only (ekf.py's 'ekfis'): one predict() per
        (RE, user, iteration) tracker at the start of a group, written into the networks, so the group is
        detected with the prior theta_{t|t-1}. The update that follows uses do_predict=False."""
        for users in self._get_ekf_trackers():
            for nets in users:
                for tracker in nets:
                    tracker.predict()
                    tracker._write_back()

    def ekf_predict_update_supervised(self, rx_real: torch.Tensor, tx: torch.Tensor, num_bits: int, n_users: int,
                                      iterations: int, payload_symbols_per_slot: int,
                                      do_predict: bool = True) -> dict:
        """ekf.py's ONLY_DEEPSIC 'ekfit': track every DeepSIC weight with the same Kalman filter
        ESCNN's 'ekfit' uses - ESCNNTrainer.ekf_predict_update_supervised with ekfi_step=0 (R0):
        per network, one EkfParamTracker.predict() per call (= per group), then one
        EkfParamTracker.update() per slot. The measurement stacks all of that slot's bits,
        (2b-1)*tanh(L/2) with target 1, and R = r_scale * diag(max(1 - h^2, r_floor)).

        What differs from ESCNN is only the receiver: a separate network (and filter) per RE, so a
        slot gives payload_symbols_per_slot * num_bits rows per filter, and conf.iterations SIC
        iterations. As in ESCNN's version, an iteration's networks are updated on the whole region
        first, then their outputs with the updated weights are the next iteration's soft inputs
        (0.5 at iteration 0, users in parallel - as in _calculate_posteriors).

        do_predict=False skips the predict - for 'ekfis', where ekf_predict_only already ran it before
        the group was scored, so no extra Q / ar1 pull is applied.

        rx_real: (num_symbols, 2*n_ants, num_res), the same layout _forward takes.
        tx: (num_symbols*num_bits, n_users, num_res) bits (row = symbol*num_bits + bit), llr > 0 <=> bit 1."""
        trackers = self._get_ekf_trackers()
        rx = rx_real.to(DEVICE)
        num_symbols, _, num_res = rx.shape
        num_slots = num_symbols // payload_symbols_per_slot
        # +-1 per bit, (symbols, num_bits, n_users, num_res)
        sign = (2.0 * tx.reshape(num_symbols, num_bits, n_users, num_res) - 1.0).to(DEVICE, dtype=torch.float32)
        log_stats = getattr(conf, 'log_train_every_epochs', 0) > 0
        n_probs = n_users * num_bits

        dth, agree = [], []
        for re in range(num_res):
            probs = HALF * torch.ones(num_symbols, n_probs, device=DEVICE)
            for i in range(iterations):
                next_probs = probs.clone()
                for user in range(n_users):
                    net = self.detector[re][user][i]
                    # Same network input as _calculate_posteriors.
                    if conf.no_probs:
                        x = rx[:, :, re]
                    elif num_bits <= 1:
                        x = torch.cat((rx[:, :, re], probs[:, [u for u in range(n_users) if u != user]]), dim=1)
                    else:
                        x = torch.cat((rx[:, :, re], probs), dim=1)
                    x = self._preprocess(x)

                    tracker = trackers[re][user][i]
                    if do_predict:
                        tracker.predict()
                    for s in range(num_slots):
                        sl = slice(s * payload_symbols_per_slot, (s + 1) * payload_symbols_per_slot)

                        def measurement_fn(param_dict, _net=net, _x=x[sl], _sign=sign[sl, :, user, re]):
                            _, llrs = functional_call(_net, param_dict, (_x,))
                            return _sign.reshape(-1) * torch.tanh(0.5 * llrs.reshape(-1))

                        stats = tracker.update(measurement_fn)
                        dth.append(stats['dtheta_rms'])
                        agree.append(stats['mean_p'])
                        if log_stats:
                            print(f"[ekfi] user={user} it={i} calib slot={s + 1}/{num_slots} "
                                  f"bits={stats['num_checks']} frac_correct={stats['mean_hard_sat']:.3f} "
                                  f"mean_agree={stats['mean_p']:.3f} dtheta_rms={stats['dtheta_rms']:.3e} "
                                  f"re={re} src=TRUE", flush=True)
                            print(_ekfdbg_line(stats, f"user={user} it={i} calib slot={s + 1}/{num_slots} re={re}"),
                                  flush=True)
                    with torch.no_grad():
                        out, _ = net(x)
                    next_probs[:, user * num_bits:(user + 1) * num_bits] = out
                probs = next_probs
        n = max(len(dth), 1)
        return {'num_updates': len(dth), 'mean_dtheta_rms': sum(dth) / n, 'mean_agree': sum(agree) / n}

    def _get_aura_trackers(self, gamma: float, init_cov: float):
        """One full-weight EkfParamTracker per (RE, user, iteration) network, state in float64,
        built once and kept across groups. AURA's OU model maps onto the tracker's 'ar1' dynamics:
        alpha = gamma, P_0 = init_cov * I (sigma_p0 = sqrt(init_cov)), process noise
        (1 - gamma^2) * init_cov * I - see EkfParamTracker.aura_update. The OU anchor
        (theta_pretrained) is the loaded checkpoint (AURA anchors to the block's initial weights)."""
        if not hasattr(self, '_aura_trackers'):
            sigma_p0 = math.sqrt(init_cov)
            sigma_q = math.sqrt(max(1.0 - gamma ** 2, 0.0) * init_cov)
            self._aura_trackers = [[[EkfParamTracker(net, dynamics='ar1', alpha=gamma, sigma_p0=sigma_p0,
                                                     sigma_q=sigma_q, jacobian_chunk_size=None,
                                                     state_dtype=torch.float64)
                                     for net in nets] for nets in users] for users in self.detector]
        return self._aura_trackers

    def ekf_aura_update(self, rx_real: torch.Tensor, tx: torch.Tensor, num_bits: int, n_users: int,
                        iterations: int, gamma: float = 0.999, init_cov: float = 0.1, obs_cov: float = 0.01,
                        lin_at_predicted: bool = False) -> dict:
        """ekf.py's ONLY_DEEPSIC 'aura': track every DeepSIC weight with AURA's full-weight
        (no latent) EKF baseline - Gerson et al., AURA-Receiver repo: DeepSIC.online_training /
        train_batch (src/Detector/DeepSIC_Det.py) with BONG.Update_BONG_lin_full_OU.

        One sample = one received vector = one OFDM symbol at one RE (AURA is narrowband). For every
        sample, in order, every network of that RE gets one aura_update, iteration by iteration and
        user by user, and its output computed with the just-updated weights becomes the soft input
        of the next iteration (AURA writes block.forward(inputs) into next_input after each update).
        Iteration 0 sees 0.5 for every soft input, as in AURA and in _calculate_posteriors.

        Measurement (AURA's prepare_single_batch + DeepSIC_Block_No_proj.forward): per bit b of the
        block's user, the pair [1 - p, p], p = sigmoid(LLR) = P(bit = 1), against the one-hot label
        [1 - b, b], with R = obs_cov * I (AURA: obs_cov_scale). Bit order within the block's output
        is the same as the label order, so the vector is [1-p_0, p_0, 1-p_1, p_1, ...].

        Differences from AURA that remain by design: the DeepSIC architecture (ours: one LLR per bit,
        hidden width 64*num_bits, one soft input per bit; AURA: 2 logits per bit with a pairwise
        softmax, fc1 width 32, 2 soft inputs per bit), the starting point and OU anchor (ours: the
        pretrained checkpoint; AURA: random initial weights plus sync frames), and the soft-input
        update order for n_users > 1 and iterations > 1 (ours: Jacobi, as _calculate_posteriors;
        AURA: next_input aliases inputs after the first layer, so later users of a layer see the
        earlier users' new outputs).

        rx_real: (num_symbols, 2*n_ants, num_res), the same layout _forward takes.
        tx: (num_symbols*num_bits, n_users, num_res) bits (row = symbol*num_bits + bit), ekf.py's
        tx_bits layout; llr > 0 <=> bit 1."""
        trackers = self._get_aura_trackers(gamma, init_cov)
        rx = rx_real.to(DEVICE).float()
        num_symbols, _, num_res = rx.shape
        bits = torch.as_tensor(tx).reshape(num_symbols, num_bits, n_users, num_res).to(DEVICE, torch.float64)
        R = obs_cov * torch.eye(2 * num_bits, dtype=torch.float64, device=DEVICE)
        n_probs = n_users * num_bits
        # Soft-input and output index sets, exactly as _calculate_posteriors builds them.
        in_idx, out_idx = [], []
        for user in range(n_users):
            if num_bits <= 1:
                in_idx.append([u for u in range(n_users) if u != user])
                out_idx.append([user])
            else:
                in_idx.append(list(range(n_probs)))
                out_idx.append(list(range(user * num_bits, (user + 1) * num_bits)))

        dth, innov = [], []
        for re in range(num_res):
            for s in range(num_symbols):
                probs = torch.full((n_probs,), HALF, dtype=torch.float32, device=DEVICE)
                for i in range(iterations):
                    next_probs = probs.clone()
                    for user in range(n_users):
                        net = self.detector[re][user][i]
                        if conf.no_probs:
                            x = rx[s, :, re].unsqueeze(0)
                        else:
                            x = torch.cat((rx[s, :, re], probs[in_idx[user]])).unsqueeze(0)
                        x64 = x.double()
                        b = bits[s, :, user, re]
                        y = torch.stack((1.0 - b, b), dim=-1).reshape(-1)

                        def measurement_fn(param_dict, _net=net, _x=x64):
                            _, llrs = functional_call(_net, param_dict, (_x,))
                            p1 = torch.sigmoid(llrs.reshape(-1))
                            return torch.stack((1.0 - p1, p1), dim=-1).reshape(-1)

                        st = trackers[re][user][i].aura_update(measurement_fn, y, R, lin_at_predicted)
                        dth.append(st['dtheta_rms'])
                        innov.append(st['innov_rms'])
                        with torch.no_grad():
                            out, _ = net(self._preprocess(x))
                        next_probs[out_idx[user]] = out.reshape(-1)[:len(out_idx[user])]
                    probs = next_probs
        n = max(len(dth), 1)
        return {'num_updates': len(dth), 'mean_dtheta_rms': sum(dth) / n, 'mean_innov_rms': sum(innov) / n}
