from datetime import datetime
from typing import List

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from python_code import DEVICE, conf
from python_code.channel.modulator import BPSKModulator
from python_code.detectors.deepsic.deepsic_detector import DeepSICDetector
from python_code.detectors.trainer import Trainer
from python_code.utils.constants import HALF, TRAIN_PERCENTAGE
from python_code.utils.probs_utils import prob_to_BPSK_symbol
from python_code.utils.constants import SHOW_ALL_ITERATIONS
from python_code.utils.probs_utils import ensure_tensor_iterable
from python_code.utils.parallel import (num_workers, run_tasks, task_seed_base, seeded,
                                        state_to_numpy, load_numpy_state)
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
        # Pooled path (utils/parallel.py): every (RE, UE) network is independent within
        # iteration i, so with >=2 workers they train in parallel. Loss curves kept per UE from
        # the last RE, as in the serial loop below.
        n_workers = num_workers()
        if n_workers >= 2:
            units = [(re, user) for re in range(conf.num_res) for user in range(n_users)]
            seed_base = task_seed_base()

            def _make_task(re, user):
                def _task():
                    tl, vl = self._train_model(model[re][user][i], tx_all[user][:, re], rx_all[user][:, :, re].to(DEVICE), num_bits, epochs,
                                               network_id=f"u={user} re={re} it={i}")
                    return state_to_numpy(model[re][user][i]), tl, vl
                return seeded(_task, seed_base + re * n_users + user)

            results = run_tasks([_make_task(re, user) for re, user in units], n_workers)
            for (re, user), (state, tl, vl) in zip(units, results):
                load_numpy_state(model[re][user][i], state)
                train_loss_vect_users[user] = tl
                val_loss_vect_users[user] = vl
            return train_loss_vect_users, val_loss_vect_users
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
