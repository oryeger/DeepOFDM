from datetime import datetime
from typing import List

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from python_code import DEVICE, conf
from python_code.channel.modulator import BPSKModulator
from python_code.detectors.deeprx.deeprx_detector import DeepRxDetector
from python_code.detectors.trainer import Trainer
from python_code.utils.constants import TRAIN_PERCENTAGE, NUM_SYMB_PER_SLOT
from python_code.utils.probs_utils import prob_to_BPSK_symbol
from python_code.utils.parallel import (num_workers, run_tasks, task_seed_base, seeded,
                                        state_to_numpy, load_numpy_state)

Softmax = torch.nn.Softmax(dim=1)

class DeepRxTrainer(Trainer):

    def __init__(self, num_res: int, n_users: int, n_ants: int):
        super().__init__(num_res, n_users, n_ants)

    def __str__(self):
        return 'DeepRx'

    def _initialize_detector(self, num_bits, n_users, n_ants):
        self.detector = [DeepRxDetector(18,2,1, 64, num_bits, n_ants ).to(DEVICE) for _ in
                         range(n_users)]  # 2D list for Storing the DeepRx Networks


    def _train_model(self, single_model: nn.Module, tx: torch.Tensor, rx: torch.Tensor, num_bits: int, epochs: int, first_half_flag: bool, network_id: str = "") -> list[float]:
        """
        Trains a DeepRx Network and returns the total training loss.
        """
        single_model = single_model.to(DEVICE)
        self._deep_learning_setup(single_model)
        train_loss_vect = []
        val_loss_vect = []

        # Reshape tx to match the expected format
        tx_reshaped = tx.reshape(int(tx.shape[0] // num_bits), num_bits, tx.shape[1])

        # Split into train and validation sets
        split_pct = 50 if getattr(conf, 'escnn_use_primary_val_only', False) else TRAIN_PERCENTAGE
        train_samples = int(rx.shape[0] * split_pct / 100)
        rx_train = rx[:train_samples]
        rx_val = rx[train_samples:]
        tx_train = tx_reshaped[:train_samples]
        tx_val = tx_reshaped[train_samples:]

        # Create DataLoader for mini-batch training
        # batch_size <= 0 means full-batch (no mini-batching)

        if conf.deeprx_override:
            batch_size = -1 # Override configuration
        else:
            batch_size = conf.batch_size if hasattr(conf, 'batch_size') else 32
        if batch_size <= 0:
            batch_size = len(rx_train)  # Full batch
        if conf.deeprx_override:
            shuffle = False # Override configuration
        else:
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
        tag = f"[DeepRx {network_id}]" if network_id else "[DeepRx]"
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

                if first_half_flag:
                    llrs_cur = llrs[:, 0::2, :]
                    batch_tx_cur = batch_tx[:, 0::2, :]
                else:
                    llrs_cur = llrs
                    batch_tx_cur = batch_tx

                loss = self._calculate_loss(llrs_cur, batch_tx_cur)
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

    def _train_models(self, model: List[DeepRxDetector], tx_all: List[torch.Tensor],
                      rx_all: List[torch.Tensor], num_bits: int, n_users: int, epochs: int, first_half_flag: bool):
        """Returns (train_loss_vect_users, val_loss_vect_users): one loss-per-epoch
        list per UE (each UE has its own network, so its own loss history)."""
        train_loss_vect_users = [None] * n_users
        val_loss_vect_users = [None] * n_users
        # Pooled path (utils/parallel.py): the UEs' networks are independent, so with >=2
        # workers each UE trains in its own worker.
        n_workers = num_workers()
        if n_workers >= 2 and n_users >= 2:
            seed_base = task_seed_base()

            def _make_task(user):
                def _task():
                    tl, vl = self._train_model(model[user], tx_all[user], rx_all[user].to(DEVICE), num_bits, epochs, first_half_flag,
                                               network_id=f"u={user}")
                    return state_to_numpy(model[user]), tl, vl
                return seeded(_task, seed_base + user)

            results = run_tasks([_make_task(u) for u in range(n_users)], n_workers)
            for user, (state, tl, vl) in enumerate(results):
                load_numpy_state(model[user], state)
                train_loss_vect_users[user] = tl
                val_loss_vect_users[user] = vl
            return train_loss_vect_users, val_loss_vect_users
        for user in range(n_users):
            net_id = f"u={user}"
            train_loss_vect , val_loss_vect = self._train_model(model[user], tx_all[user], rx_all[user].to(DEVICE), num_bits,epochs, first_half_flag, network_id=net_id)
            train_loss_vect_users[user] = train_loss_vect
            val_loss_vect_users[user] = val_loss_vect
        return train_loss_vect_users , val_loss_vect_users




    def _online_training(self, tx: torch.Tensor, rx_real: torch.Tensor, num_bits: int, n_users: int, iterations: int, epochs: int, first_half_flag: bool, probs_in: torch.Tensor):
        """
        Main training function for DeepRx trainer.
        """

        tx_all, rx_all = self._prepare_data_for_training(tx, rx_real, n_users)
        train_loss_vect , val_loss_vect = self._train_models(self.detector, tx_all, rx_all, num_bits, n_users, epochs, first_half_flag)
        return train_loss_vect , val_loss_vect

    def _calculate_loss(self, est: torch.Tensor, tx: torch.IntTensor) -> torch.Tensor:
        """
        Cross Entropy loss - distribution over states versus the gt state label
        """
        est_rs = est.squeeze(-1)
        return self.criterion(input=est_rs, target=tx)

    @staticmethod
    def _preprocess(rx: torch.Tensor) -> torch.Tensor:
        return rx.float()

    def _forward(self, rx: torch.Tensor, num_bits: int, n_users: int, iterations: int, probs_in: torch.Tensor) -> torch.Tensor:
        # detect and decode
        rx_in = rx.to(device=DEVICE).unsqueeze(-1)
        probs_vec, llrs = self._calculate_posteriors(self.detector, rx_in, num_bits, n_users)

        return self._compute_output(probs_vec), llrs



    def _compute_output(self, probs_vec):
        symbols_word = prob_to_BPSK_symbol(probs_vec.float())
        detected_word = BPSKModulator.demodulate(symbols_word)
        return detected_word

    def _prepare_data_for_training(self, tx: torch.Tensor, rx: torch.Tensor, n_users: int) -> [
        torch.Tensor, torch.Tensor]:

        """
        Generates the data for each user
        """
        tx_all = []
        rx_all = []
        # No per-slot stacking here: pilot length need not be a multiple of NUM_SYMB_PER_SLOT
        for user in range(n_users):
            rx_all.append(rx.unsqueeze(-1))
            cur_tx = tx[:, user, :]
            tx_all.append(cur_tx)
        return tx_all, rx_all

    def _calculate_posteriors(self, model: List[List[List[nn.Module]]], rx: torch.Tensor, num_bits: int, n_users: int) -> torch.Tensor:
        """
        Propagates the probabilities through the learnt networks.
        """
        next_probs_vec = torch.zeros(rx.shape[0],num_bits*n_users,rx.shape[2],rx.shape[3]).to(DEVICE)
        llrs_mat = torch.zeros(next_probs_vec.shape).to(DEVICE)
        for user in range(n_users):
            model[user].eval()
            with torch.no_grad():
                output, llrs = model[user](rx)
            model[user].train()
            index_start = user*num_bits
            index_end = (user+1) * num_bits
            next_probs_vec[:, index_start:index_end,:,:] = output
            llrs_mat[:, index_start:index_end,:,:] = llrs
        return next_probs_vec, llrs_mat

    def state_dict_for_save(self) -> dict:
        """{user: state_dict} snapshot of every DeepRx network, for merging into
        ESCNNTrainer.save_weights' combined checkpoint (see ESCNNTrainer.save_weights'
        extra_state)."""
        return {user: net.state_dict() for user, net in enumerate(self.detector)}

    def load_state_dict_from(self, state: dict):
        """Load weights previously produced by state_dict_for_save into the current per-user
        networks."""
        for user, net in enumerate(self.detector):
            net.load_state_dict(state[user])

    def freeze(self):
        """Freeze every DeepRx network's parameters and switch it to eval mode - used when
        DeepRx provides a fixed, pretrained augmentation source (ekf.py) rather than being
        trained online."""
        for net in self.detector:
            for p in net.parameters():
                p.requires_grad_(False)
            net.eval()

