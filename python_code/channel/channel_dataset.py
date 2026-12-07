from typing import Tuple, List

import numpy as np
import torch
from torch.utils.data import Dataset

from python_code import DEVICE
from python_code.channel.mimo_channels.mimo_channel_dataset import MIMOChannel
from python_code import conf


class ChannelModelDataset(Dataset):
    """
    Dataset object for the channel. Used in training and evaluation.
    Returns (transmitted, received, channel_coefficients) batch.
    """

    def __init__(self, block_length: int, pilot_length: int, data_length: int, blocks_num: int, num_res: int,
                 clip_percentage_in_tx: int, cfo_and_iqmm_in_rx: bool, kernel_size: int, n_users: int):
        """
        Initialzes the relevant hyperparameters
        :param block_length: number of pilots + data bits
        :param pilot_length: number of pilot bits
        :param blocks_num: number of blocks in the transmission
        it is the block-fading channel used in Section V.B in the original paper.
        """
        self.blocks_num = blocks_num
        if block_length > 0:
            self.block_length = block_length
        else:
            self.block_length = pilot_length + data_length
        self.pilot_length = pilot_length
        self.data_length = data_length


        self.channel_type = MIMOChannel(self.block_length, pilot_length, data_length, clip_percentage_in_tx, cfo_and_iqmm_in_rx, n_users)
        self.num_res = num_res
        self.kernel_size = kernel_size

    def get_snr_data(self, noise_var: float, database: list, num_bits_pilot: int, num_bits_data: int, n_users: int, mod_data: int, ldpc_k: int, ldpc_n: int):
        if database is None:
            database = []
        pilot_data_ratio = num_bits_pilot / num_bits_data
        ofdm_sym_num = int(self.pilot_length / num_bits_pilot) + int(self.data_length / num_bits_data)
        tx_full = np.empty((self.blocks_num, self.block_length, self.channel_type.tx_length, self.num_res))
        h_full = np.empty((self.blocks_num, *self.channel_type._h_shape, self.num_res), dtype=np.complex128)
        rx_full = np.empty((self.blocks_num, ofdm_sym_num, self.channel_type.rx_length, self.num_res), dtype=np.complex128)
        rx_ce_full = np.empty((self.blocks_num, n_users, ofdm_sym_num, self.channel_type.rx_length, self.num_res), dtype=np.complex128)
        s_orig_full = np.empty((self.blocks_num, ofdm_sym_num, self.channel_type.tx_length, self.num_res), dtype=np.complex128)
        rx_clean_full = np.empty((self.blocks_num, ofdm_sym_num, self.channel_type.rx_length, self.num_res), dtype=np.complex128)
        # H_est/noise_var_est (conf.chanestmode == 'dmrs' only): per-symbol DMRS-derived channel
        # estimate/noise_var, already broadcast to ofdm_sym_num length by MIMOChannel._transmit -
        # see its own docstring. Left as None (no allocation) in legacy mode, since most runs never
        # use them and ofdm_sym_num x num_res x n_ants x n_users complex128 isn't free.
        chanestmode = getattr(conf, 'chanestmode', 'legacy')
        h_est_full = (np.empty((self.blocks_num, ofdm_sym_num, self.num_res, conf.n_ants, n_users), dtype=np.complex128)
                      if chanestmode == 'dmrs' else None)
        noise_var_est_full = np.empty((self.blocks_num, ofdm_sym_num), dtype=np.float64) if chanestmode == 'dmrs' else None
        # Thermal-only sigma^2 (no genie ICI term) - for MICI (conf.mici_k > 1), see MIMOChannel._transmit
        noise_var_thermal_full = np.empty((self.blocks_num, ofdm_sym_num), dtype=np.float64) if chanestmode == 'dmrs' else None
        # accumulate words until reaches desired number
        for index in range(self.blocks_num):
            tx, h, rx, rx_ce, s_orig, rx_clean, H_est, noise_var_est, noise_var_thermal = self.channel_type._transmit_and_detect(
                noise_var, self.num_res, index, n_users, mod_data, ldpc_k, ldpc_n, pilot_data_ratio)
            # accumulate
            tx_full[index] = tx
            rx_full[index] = rx
            rx_ce_full[index] = rx_ce
            h_full[index] = h
            s_orig_full[index] = s_orig
            rx_clean_full[index] = rx_clean
            if chanestmode == 'dmrs':
                h_est_full[index] = H_est
                noise_var_est_full[index] = noise_var_est
                noise_var_thermal_full[index] = noise_var_thermal

        database.append((tx_full, rx_full, rx_ce_full, h_full, s_orig_full, rx_clean_full, h_est_full, noise_var_est_full,
                         noise_var_thermal_full))

    def __getitem__(self, noise_var_list: List[float], num_bits_pilot: int, num_bits_data: int, n_users: int, mod_data: int, ldpc_k: int, ldpc_n: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        database = []
        for noise_var in noise_var_list:
            self.get_snr_data(noise_var, database, num_bits_pilot, num_bits_data, n_users, mod_data, ldpc_k, ldpc_n)
        tx, rx, rx_ce, h, s_orig, rx_clean, h_est, noise_var_est, noise_var_thermal = (
            None if arrays[0] is None else np.concatenate(arrays) for arrays in zip(*database))
        tx, rx, rx_ce, h , s_orig, rx_clean = torch.Tensor(tx).to(device=DEVICE), torch.from_numpy(rx).to(device=DEVICE), torch.from_numpy(rx_ce).to(device=DEVICE), torch.from_numpy(
            h).to(device=DEVICE), torch.from_numpy(s_orig).to(device=DEVICE), torch.from_numpy(rx_clean).to(device=DEVICE)
        h_est = torch.from_numpy(h_est).to(device=DEVICE) if h_est is not None else None
        noise_var_est = torch.from_numpy(noise_var_est).to(device=DEVICE) if noise_var_est is not None else None
        noise_var_thermal = torch.from_numpy(noise_var_thermal).to(device=DEVICE) if noise_var_thermal is not None else None
        return tx, rx, rx_ce, h, s_orig, rx_clean, h_est, noise_var_est, noise_var_thermal

    def __len__(self):
        return self.block_length
