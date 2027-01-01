import os
from python_code import conf

# Handle GPU/CPU settings
if os.getenv("CUDA_VISIBLE_DEVICES") is None:
    gpu_num = 0  # Use "" for CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{gpu_num}"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Import Sionna
try:
    import sionna
except ImportError:
    if os.name == 'nt':  # Windows
        os.system("pip install sionna >nul 2>&1")
    else:
        os.system("pip install sionna >/dev/null 2>&1")
    import sionna

import tensorflow as tf
import numpy as np
try:
    from sionna.fec.ldpc.encoding import LDPC5GEncoder
    from sionna.fec.ldpc.decoding import LDPC5GDecoder
except ImportError:  # Sionna >= 1.0 moved FEC under sionna.phy
    from sionna.phy.fec.ldpc.encoding import LDPC5GEncoder
    from sionna.phy.fec.ldpc.decoding import LDPC5GDecoder


class LDPC5GCodec:
    def __init__(self, k, n, num_iter=25, hard_out=True):
        """
        k         : Number of information bits
        n         : Number of codeword bits
        num_iter  : Number of BP iterations
        hard_out  : Whether to output hard bits
        """
        self.k = k
        self.n = n
        self.encoder = LDPC5GEncoder(k, n)
        self.decoder = LDPC5GDecoder(self.encoder, num_iter=num_iter, hard_out=hard_out)
        self._num_iter = num_iter
        self._soft_decoders = {}   # {number of iterations: decoder}, each built on its first decode_soft() call

    def encode(self, bits: np.ndarray) -> np.ndarray:
        """
        bits: shape [batch_size, k], dtype=bool or int
        Returns encoded codewords: shape [batch_size, n]
        """
        bits_tf = tf.convert_to_tensor(bits, dtype=tf.float32)
        codewords = self.encoder(bits_tf)
        return codewords.numpy()

    def decode(self, llr: np.ndarray) -> np.ndarray:
        """
        llr: shape [batch_size, n], dtype=float (log-likelihood ratios)
        Returns decoded bits: shape [batch_size, k]
        """
        llr_tf = tf.convert_to_tensor(llr, dtype=tf.float32)
        decoded_bits = self.decoder(llr_tf)
        return decoded_bits.numpy()

    def decode_soft(self, llr: np.ndarray, num_iter: int = None) -> np.ndarray:
        """
        Output LLRs of the same Sionna decoder (same code and number of iterations as decode()), for all n
        transmitted coded bits instead of the hard information bits.
        llr: shape [batch_size, n], dtype=float (log-likelihood ratios, L > 0 <=> bit 1)
        num_iter: stop after this many BP iterations instead (None = the same number as decode())
        Returns output LLRs: shape [batch_size, n], same sign convention
        """
        num_iter = self._num_iter if num_iter is None else int(num_iter)
        if num_iter not in self._soft_decoders:
            self._soft_decoders[num_iter] = LDPC5GDecoder(self.encoder, num_iter=num_iter, hard_out=False,
                                                          return_infobits=False)
        return self._soft_decoders[num_iter](tf.convert_to_tensor(llr, dtype=tf.float32)).numpy()
