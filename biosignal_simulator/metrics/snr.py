"""
Signal-to-Noise Ratio (SNR) Characterization and Quality Assessment.

This module provides metrics to evaluate noise contamination levels in physiological signals.

Mathematical Formulations:
    1. Wideband SNR (Time Domain):
       $$SNR_{\\text{wideband}} = 10 \\log_{10}\\left( \\frac{\\sum_{n=1}^{N} x_{\\text{clean}}^2[n]}{\\sum_{n=1}^{N} (x_{\\text{noisy}}[n] - x_{\\text{clean}}[n])^2} \\right)$$

    2. Segmental SNR:
       Calculates the average SNR over short, non-overlapping windows of duration $W$:
       $$SNR_{\\text{seg}} = \\frac{1}{M} \\sum_{m=0}^{M-1} SNR(m) \\quad \\text{where } SNR(m) \\text{ is wideband SNR of block } m$$

    3. Spectral SNR (Frequency Domain):
       Integrates the Power Spectral Density (PSD) of the clean signal $P_{xx}(f)$ and the noise $P_{ee}(f)$
       over a target band $[f_1, f_2]$:
       $$SNR_{\\text{spectral}} = 10 \\log_{10}\\left( \\frac{\\int_{f_1}^{f_2} P_{xx}(f) df}{\\int_{f_1}^{f_2} P_{ee}(f) df} \\right)$$

    4. Wavelet Subband SNR:
       Decomposes the signal into $J$ approximation and detail subbands using a discrete wavelet filter bank:
       $$x(t) = A_J(t) + \\sum_{j=1}^{J} D_j(t)$$
       SNR is evaluated independently at each subband level to characterize band-specific noise.
"""

from typing import Optional, Dict
import numpy as np
from scipy import signal as sp_signal
from biosignal_simulator.core.math_utils import bandpower, zero_phase_sosfilt


def _power_ratio_db(p_signal: float, p_noise: float) -> float:
    """
    Power ratio in dB, limited to +/-100 dB.

    The limits stand for a practically noise-free or signal-free input. They depend only
    on the ratio, so a record in volts gets the same value as one in millivolts.
    """
    if p_noise <= 0.0:
        return 100.0
    if p_signal <= 0.0:
        return -100.0
    return float(np.clip(10.0 * np.log10(p_signal / p_noise), -100.0, 100.0))


def compute_snr_wideband(clean: np.ndarray, noisy: np.ndarray, fs: float) -> float:
    """
    Compute the wideband Signal-to-Noise Ratio (SNR) in decibels (dB).
    
    Parameters
    ----------
    clean : np.ndarray
        Clean reference signal array (1-D or 2-D).
    noisy : np.ndarray
        Noisy signal array matching the shape of `clean`.
    fs : float
        Sampling frequency in Hz.
        
    Returns
    -------
    float
        Achieved SNR in dB, limited to [-100, 100]: 100.0 if virtually noise-free, -100.0 if
        the clean power is zero. The power of a 2-D array is averaged over all channels.
    """
    return _power_ratio_db(np.mean(clean ** 2), np.mean((noisy - clean) ** 2))


def compute_snr_segmental(
    clean: np.ndarray,
    noisy: np.ndarray,
    fs: float,
    segment_s: float = 1.0
) -> np.ndarray:
    """
    Compute wideband SNR in dB for consecutive non-overlapping windows.
    
    Parameters
    ----------
    clean : np.ndarray
        Clean reference signal array. Supports 1-D and 2-D.
    noisy : np.ndarray
        Noisy signal array matching the shape of `clean`.
    fs : float
        Sampling frequency in Hz.
    segment_s : float
        Duration of each segment in seconds. Default is 1.0 s.
        
    Returns
    -------
    np.ndarray
        1-D array containing SNR values for each segment. If clean is 2-D,
        returns the average segmental SNR across channels.
    """
    if clean.ndim == 2:
        n_ch = clean.shape[0]
        results = []
        for c in range(n_ch):
            results.append(compute_snr_segmental(clean[c], noisy[c], fs, segment_s))
        return np.mean(results, axis=0)
        
    seg_samples = int(np.round(segment_s * fs))
    if seg_samples <= 0:
        raise ValueError("segment_s is too small for the given sampling frequency.")
        
    n_samples = len(clean)
    n_segs = n_samples // seg_samples
    if n_segs == 0:
        return np.array([compute_snr_wideband(clean, noisy, fs)])
        
    snrs = np.zeros(n_segs)
    for i in range(n_segs):
        start = i * seg_samples
        end = start + seg_samples
        snrs[i] = compute_snr_wideband(clean[start:end], noisy[start:end], fs)
        
    return snrs


def compute_snr_narrowband(
    clean: np.ndarray,
    noisy: np.ndarray,
    fs: float,
    fmin: float,
    fmax: float
) -> float:
    """
    Compute SNR restricted to a specific frequency band [fmin, fmax] using bandpass filtering.
    
    Parameters
    ----------
    clean : np.ndarray
        Clean reference signal.
    noisy : np.ndarray
        Noisy signal.
    fs : float
        Sampling frequency in Hz.
    fmin : float
        Low cutoff frequency in Hz.
    fmax : float
        High cutoff frequency in Hz.
        
    Returns
    -------
    float
        Narrowband SNR in dB.
    """
    if clean.ndim == 2:
        n_ch = clean.shape[0]
        results = [compute_snr_narrowband(clean[c], noisy[c], fs, fmin, fmax) for c in range(n_ch)]
        return float(np.mean(results))
        
    nyq = 0.5 * fs
    low = max(0.01, fmin)
    high = min(fmax, nyq - 0.1)
    
    if low >= high:
        raise ValueError("fmin must be less than fmax and both must be in range (0, fs/2).")
        
    sos = sp_signal.butter(4, [low / nyq, high / nyq], btype='bandpass', output='sos')
    # Mirror the signals at both ends for three periods of the lower band edge. With the
    # default padding the filter starts from the level of the first sample, and in noisy
    # signals this transient can outweigh the content of the band.
    padlen = int(3.0 * fs / low)
    clean_filt = zero_phase_sosfilt(sos, clean, padlen, padtype='even')
    noisy_filt = zero_phase_sosfilt(sos, noisy, padlen, padtype='even')
    
    return compute_snr_wideband(clean_filt, noisy_filt, fs)


def compute_snr_spectral(
    clean: np.ndarray,
    noisy: np.ndarray,
    fs: float,
    fmin: Optional[float] = None,
    fmax: Optional[float] = None
) -> float:
    """
    Compute SNR in the frequency domain by integrating Power Spectral Densities (PSD).
    
    Parameters
    ----------
    clean : np.ndarray
        Clean reference signal.
    noisy : np.ndarray
        Noisy signal.
    fs : float
        Sampling frequency in Hz.
    fmin : Optional[float]
        Low cutoff for integration. If None, starts at the first bin above DC.
    fmax : Optional[float]
        High cutoff for integration. If None, integrates up to Nyquist.
        
    Returns
    -------
    float
        Spectral SNR in dB.
    """
    if clean.ndim == 2:
        n_ch = clean.shape[0]
        results = [compute_snr_spectral(clean[c], noisy[c], fs, fmin, fmax) for c in range(n_ch)]
        return float(np.mean(results))
        
    nperseg = min(512, len(clean))
    low = fmin if fmin is not None else fs / nperseg
    high = min(fmax, 0.5 * fs) if fmax is not None else 0.5 * fs
    if low >= high:
        raise ValueError(f"No frequencies between fmin={low:g} Hz and fmax={high:g} Hz at fs={fs:g} Hz.")

    # Use longer segments when the band is narrow compared with the frequency resolution
    nperseg = max(nperseg, int(np.ceil(8.0 * fs / (high - low))))
    return _power_ratio_db(
        bandpower(clean, fs, low, high, nperseg=nperseg),
        bandpower(noisy - clean, fs, low, high, nperseg=nperseg),
    )


def compute_snr_adaptive(noisy: np.ndarray, fs: float, window_s: float = 2.0) -> float:
    """
    Estimate the SNR from the noisy signal alone without a clean reference (blind estimation).
    
    Uses running minimum statistics over a sliding window to isolate the noise floor.
    
    Parameters
    ----------
    noisy : np.ndarray
        Noisy biopotential signal array.
    fs : float
        Sampling frequency in Hz.
    window_s : float
        Sliding window size in seconds for noise floor tracking. Default is 2.0 s.
        
    Returns
    -------
    float
        Estimated SNR in dB.
    """
    if noisy.ndim == 2:
        n_ch = noisy.shape[0]
        results = [compute_snr_adaptive(noisy[c], fs, window_s) for c in range(n_ch)]
        return float(np.mean(results))
        
    n_samples = len(noisy)
    win_len = int(np.round(window_s * fs))
    if win_len <= 10:
        win_len = 100
    win_len = min(win_len, n_samples)
        
    # Compute running local variance (power profile) of the signal
    squared = np.square(noisy - np.mean(noisy))
    kernel = np.ones(win_len) / win_len
    local_variance = np.convolve(squared, kernel, mode='same')
    
    # Trim boundary effects where convolution padded with zeros
    trim = min(win_len // 2, (n_samples - 1) // 2)
    if trim > 0:
        valid_variance = local_variance[trim:-trim]
    else:
        valid_variance = local_variance
        
    # Noise floor is estimated as the minimum local variance over a sliding block window
    # representing quiet segments (e.g. diastole in ECG or calm periods in EEG)
    p_total = np.mean(squared)
    
    block_len = win_len * 2
    n_valid = len(valid_variance)
    n_blocks = n_valid // block_len
    if n_blocks > 1:
        min_vars = []
        for i in range(n_blocks):
            start = i * block_len
            end = min(n_valid, start + block_len)
            min_vars.append(np.min(valid_variance[start:end]))
        p_noise_est = np.median(min_vars)
    else:
        p_noise_est = np.min(valid_variance)
        
    # Bounding checks
    p_sig_est = p_total - p_noise_est
    if p_sig_est <= 0.0:
        return -20.0  # Assumes extremely noisy state

    return max(-20.0, _power_ratio_db(p_sig_est, p_noise_est))


def compute_snr_wavelet(
    clean: np.ndarray,
    noisy: np.ndarray,
    fs: float,
    level: int = 3
) -> Dict[str, float]:
    """
    Evaluate subband SNR at different discrete wavelet decomposition levels.
    
    Implements a pure-NumPy quadrature mirror filter bank (QMF) using Haar wavelets,
    avoiding extra external dependencies.
    
    Parameters
    ----------
    clean : np.ndarray
        Clean reference signal.
    noisy : np.ndarray
        Noisy signal.
    fs : float
        Sampling frequency in Hz.
    level : int
        Decomposition depth. Default is 3.
        
    Returns
    -------
    Dict[str, float]
        Dictionary mapping subbands (e.g. 'D1', 'D2', 'D3', 'A3') to their respective SNR in dB.
    """
    if clean.ndim == 2:
        # Multi-channel average
        n_ch = clean.shape[0]
        results = [compute_snr_wavelet(clean[c], noisy[c], fs, level) for c in range(n_ch)]
        keys = results[0].keys()
        avg_results = {}
        for k in keys:
            avg_results[k] = float(np.mean([res[k] for res in results]))
        return avg_results
        
    # 1. Custom 1-D Discrete Wavelet Transform (DWT) using Haar filters
    # Lowpass (h) and Highpass (g) decomposition filter coefficients
    h = np.array([1.0, 1.0]) / np.sqrt(2.0)
    g = np.array([1.0, -1.0]) / np.sqrt(2.0)
    
    def dwt_step(sig):
        # B-19 FIX: Use 'valid' convolution with symmetric pre-padding instead of
        # 'same' (zero-padding) to avoid boundary artifacts that inflate subband SNR.
        pad_len = len(h) - 1  # = 1 for Haar
        sig_padded = np.pad(sig, pad_len, mode='reflect')
        approx = np.convolve(sig_padded, h, mode='valid')[::2]
        detail = np.convolve(sig_padded, g, mode='valid')[::2]
        return approx, detail
        
    # Decompose clean and noisy signals
    clean_approx = clean.copy()
    noisy_approx = noisy.copy()
    
    subbands_clean = {}
    subbands_noisy = {}
    
    for j in range(1, level + 1):
        clean_approx, clean_detail = dwt_step(clean_approx)
        noisy_approx, noisy_detail = dwt_step(noisy_approx)
        
        subbands_clean[f'D{j}'] = clean_detail
        subbands_noisy[f'D{j}'] = noisy_detail
        
    subbands_clean[f'A{level}'] = clean_approx
    subbands_noisy[f'A{level}'] = noisy_approx
    
    # 2. Compute SNR in each subband
    subband_snr = {}
    for key in subbands_clean:
        c_sub = subbands_clean[key]
        n_sub = subbands_noisy[key]
        
        # Trim arrays to match in case of minor offset mismatches
        min_len = min(len(c_sub), len(n_sub))
        if min_len > 1:
            subband_snr[key] = compute_snr_wideband(c_sub[:min_len], n_sub[:min_len], fs)
        else:
            subband_snr[key] = 0.0
            
    return subband_snr
