"""
BioSignal Simulator Visualization Engine.

This module provides standard static plotting tools using matplotlib, and interactive
HTML dashboard exporters for analyzing physiological waveforms and noise components.

Features:
1. Multi-Lead ECG Plotting:
   Arranges 12-lead records in the clinical 3x4 + rhythm strip layout and all other
   records with one channel per row, on an ECG paper grid. Proportions are those of a
   printed ECG with 25 mm/s and 10 mm/mV:
   - Small squares (1 mm): 0.04 s x 0.1 mV.
   - Large squares (5 mm): 0.2 s x 0.5 mV.

2. EEG Time-Frequency Analysis:
   Renders spectrogram panels side-by-side with relative power bands.

3. EMG Fatigue Trend Monitoring:
   Plots rolling mean and median spectral frequency shifts indicating muscle fatigue.

4. Interactive HTML Dashboard:
   Saves signal records as self-contained HTML files containing vector canvas rendering,
   allowing users to drag-to-zoom, pan, toggle signals, and view tooltips offline.
"""

import datetime
import html
import json
import math
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import signal as sp_signal
from scipy.stats import linregress

from biosignal_simulator.core.math_utils import autocorrelation, zero_phase_sosfilt
from biosignal_simulator.core.record import SignalRecord
from biosignal_simulator.metrics.spectral import compute_mean_frequency, compute_median_frequency
from biosignal_simulator.utils.validation import PhysiologicalValidator

# Dark theme shared by the figures
_FIGURE_COLOR = '#0f172a'
_PANEL_COLOR = '#111827'
_TEXT_COLOR = '#e2e8f0'
_LABEL_COLOR = '#94a3b8'


def _check_matplotlib():
    """Verify that matplotlib is installed before plotting."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for visualization utilities. "
            "Please install it using `pip install matplotlib`."
        )
    return plt


def _style_axes(ax: Any, title: str = "", xlabel: str = "", ylabel: str = "", fontsize: int = 12) -> None:
    """Apply the dark theme and the labels to a panel."""
    ax.set_facecolor(_PANEL_COLOR)
    ax.tick_params(colors=_LABEL_COLOR)
    ax.grid(True, alpha=0.15, color=_TEXT_COLOR)
    if title:
        ax.set_title(title, color=_TEXT_COLOR, fontsize=fontsize)
    if xlabel:
        ax.set_xlabel(xlabel, color=_LABEL_COLOR)
    if ylabel:
        ax.set_ylabel(ylabel, color=_LABEL_COLOR)


def _add_legend(ax: Any) -> None:
    """Legend in the colours of the dark theme."""
    ax.legend(facecolor='#1e293b', edgecolor='none', labelcolor=_TEXT_COLOR)


def _get_channel(samples: np.ndarray, channel: int = 0) -> np.ndarray:
    """One channel of a 1-D or (channels, samples) array."""
    return samples if samples.ndim == 1 else samples[channel]


def plot_record(
    record: SignalRecord,
    show_components: bool = True,
    fig_kwargs: Optional[Dict[str, Any]] = None,
    channel: int = 0
) -> object:
    """
    Plot the clean signal, noisy signal, and optionally the individual noise components.

    Parameters
    ----------
    record : SignalRecord
        The SignalRecord to plot.
    show_components : bool
        If True, plots each individual noise component in a separate panel.
    fig_kwargs : Optional[Dict[str, Any]]
        Optional arguments passed to matplotlib subplots.
    channel : int
        Channel to plot of a multi-channel record.

    Returns
    -------
    matplotlib.figure.Figure
        The constructed figure object.
    """
    plt = _check_matplotlib()
    if not 0 <= channel < record.n_channels:
        raise ValueError(f"channel must be between 0 and {record.n_channels - 1}, got {channel}.")

    components = record.noise_components if show_components else {}
    n_panels = 2 + len(components)
    fig, axes = plt.subplots(
        n_panels, 1, **{'sharex': True, 'figsize': (12, 2.2 * n_panels), **(fig_kwargs or {})}
    )
    axes = np.ravel(axes)
    fig.patch.set_facecolor(_FIGURE_COLOR)
    amplitude_label = f"Amplitude ({record.unit})"
    channel_text = f", channel {channel}" if record.n_channels > 1 else ""

    # Panel 1: Clean Signal
    axes[0].plot(record.t, _get_channel(record.clean, channel), color='#10b981', lw=1.5, label='Clean')
    _style_axes(
        axes[0], f"Clean {record.signal_type.upper()} Signal (fs={record.fs:g} Hz{channel_text})",
        ylabel=amplitude_label
    )

    # Panel 2: Noisy Signal
    snr_str = f" [SNR: {record.snr_db:.1f} dB]" if record.snr_db is not None else ""
    axes[1].plot(record.t, _get_channel(record.noisy, channel), color='#f59e0b', lw=1.5, label='Noisy')
    _style_axes(axes[1], f"Noisy Signal{snr_str}", ylabel=amplitude_label)

    # Panel 3..N: Noise Components
    for ax, (name, component) in zip(axes[2:], components.items()):
        ax.plot(record.t, _get_channel(component, channel), color='#ef4444', lw=1.0)
        _style_axes(ax, f"Noise Component: {name}", ylabel=amplitude_label, fontsize=11)

    axes[-1].set_xlabel("Time (s)", color=_LABEL_COLOR)
    fig.tight_layout()
    return fig


def plot_psd_comparison(signals_dict: Dict[str, np.ndarray], fs: float, fmin: float = 0.1, fmax: float = 100.0) -> object:
    """
    Overlay PSD of multiple signals on a single plot for comparison.

    Parameters
    ----------
    signals_dict : Dict[str, np.ndarray]
        Signals by label. The first channel of multi-channel signals is used.
    fs : float
        Sampling frequency in Hz.
    fmin, fmax : float
        Frequency range to show in Hz.

    Returns
    -------
    matplotlib.figure.Figure
        The constructed figure object.
    """
    plt = _check_matplotlib()

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(_FIGURE_COLOR)

    for label, sig in signals_dict.items():
        sig = _get_channel(np.asarray(sig, dtype=np.float64))
        f, psd = sp_signal.welch(sig - np.mean(sig), fs=fs, nperseg=min(1024, len(sig)))
        mask = (f >= fmin) & (f <= fmax)
        ax.semilogy(f[mask], psd[mask], label=label, lw=2, alpha=0.85)

    _style_axes(
        ax, "Power Spectral Density (PSD) Comparison",
        "Frequency (Hz)", "Power Spectral Density (unit\u00b2/Hz)", fontsize=13
    )
    ax.grid(True, which='both', alpha=0.15, color=_TEXT_COLOR)
    if signals_dict:
        _add_legend(ax)
    fig.tight_layout()
    return fig


def plot_noise_characterization(noise_model: Any, n_samples: int, fs: float) -> object:
    """
    Generate a 4-panel analysis figure for verifying a noise model's mathematical properties.

    Parameters
    ----------
    noise_model : Any
        Object with a method `generate(n_samples, fs)`, such as the noise models of the library.
    n_samples : int
        Number of samples to generate.
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    matplotlib.figure.Figure
        Time series, amplitude histogram, power spectral density and autocorrelation.
    """
    plt = _check_matplotlib()

    # Generate noise
    if not hasattr(noise_model, 'generate'):
        raise ValueError("Provided noise_model does not have a generate method.")
    noise = _get_channel(np.asarray(noise_model.generate(n_samples, fs)))

    t = np.arange(n_samples) / fs

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.patch.set_facecolor(_FIGURE_COLOR)

    # Panel 1: Time Series
    axes[0, 0].plot(t, noise, color='#ef4444', lw=0.8)
    _style_axes(axes[0, 0], "Time Series", "Time (s)", "Amplitude")

    # Panel 2: Histogram (Amplitude Distribution)
    axes[0, 1].hist(noise, bins=50, color='#8b5cf6', edgecolor='none', alpha=0.85)
    _style_axes(axes[0, 1], "Amplitude Histogram", "Value", "Count")

    # Panel 3: Power Spectral Density
    f, psd = sp_signal.welch(noise - np.mean(noise), fs=fs, nperseg=min(1024, len(noise)))
    if np.any(psd[1:] > 0.0):
        axes[1, 0].loglog(f[1:], psd[1:], color='#10b981', lw=1.5)
    _style_axes(axes[1, 0], "Power Spectral Density (Log-Log)", "Frequency (Hz)", "Power/Frequency (unit\u00b2/Hz)")

    # Panel 4: Autocorrelation Function
    correlation = autocorrelation(noise, max_lag=500)
    axes[1, 1].plot(np.arange(len(correlation)) / fs, correlation, color='#f59e0b', lw=1.8)
    _style_axes(axes[1, 1], "Autocorrelation", "Lag (s)", "Correlation Coefficient")

    fig.suptitle(f"Characterization of {noise_model.__class__.__name__}", fontsize=14, color='#ffffff')
    fig.tight_layout()
    return fig


def plot_snr_sweep(results: Any) -> object:
    """
    Plot the output SNR, RMSE and correlation of a parameter sweep.

    Parameters
    ----------
    results : Any
        Result table: a DataFrame such as the one returned by `BenchmarkSuite.run()` or
        read from the CSV file of `biosignal-sim sweep`, a dictionary of columns, or a
        list with one dictionary per run. The swept parameter is the first of
        'snr_target_db', 'target_snr_db', 'sig_std', 'noise_std', 'snr_in', 'sweep_value'
        and the other 'sig_*' and 'noise_*' columns with more than one value.

    Returns
    -------
    matplotlib.figure.Figure
        The constructed figure object. Lines connect the mean of runs with the same
        value of the swept parameter.
    """
    plt = _check_matplotlib()

    # Bring all accepted inputs to a dictionary of columns
    if hasattr(results, 'to_dict'):
        table = results.to_dict('list')
    elif isinstance(results, dict):
        table = {key: list(np.atleast_1d(values)) for key, values in results.items()}
    else:
        rows = list(results)
        table = {key: [row.get(key, np.nan) for row in rows] for key in (rows[0] if rows else {})}
    n_rows = max((len(values) for values in table.values()), default=0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.patch.set_facecolor(_FIGURE_COLOR)

    names = ['snr_target_db', 'target_snr_db', 'sig_std', 'noise_std', 'snr_in', 'sweep_value']
    names += [name for name in table if str(name).startswith(('sig_', 'noise_'))]
    present = [name for name in names if name in table]
    x_name = next((name for name in present if len(set(map(str, table[name]))) > 1), present[0] if present else None)
    x = table[x_name] if x_name else list(range(n_rows))
    xlabel = x_name or "Experiment Index"
    is_numeric = all(isinstance(value, (int, float, np.number)) for value in x)
    x = np.array(x, dtype=np.float64 if is_numeric else str)

    def find_column(*candidates: str) -> Optional[str]:
        return next((name for name in candidates if name in table and name != x_name), None)

    def draw(ax: Any, column: str, style: str, **options: Any) -> None:
        """Points of all runs and a line through their means."""
        y = np.array(table[column], dtype=np.float64)
        positions, group = np.unique(x, return_inverse=True)
        means = np.array([np.mean(y[group == i]) for i in range(len(positions))])
        ax.plot(positions, means, style, **options)
        if len(positions) < len(y):
            ax.plot(x, y, '.', color=options.get('color'), alpha=0.4)

    # Output SNR
    snr_column = find_column('snr_out', 'snr_achieved_db', 'snr_wideband')
    if snr_column:
        draw(axes[0], snr_column, 'o-', color='#3b82f6', lw=2.5, ms=6, label='Output SNR')
        if 'snr_in' in table and x_name != 'snr_in':
            draw(axes[0], 'snr_in', '--', color='#64748b', label='Input SNR')
        elif 'snr' in xlabel and is_numeric:
            axes[0].plot(np.sort(x), np.sort(x), '--', color='#64748b', label='Input SNR')
    else:
        axes[0].text(0.5, 0.5, "snr_out missing", ha='center', va='center', color='#64748b', transform=axes[0].transAxes)
    _style_axes(axes[0], "Output SNR", xlabel, "SNR (dB)")
    if snr_column:
        _add_legend(axes[0])

    # RMSE
    rmse_column = find_column('rmse_after', 'rmse')
    if rmse_column:
        draw(axes[1], rmse_column, 's-', color='#ef4444', lw=2.5, ms=6)
    else:
        axes[1].text(0.5, 0.5, "rmse missing", ha='center', va='center', color='#64748b', transform=axes[1].transAxes)
    _style_axes(axes[1], "RMSE (Lower is Better)", xlabel, "RMSE")

    # Correlation
    correlation_column = find_column('correlation_after', 'correlation')
    if correlation_column:
        draw(axes[2], correlation_column, '^-', color='#10b981', lw=2.5, ms=6)
    else:
        axes[2].text(0.5, 0.5, "correlation missing", ha='center', va='center', color='#64748b', transform=axes[2].transAxes)
    _style_axes(axes[2], "Correlation (Higher is Better)", xlabel, "Pearson Correlation")

    fig.tight_layout()
    return fig


def plot_filter_response(b: np.ndarray, a: np.ndarray, fs: float, fmax: Optional[float] = None, title: str = "Filter Response") -> object:
    """
    Plot magnitude and phase response of a digital filter.

    Parameters
    ----------
    b, a : np.ndarray
        Numerator and denominator coefficients. For second-order sections use
        `scipy.signal.sos2tf`.
    fs : float
        Sampling frequency in Hz.
    fmax : Optional[float]
        Highest frequency to show in Hz (default: the Nyquist frequency).
    title : str
        Title of the figure.

    Returns
    -------
    matplotlib.figure.Figure
        The constructed figure object.
    """
    plt = _check_matplotlib()

    frequencies = np.linspace(0.0, min(fmax or 0.5 * fs, 0.5 * fs), 2000)
    freq, h = sp_signal.freqz(b, a, worN=frequencies, fs=fs)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(_FIGURE_COLOR)
    _style_axes(ax1, title, 'Frequency (Hz)', fontsize=13)

    # Magnitude
    color = '#3b82f6'
    ax1.set_ylabel('Gain (dB)', color=color)
    gain = np.abs(h)
    gain_db = 20 * np.log10(np.clip(gain, 1e-15, None))
    ax1.plot(freq, gain_db, color=color, lw=2.5)
    ax1.tick_params(axis='y', labelcolor=color)
    # Zeros of the response would stretch the axis to minus infinity
    ax1.set_ylim(bottom=max(np.min(gain_db) - 3.0, np.max(gain_db) - 120.0))

    # Phase
    ax2 = ax1.twinx()
    color = '#ef4444'
    ax2.set_ylabel('Phase (radians)', color=color)
    has_phase = gain > 1e-12 * np.max(gain)
    ax2.plot(freq[has_phase], np.unwrap(np.angle(h[has_phase])), color=color, lw=1.8, linestyle='--')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()
    return fig


def _ecg_channel_labels(record: SignalRecord) -> List[str]:
    """Lead names of an ECG record, as far as they are known."""
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    lead_type = str(record.signal_params.get('lead_type', '')).lower()
    if record.n_channels == 12:
        return leads
    if record.n_channels == 3 and lead_type == 'vcg':
        return ["X", "Y", "Z"]
    if record.n_channels == 1 and lead_type == 'single':
        return [str(record.signal_params.get('lead_name', 'ECG'))]
    return [f"Channel {i}" for i in range(record.n_channels)]


def plot_multi_lead_ecg(record: SignalRecord, lead_format: str = "12-lead") -> object:
    """
    Render clean and noisy ECG channels on an ECG paper grid.

    The small squares are 0.04 s x 0.1 mV and the large ones 0.2 s x 0.5 mV, with the
    proportions of a print with 25 mm/s and 10 mm/mV.

    Parameters
    ----------
    record : SignalRecord
        ECG record in mV.
    lead_format : str
        '12-lead' is the clinical layout for records with the 12 leads in the order
        I, II, III, aVR, aVL, aVF, V1-V6:
          Column 1: I, II, III; column 2: aVR, aVL, aVF; column 3: V1-V3; column 4: V4-V6;
          bottom row: lead II as rhythm strip of up to 10 s.
        The columns of records of at least 10 s show consecutive segments of 2.5 s, as on
        a printed ECG; in shorter records all of them start at the beginning.
        'stacked' draws up to 10 s of every channel in its own row. It is also used for
        records without 12 channels: leads that are not in the record are never made up.

    Returns
    -------
    matplotlib.figure.Figure
        The constructed figure object.
    """
    plt = _check_matplotlib()
    from matplotlib.gridspec import GridSpec

    if lead_format not in ('12-lead', 'stacked'):
        raise ValueError(f"lead_format must be '12-lead' or 'stacked', got '{lead_format}'.")

    clean = np.atleast_2d(record.clean)
    noisy = np.atleast_2d(record.noisy)
    labels = _ecg_channel_labels(record)
    t = record.t

    # Common amplitude range in steps of large squares
    shown = np.concatenate([clean[:, t < t[0] + 10.0], noisy[:, t < t[0] + 10.0]])
    shown = shown[np.isfinite(shown)]
    low, high = (np.min(shown), np.max(shown)) if shown.size else (0.0, 0.0)
    v_min = min(-1.0, 0.5 * np.floor(low / 0.5))
    v_max = max(1.0, 0.5 * np.ceil(high / 0.5))
    has_paper_scale = v_max - v_min <= 20.0  # Otherwise a record without baseline removal or not in mV

    def draw_strip(ax: Any, channel: int, start_s: float, length_s: float, label: str) -> None:
        """One channel between two times on ECG paper."""
        stop_s = start_s + length_s
        ax.set_facecolor('#ffebee') # Light peach/pink ECG paper
        if has_paper_scale:
            for time_step, voltage_step, color, width in ((0.04, 0.1, '#ffcdd2', 0.4), (0.2, 0.5, '#ef9a9a', 0.9)):
                times = start_s + time_step * np.arange(np.floor(length_s / time_step + 1e-6) + 1)
                voltages = v_min + voltage_step * np.arange(np.floor((v_max - v_min) / voltage_step + 1e-6) + 1)
                ax.vlines(times, v_min, v_max, color=color, lw=width, zorder=0)
                ax.hlines(voltages, start_s, stop_s, color=color, lw=width, zorder=0)
            ax.set_aspect(0.4, anchor='W')  # 1 mV is as high as 0.4 s are wide

        # Plot noisy in brown, clean in dark red
        visible = (t >= start_s) & (t <= stop_s)
        ax.plot(t[visible], noisy[channel, visible], color='#795548', lw=1.0, alpha=0.75, zorder=1, label='Noisy')
        ax.plot(t[visible], clean[channel, visible], color='#b71c1c', lw=1.2, zorder=2, label='Clean')

        ax.set_xlim(start_s, stop_s)
        ax.set_ylim(v_min, v_max)
        ax.tick_params(colors='#d32f2f', labelsize=8)
        ax.text(
            0.02, 0.95, label, transform=ax.transAxes, va='top', color='#b71c1c', weight='bold', fontsize=11,
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'), zorder=0.5
        )

    strip_s = min(10.0, record.duration_s)
    strip_height_in = max(1.2, 0.55 * (v_max - v_min)) if has_paper_scale else 2.5
    if lead_format == '12-lead' and record.n_channels == 12:
        # 3x4 + 1 grid: 4 rows total. The last one is the rhythm strip.
        fig = plt.figure(figsize=(15, 4 * strip_height_in + 1.8))
        gs = GridSpec(4, 4, figure=fig)
        segment_s = min(2.5, record.duration_s)
        for lead, label in enumerate(labels):
            column, row = divmod(lead, 3)
            start_s = t[0] + (column * segment_s if record.duration_s >= 10.0 else 0.0)
            draw_strip(fig.add_subplot(gs[row, column]), lead, start_s, segment_s, label)
        rhythm_ax = fig.add_subplot(gs[3, :])
        draw_strip(rhythm_ax, 1, t[0], strip_s, "II (rhythm strip)")
        bottom_ax = rhythm_ax
        title = "12-Lead ECG"
    else:
        fig = plt.figure(figsize=(15, record.n_channels * strip_height_in + 1.8))
        gs = GridSpec(record.n_channels, 1, figure=fig)
        for channel, label in enumerate(labels):
            bottom_ax = fig.add_subplot(gs[channel, 0])
            draw_strip(bottom_ax, channel, t[0], strip_s, label)
        title = "ECG" if record.n_channels == 1 else f"{record.n_channels}-Channel ECG"

    first_ax = fig.axes[0]
    if has_paper_scale:
        # Calibration pulse: 0.2 s wide, 1.0 mV high
        first_ax.plot(
            t[0] + np.array([0.04, 0.04, 0.24, 0.24]), v_min + 0.2 + np.array([0.0, 1.0, 1.0, 0.0]),
            color='#b71c1c', lw=2.0, zorder=3
        )
        title += " (small squares: 0.04 s x 0.1 mV)"
    bottom_ax.set_xlabel("Time (s)", color='#d32f2f')
    first_ax.set_ylabel(f"Amplitude ({record.unit})", color='#d32f2f')

    fig.patch.set_facecolor('#ffffff') # standard paper is white
    fig.suptitle(title, fontsize=16, color='#b71c1c', weight='bold')
    fig.legend(*first_ax.get_legend_handles_labels(), loc='upper right')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def plot_eeg_spectrogram_and_bands(record: SignalRecord) -> object:
    """
    Renders a joint panel showing raw EEG time-series, spectrogram density, and relative band power.

    The spectrogram and the band powers are those of the clean signal of the first channel.
    """
    plt = _check_matplotlib()
    from matplotlib.gridspec import GridSpec

    eeg = _get_channel(record.clean)
    fs = record.fs

    fig = plt.figure(figsize=(14, 9))
    fig.patch.set_facecolor(_FIGURE_COLOR)

    # Layout:
    # Top panel: raw time series (clean vs noisy)
    # Bottom left: spectrogram
    # Bottom right: relative spectral band energy distribution
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.2], width_ratios=[1.2, 0.8])
    ax_time = fig.add_subplot(gs[0, :])
    ax_spec = fig.add_subplot(gs[1, 0])
    ax_bands = fig.add_subplot(gs[1, 1])

    # Time domain
    ax_time.plot(record.t, _get_channel(record.noisy), color='#f59e0b', lw=1.0, alpha=0.6, label='Noisy EEG')
    ax_time.plot(record.t, eeg, color='#3b82f6', lw=1.2, label='Clean EEG')
    _style_axes(ax_time, "EEG Time Series (Channel 0)", "Time (s)", f"Amplitude ({record.unit})")
    _add_legend(ax_time)

    # Spectrogram with windows of 2 s, shorter for short records
    nperseg = min(len(eeg), max(8, min(int(2 * fs), len(eeg) // 4)))
    f, ts, Sxx = sp_signal.spectrogram(
        eeg - np.mean(eeg), fs=fs, window='hann', nperseg=nperseg, noverlap=3 * nperseg // 4
    )

    # Focus on standard EEG bands: 0.5 - 40 Hz
    mask = (f >= 0.5) & (f <= 40.0)

    # Convert to log scale dB
    floor = max(1e-10 * np.max(Sxx), np.finfo(float).tiny)
    Sxx_db = 10 * np.log10(np.maximum(Sxx[mask, :], floor))

    _style_axes(ax_spec, "Spectrogram Density (0.5 - 40 Hz)", "Time (s)", "Frequency (Hz)")
    ax_spec.grid(False)
    if np.any(mask):
        im = ax_spec.pcolormesh(ts + record.t[0], f[mask], Sxx_db, shading='nearest', cmap='viridis')
        cbar = fig.colorbar(im, ax=ax_spec, orientation='horizontal', pad=0.15)
        cbar.ax.tick_params(colors=_LABEL_COLOR, labelsize=8)
        cbar.set_label(f"Power Spectral Density (dB re 1 {record.unit}\u00b2/Hz)", color=_LABEL_COLOR)
    else:
        ax_spec.text(0.5, 0.5, "record too short", ha='center', va='center', color='#64748b', transform=ax_spec.transAxes)

    # Bands relative distribution
    _, metrics = PhysiologicalValidator.validate_eeg(eeg, fs)
    bands = {
        'Delta\n(0.5-4Hz)': 'rel_delta',
        'Theta\n(4-8Hz)': 'rel_theta',
        'Alpha\n(8-13Hz)': 'rel_alpha',
        'Beta\n(13-30Hz)': 'rel_beta',
        'Gamma\n(30-80Hz)': 'rel_gamma'
    }
    colors = ['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6']
    heights = [metrics.get(name, 0.0) for name in bands.values()]
    bars = ax_bands.bar(list(bands), heights, color=colors, edgecolor='none', alpha=0.8)
    _style_axes(ax_bands, "Relative Spectral Band Energy", ylabel="Relative Power Ratio")
    ax_bands.tick_params(labelsize=9)
    ax_bands.grid(False, axis='x')
    ax_bands.set_ylim(0.0, 1.15 * max(max(heights), 0.05))

    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        ax_bands.text(
            bar.get_x() + bar.get_width()/2.0, height,
            f"{height*100:.1f}%", ha='center', va='bottom', color=_TEXT_COLOR, fontsize=9
        )

    fig.suptitle("EEG Multi-Domain Analysis Report", fontsize=15, color='#ffffff', weight='bold')
    fig.tight_layout()
    return fig


def plot_emg_fatigue_indicators(record: SignalRecord, window_size_s: float = 1.0) -> object:
    """
    Plots the EMG activity profile and tracking indices showing shifts in Mean/Median frequencies
    as indicators of localized muscle fatigue.

    Muscle fatigue is indicated if the median frequency of the clean signal decreases by at
    least 8% over the record and the trend exceeds the scatter of the windows.

    Parameters
    ----------
    record : SignalRecord
        EMG record; the first channel is analyzed.
    window_size_s : float
        Length of the analysis windows in seconds, which overlap by 75%.

    Returns
    -------
    matplotlib.figure.Figure
        The constructed figure object.
    """
    plt = _check_matplotlib()

    emg = _get_channel(record.clean)
    fs = record.fs
    n_samples = len(emg)
    if not window_size_s > 0.0:
        raise ValueError(f"window_size_s must be positive, got {window_size_s}.")

    # Calculate rolling metrics
    win_samples = min(max(16, int(np.round(window_size_s * fs))), n_samples)
    step_samples = max(1, win_samples // 4)  # 75% overlap
    starts = np.arange(0, n_samples - win_samples + 1, step_samples)
    segments = [emg[start:start + win_samples] for start in starts]
    times = record.t[0] + (starts + win_samples / 2) / fs
    rms_profile = [np.sqrt(np.mean(segment ** 2)) for segment in segments]
    mnf_profile = np.array([compute_mean_frequency(segment, fs) for segment in segments])
    mdf_profile = np.array([compute_median_frequency(segment, fs) for segment in segments])

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.patch.set_facecolor(_FIGURE_COLOR)

    # Panel 1: Raw EMG Envelope
    axes[0].plot(record.t, emg, color=_LABEL_COLOR, lw=0.6, alpha=0.5, label='Raw EMG')
    axes[0].plot(times, rms_profile, color='#ef4444', lw=2.0, label='Rolling RMS Envelope')
    _style_axes(axes[0], "EMG Amplitude Profile & Envelope", ylabel=f"Amplitude ({record.unit})")
    _add_legend(axes[0])

    def draw_trend(ax: Any, profile: np.ndarray, marker: str, name: str, color: str, trend_color: str) -> Any:
        """Profile with its linear regression, which is returned."""
        ax.plot(times, profile, marker, color=color, lw=1.8, ms=4, label=name)
        if len(times) < 3:
            return None
        fit = linregress(times, profile)
        ax.plot(
            times, fit.slope * times + fit.intercept, '--', color=trend_color, lw=1.5,
            label=f"Trend (Slope: {fit.slope:.3f} Hz/s)"
        )
        return fit

    # Panel 2: Mean Frequency Trend (MNF)
    draw_trend(axes[1], mnf_profile, 'o-', 'Mean Frequency', '#10b981', '#a7f3d0')
    _style_axes(axes[1], "Mean Frequency (MNF) Trend", ylabel="MNF (Hz)")
    _add_legend(axes[1])

    # Panel 3: Median Frequency Trend (MDF)
    trend = draw_trend(axes[2], mdf_profile, 's-', 'Median Frequency', '#8b5cf6', '#ddd6fe')
    _style_axes(axes[2], "Median Frequency (MDF) Fatigue Tracking", "Time (s)", "MDF (Hz)")
    _add_legend(axes[2])

    # Analysis summary
    fatigue_text = "No Fatigue Indication"
    if trend is not None:
        initial_mdf = trend.intercept + trend.slope * times[0]
        change = trend.slope * (times[-1] - times[0]) / initial_mdf if initial_mdf > 0.0 else 0.0
        # Neighbouring windows share 75% of their samples, which doubles the standard error
        is_significant = abs(trend.slope) > 2.0 * (2.0 * trend.stderr)
        if change <= -0.08 and is_significant:
            fatigue_text = f"Fatigue Indicated: Median Frequency {100 * change:.0f}%"

    fig.suptitle(f"EMG Muscle Fatigue Characterization ({fatigue_text})", fontsize=14, color='#ffffff', weight='bold')
    fig.tight_layout()
    return fig


def plot_eda_decomposition(record: SignalRecord) -> object:
    """
    Renders raw EDA signal side-by-side with separated tonic (Skin Conductance Level)
    and phasic (Skin Conductance Response) components.

    The components are estimated from the clean signal of the first channel: the tonic one
    with a zero-phase low-pass filter at 0.05 Hz, the phasic one as the difference.
    """
    plt = _check_matplotlib()

    eda = _get_channel(record.clean)
    t = record.t

    cutoff = min(0.05 / (0.5 * record.fs), 0.95)
    tonic = zero_phase_sosfilt(sp_signal.butter(2, cutoff, btype='lowpass', output='sos'), eda)
    phasic = eda - tonic

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.patch.set_facecolor(_FIGURE_COLOR)

    # Panel 1: Raw EDA
    axes[0].plot(t, eda, color='#8b5cf6', lw=1.8, label='Raw EDA')
    axes[0].plot(t, tonic, '--', color='#10b981', lw=1.2, label='Decomposed Tonic Baseline')
    _style_axes(axes[0], "Electrodermal Activity (EDA)", ylabel=f"Conductance ({record.unit})")
    _add_legend(axes[0])

    # Panel 2: Decomposed Tonic Component (SCL)
    axes[1].plot(t, tonic, color='#10b981', lw=2.0)
    _style_axes(axes[1], "Skin Conductance Level (Tonic SCL)", ylabel=f"Tonic ({record.unit})")

    # Panel 3: Decomposed Phasic Component (SCR)
    axes[2].plot(t, phasic, color='#f59e0b', lw=1.5)
    _style_axes(axes[2], "Skin Conductance Response (Phasic SCR Peaks)", "Time (s)", f"Phasic ({record.unit})")

    fig.suptitle("EDA Signal Decomposition Report", fontsize=14, color='#ffffff', weight='bold')
    fig.tight_layout()
    return fig


_DASHBOARD_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>BioSignal Simulator Interactive Dashboard</title>
    <style>
        body {
            font-family: 'Outfit', 'Inter', -apple-system, 'Segoe UI', sans-serif;
            background-color: #0b0f19;
            color: #e2e8f0;
            margin: 0;
            padding: 20px;
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
            padding-bottom: 15px;
            margin-bottom: 20px;
        }
        h1 {
            margin: 0;
            font-size: 24px;
            color: #ffffff;
        }
        .muted {
            font-size: 12px;
            color: #94a3b8;
        }
        .info-panel {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 15px;
            margin-bottom: 20px;
        }
        .info-card {
            background: rgba(30, 41, 59, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 15px;
        }
        .info-card span {
            display: block;
            font-size: 11px;
            color: #94a3b8;
            text-transform: uppercase;
            margin-bottom: 4px;
        }
        .info-card strong {
            font-size: 18px;
            color: #cbd5e1;
        }
        .main-layout {
            display: grid;
            grid-template-columns: minmax(0, 3fr) minmax(0, 1fr);
            gap: 20px;
        }
        .chart-container {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 20px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
        }
        .chart-controls {
            display: flex;
            gap: 10px;
            align-items: center;
            margin-bottom: 15px;
        }
        button, select {
            background-color: #3b82f6;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 500;
        }
        button:hover {
            background-color: #2563eb;
        }
        button.secondary, select {
            background-color: #1e293b;
            color: #e2e8f0;
        }
        button.secondary:hover {
            background-color: #334155;
        }
        #coordinates {
            margin-left: auto;
        }
        canvas {
            display: block;
            background-color: #070a13;
            border-radius: 8px;
            width: 100%;
            height: 450px;
            cursor: crosshair;
            touch-action: none;
        }
        .sidebar {
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        .control-box {
            background: rgba(30, 41, 59, 0.3);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 20px;
        }
        .control-box h3 {
            margin-top: 0;
            margin-bottom: 15px;
            font-size: 15px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            padding-bottom: 8px;
            color: #818cf8;
        }
        .checkbox-group {
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        .checkbox-item {
            display: flex;
            align-items: center;
            gap: 10px;
            cursor: pointer;
            overflow-wrap: anywhere;
        }
        .color-dot {
            flex: none;
            width: 10px;
            height: 10px;
            border-radius: 50%;
        }
        .instructions {
            line-height: 1.5;
        }
        .instructions ul {
            padding-left: 15px;
            margin: 5px 0 0 0;
        }
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1>BioSignal Waveform Simulator Dashboard</h1>
            <p class="muted" style="margin: 5px 0 0 0;">Interactive view of a signal record</p>
        </div>
        <span class="muted">Generated on: __GENERATED__</span>
    </div>

    <div class="info-panel">
        <div class="info-card">
            <span>Signal Type</span>
            <strong>__SIGNAL_TYPE__</strong>
        </div>
        <div class="info-card">
            <span>Sampling Frequency</span>
            <strong>__SAMPLING_RATE__</strong>
        </div>
        <div class="info-card">
            <span>Duration</span>
            <strong>__DURATION__</strong>
        </div>
        <div class="info-card">
            <span>Channels</span>
            <strong>__N_CHANNELS__</strong>
        </div>
        <div class="info-card">
            <span>SNR Level</span>
            <strong>__SNR__</strong>
        </div>
    </div>

    <div class="main-layout">
        <div class="chart-container">
            <div class="chart-controls">
                <button id="btn-zoom-fit">Fit Amplitude</button>
                <button id="btn-reset" class="secondary">Reset View</button>
                <select id="channel-select" aria-label="Channel"></select>
                <span id="coordinates" class="muted">Coords: --</span>
            </div>
            <canvas id="chart-canvas"></canvas>
        </div>

        <div class="sidebar">
            <div class="control-box">
                <h3>Visible Signals</h3>
                <div class="checkbox-group" id="traces-toggle"></div>
            </div>

            <div class="control-box">
                <h3>Interactivity Guides</h3>
                <div class="instructions muted">
                    <ul>
                        <li><strong>Zoom</strong>: Click and drag over the canvas to zoom in on a region.</li>
                        <li><strong>Pan</strong>: Hold the <code>Shift</code> key while dragging.</li>
                        <li><strong>Fit</strong>: <em>Fit Amplitude</em> scales the vertical axis to the visible part of the signals.</li>
                        <li><strong>Reset</strong>: Double click on the chart, or click <em>Reset View</em>, to show the whole record.</li>
                        <li><strong>Toggle</strong>: Use the checkboxes to show or hide signals and noise components.</li>
                    </ul>
                </div>
            </div>
        </div>
    </div>

    <script>
        // Record: every trace holds one array of samples per channel, null marks missing samples
        const traces = __TRACES__;
        const channelNames = __CHANNEL_NAMES__;
        const fs = __FS__;
        const startTime = __START_TIME__;
        const unit = __UNIT__;
        const sampleCount = traces[0].channels[0].length;
        const endTime = startTime + Math.max(sampleCount - 1, 1) / fs;

        const canvas = document.getElementById('chart-canvas');
        const ctx = canvas.getContext('2d');
        const coordinates = document.getElementById('coordinates');
        const margin = {left: 70, right: 20, top: 25, bottom: 40};

        let channel = 0;
        let width = 0;   // Size of the chart in CSS pixels; the canvas has devicePixelRatio times more
        let height = 0;
        const view = {x0: startTime, x1: endTime, y0: -1, y1: 1};

        // Coordinate conversion
        function plotArea() {
            return {left: margin.left, right: width - margin.right, top: margin.top, bottom: height - margin.bottom};
        }
        function toScreenX(x) {
            const area = plotArea();
            return area.left + (x - view.x0) / (view.x1 - view.x0) * (area.right - area.left);
        }
        function toScreenY(y) {
            const area = plotArea();
            return area.bottom - (y - view.y0) / (view.y1 - view.y0) * (area.bottom - area.top);
        }
        function toDataX(sx) {
            const area = plotArea();
            return view.x0 + (sx - area.left) / (area.right - area.left) * (view.x1 - view.x0);
        }
        function toDataY(sy) {
            const area = plotArea();
            return view.y0 + (area.bottom - sy) / (area.bottom - area.top) * (view.y1 - view.y0);
        }

        // First and last sample in the visible time range, with one more on each side
        function visibleSamples() {
            const first = Math.max(0, Math.floor((view.x0 - startTime) * fs));
            const last = Math.min(sampleCount - 1, Math.ceil((view.x1 - startTime) * fs));
            return [first, last];
        }

        // Scale the vertical axis to the visible part of the signals
        function fitAmplitude() {
            const [first, last] = visibleSamples();
            let low = Infinity;
            let high = -Infinity;
            for (const trace of traces) {
                if (!trace.visible) continue;
                const samples = trace.channels[channel];
                for (let i = first; i <= last; i++) {
                    if (samples[i] === null) continue;
                    if (samples[i] < low) low = samples[i];
                    if (samples[i] > high) high = samples[i];
                }
            }
            if (low > high) {
                low = -1;
                high = 1;
            }
            const pad = (high - low) * 0.1 || Math.abs(high) * 0.1 || 1;
            view.y0 = low - pad;
            view.y1 = high + pad;
        }

        function resetView() {
            view.x0 = startTime;
            view.x1 = endTime;
            fitAmplitude();
        }

        function resizeCanvas() {
            const ratio = window.devicePixelRatio || 1;
            width = canvas.clientWidth;
            height = canvas.clientHeight;
            canvas.width = Math.round(width * ratio);
            canvas.height = Math.round(height * ratio);
            ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
            draw();
        }

        // Tick values at multiples of 1, 2 or 5 times a power of ten
        function ticks(low, high, count) {
            const rough = (high - low) / count;
            const power = Math.pow(10, Math.floor(Math.log10(rough)));
            const step = power * [1, 2, 5, 10].find((factor) => factor * power >= rough);
            const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
            const values = [];
            for (let i = Math.ceil(low / step); i * step <= high + 1e-9 * step; i++) {
                values.push({value: i * step, label: decimals > 6 ? (i * step).toExponential(1) : (i * step).toFixed(decimals)});
            }
            return values;
        }

        function drawGrid(area) {
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.07)';
            ctx.fillStyle = '#94a3b8';
            ctx.lineWidth = 1;
            ctx.font = '11px sans-serif';
            ctx.textAlign = 'center';
            for (const tick of ticks(view.x0, view.x1, 10)) {
                const sx = toScreenX(tick.value);
                ctx.beginPath();
                ctx.moveTo(sx, area.top);
                ctx.lineTo(sx, area.bottom);
                ctx.stroke();
                ctx.fillText(tick.label, sx, area.bottom + 16);
            }
            ctx.fillText('Time (s)', (area.left + area.right) / 2, area.bottom + 33);
            ctx.textAlign = 'right';
            for (const tick of ticks(view.y0, view.y1, 8)) {
                const sy = toScreenY(tick.value);
                ctx.beginPath();
                ctx.moveTo(area.left, sy);
                ctx.lineTo(area.right, sy);
                ctx.stroke();
                ctx.fillText(tick.label, area.left - 8, sy + 4);
            }
            ctx.textAlign = 'left';
            ctx.fillText('Amplitude (' + unit + ')', area.left, area.top - 9);
        }

        // If there are more samples than pixels, the extremes of each group of samples are
        // drawn, so narrow peaks stay visible at every zoom level
        function drawTrace(trace, area) {
            const samples = trace.channels[channel];
            const [first, last] = visibleSamples();
            const group = Math.max(1, Math.floor((last - first + 1) / (2 * (area.right - area.left))));
            ctx.strokeStyle = trace.color;
            ctx.lineWidth = trace.width;
            ctx.lineJoin = 'round';
            ctx.beginPath();
            let isConnected = false;
            for (let start = first; start <= last; start += group) {
                let lowest = -1;
                let highest = -1;
                for (let i = start; i < start + group && i <= last; i++) {
                    if (samples[i] === null) continue;
                    if (lowest < 0 || samples[i] < samples[lowest]) lowest = i;
                    if (highest < 0 || samples[i] > samples[highest]) highest = i;
                }
                if (lowest < 0) {
                    isConnected = false;  // Missing samples leave a gap
                    continue;
                }
                const points = lowest === highest ? [lowest] : [Math.min(lowest, highest), Math.max(lowest, highest)];
                for (const i of points) {
                    const sx = toScreenX(startTime + i / fs);
                    const sy = toScreenY(samples[i]);
                    if (isConnected) ctx.lineTo(sx, sy);
                    else ctx.moveTo(sx, sy);
                    isConnected = true;
                }
            }
            ctx.stroke();
        }

        let drag = null;  // {sx, sy, x, y, isPanning, currentX, currentY} while a button is pressed

        function draw() {
            const area = plotArea();
            ctx.clearRect(0, 0, width, height);
            drawGrid(area);

            ctx.save();
            ctx.beginPath();
            ctx.rect(area.left, area.top, area.right - area.left, area.bottom - area.top);
            ctx.clip();
            for (const trace of traces) {
                if (trace.visible) drawTrace(trace, area);
            }
            if (drag && !drag.isPanning) {
                const box = [
                    Math.min(drag.sx, drag.currentX), Math.min(drag.sy, drag.currentY),
                    Math.abs(drag.sx - drag.currentX), Math.abs(drag.sy - drag.currentY)
                ];
                ctx.fillStyle = 'rgba(59, 130, 246, 0.15)';
                ctx.strokeStyle = '#3b82f6';
                ctx.lineWidth = 1;
                ctx.fillRect(...box);
                ctx.strokeRect(...box);
            }
            ctx.restore();

            ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
            ctx.lineWidth = 1;
            ctx.strokeRect(area.left, area.top, area.right - area.left, area.bottom - area.top);
        }

        // Mouse and touch interaction
        function pointerPosition(event) {
            const box = canvas.getBoundingClientRect();
            return [event.clientX - box.left, event.clientY - box.top];
        }

        canvas.addEventListener('pointerdown', (event) => {
            const area = plotArea();
            const [sx, sy] = pointerPosition(event);
            if (sx < area.left || sx > area.right || sy < area.top || sy > area.bottom) return;
            canvas.setPointerCapture(event.pointerId);
            drag = {sx, sy, currentX: sx, currentY: sy, x: toDataX(sx), y: toDataY(sy), isPanning: event.shiftKey};
        });

        canvas.addEventListener('pointermove', (event) => {
            const area = plotArea();
            const [pointerX, pointerY] = pointerPosition(event);
            const sx = Math.min(Math.max(pointerX, area.left), area.right);
            const sy = Math.min(Math.max(pointerY, area.top), area.bottom);
            coordinates.textContent =
                'Time: ' + toDataX(sx).toFixed(3) + ' s, Value: ' + Number(toDataY(sy).toPrecision(4)) + ' ' + unit;
            if (!drag) return;
            drag.currentX = sx;
            drag.currentY = sy;
            if (drag.isPanning) {
                // Keep the point that was grabbed under the pointer
                const dx = drag.x - toDataX(sx);
                const dy = drag.y - toDataY(sy);
                view.x0 += dx;
                view.x1 += dx;
                view.y0 += dy;
                view.y1 += dy;
            }
            draw();
        });

        canvas.addEventListener('pointerup', () => {
            if (!drag) return;
            const {sx, sy, currentX, currentY, isPanning} = drag;
            drag = null;
            // Ignore simple clicks; a flat selection zooms only the time axis
            if (!isPanning && Math.abs(sx - currentX) > 10) {
                const zoomed = {
                    x0: toDataX(Math.min(sx, currentX)), x1: toDataX(Math.max(sx, currentX)),
                    y0: view.y0, y1: view.y1
                };
                if (Math.abs(sy - currentY) > 10) {
                    zoomed.y0 = toDataY(Math.max(sy, currentY));  // y is inverted on screen
                    zoomed.y1 = toDataY(Math.min(sy, currentY));
                }
                Object.assign(view, zoomed);
            }
            draw();
        });

        canvas.addEventListener('pointercancel', () => {
            drag = null;
            draw();
        });

        canvas.addEventListener('dblclick', () => {
            resetView();
            draw();
        });

        document.getElementById('btn-zoom-fit').addEventListener('click', () => {
            fitAmplitude();
            draw();
        });

        document.getElementById('btn-reset').addEventListener('click', () => {
            resetView();
            draw();
        });

        // One checkbox per trace
        for (const trace of traces) {
            const label = document.createElement('label');
            label.className = 'checkbox-item';
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.checked = trace.visible;
            checkbox.addEventListener('change', () => {
                trace.visible = checkbox.checked;
                draw();
            });
            const dot = document.createElement('span');
            dot.className = 'color-dot';
            dot.style.backgroundColor = trace.color;
            label.append(checkbox, dot, document.createTextNode(trace.name));
            document.getElementById('traces-toggle').append(label);
        }

        // Channel selection of multi-channel records
        const channelSelect = document.getElementById('channel-select');
        channelNames.forEach((name, i) => channelSelect.add(new Option(name, i)));
        channelSelect.hidden = channelNames.length < 2;
        channelSelect.addEventListener('change', () => {
            channel = Number(channelSelect.value);
            fitAmplitude();
            draw();
        });

        // Initialize
        resetView();
        window.addEventListener('resize', resizeCanvas);
        resizeCanvas();
    </script>
</body>
</html>
"""


def _to_js_array(samples: np.ndarray) -> str:
    """JavaScript array with 7 significant digits; NaN and infinite samples become null."""
    return "[" + ",".join(format(v, '.7g') if math.isfinite(v) else 'null' for v in samples.tolist()) + "]"


def _to_js_literal(value: Any) -> str:
    """JSON text that can be placed inside a <script> element."""
    return json.dumps(value).replace('<', '\\u003c')


def generate_interactive_html_dashboard(record: SignalRecord, path: str) -> None:
    """
    Generates a standalone interactive HTML dashboard.

    Embeds the entire signal data series, with 7 significant digits, and renders an
    interactive zoomable chart using HTML5 canvas and native JavaScript with drag
    controls. The file works offline.

    Parameters
    ----------
    record : SignalRecord
        The SignalRecord to show, with one or more channels.
    path : str
        Target file path.
    """
    noise_colors = ['#ef4444', '#8b5cf6', '#06b6d4', '#ec4899', '#eab308', '#84cc16']
    traces = [
        ('noisy', "Noisy Signal", '#f59e0b', 1.5, record.noisy),
        ('clean', "Clean Signal", '#10b981', 1.8, record.clean),
    ]
    traces += [
        ('noise', f"Noise: {name}", noise_colors[i % len(noise_colors)], 1.0, component)
        for i, (name, component) in enumerate(record.noise_components.items())
    ]
    # Noise components are hidden at first to avoid clutter
    js_traces = ",\n".join(
        '{"role": "%s", "name": %s, "color": "%s", "width": %s, "visible": %s, "channels": [%s]}' % (
            role, _to_js_literal(name), color, line_width, 'false' if role == 'noise' else 'true',
            ",".join(_to_js_array(channel) for channel in np.atleast_2d(samples))
        )
        for role, name, color, line_width, samples in traces
    )
    is_ecg = record.signal_type.lower() == 'ecg'
    channel_names = _ecg_channel_labels(record) if is_ecg else [f"Channel {i}" for i in range(record.n_channels)]

    values = {
        'GENERATED': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC'),
        'SIGNAL_TYPE': html.escape(record.signal_type.upper()),
        'SAMPLING_RATE': f"{record.fs:g} Hz",
        'DURATION': f"{record.duration_s:.2f} seconds",
        'N_CHANNELS': str(record.n_channels),
        'SNR': f"{record.snr_db:.1f} dB" if record.snr_db is not None else "No Noise Added",
        'TRACES': f"[{js_traces}]",
        'CHANNEL_NAMES': _to_js_literal(channel_names),
        'FS': repr(float(record.fs)),
        'START_TIME': repr(float(record.t[0])),
        'UNIT': _to_js_literal(record.unit),
    }
    page = re.sub(r'__([A-Z_]+?)__', lambda match: values[match.group(1)], _DASHBOARD_TEMPLATE)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(page)
