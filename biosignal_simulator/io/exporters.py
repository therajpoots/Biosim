"""
BioSignal Simulator Input/Output (I/O) Engine.

This module provides utilities to export and import physiological signals and their
corresponding metadata. It supports compressed NumPy archives, pandas DataFrames,
formatted CSV files, structured HDF5, European Data Format (EDF) binary files,
PhysioNet WFDB binary/header pairs, MATLAB workspace files, and raw/compressed JSON.

NumPy, HDF5, MATLAB, CSV and JSON files keep a record exactly, with all parameters. EDF and
WFDB store 16-bit (or 12-bit) integers and only the most important metadata.

================================================================================
EDF (European Data Format) File Structure:
================================================================================
Header Record:
- 8 bytes   : ASCII version of data format (always "0       ")
- 80 bytes  : Local patient identification
- 80 bytes  : Local recording identification
- 8 bytes   : Start date of recording (dd.mm.yy)
- 8 bytes   : Start time of recording (hh.mm.ss)
- 8 bytes   : Number of bytes in header record
- 44 bytes  : Reserved
- 8 bytes   : Number of data records (-1 if unknown)
- 8 bytes   : Duration of a data record in seconds
- 4 bytes   : Number of signals (ns) in data record
Signal Headers (256 bytes per signal):
- 16 bytes  : Label (e.g. "ECG Lead I")
- 80 bytes  : Transducer type
- 8 bytes   : Physical dimension (e.g. "uV" or "mV")
- 8 bytes   : Physical minimum (e.g. "-5.0")
- 8 bytes   : Physical maximum (e.g. "5.0")
- 8 bytes   : Digital minimum (e.g. "-32768")
- 8 bytes   : Digital maximum (e.g. "32767")
- 80 bytes  : Prefiltering
- 8 bytes   : Number of samples in each data record
- 32 bytes  : Reserved
Data Records:
- Interleaved blocks containing 16-bit 2's complement integers for each signal.

================================================================================
WFDB (PhysioNet Waveform Database) File Structure:
================================================================================
Header File (.hea):
- ASCII file describing signal names, formats, gains, baseline offsets, etc.
- One line per signal: file format gain(baseline)/unit resolution zero first checksum 0 name
Binary File (.dat):
- Format 16: Interleaved 16-bit 2's complement integers.
- Format 212: Three bytes represent two 12-bit samples (little-endian packed nibbles).
The most negative integer of both formats marks a missing sample.

Mathematical Quantization Scaling:
For scaling a physical signal $x[n]$ to digital integer $d[n]$:
$$d[n] = d_{\\text{min}} + \\text{round}\\left( \\frac{x[n] - x_{\\text{phys,min}}}{x_{\\text{phys,max}} - x_{\\text{phys,min}}} \\times (d_{\\text{max}} - d_{\\text{min}}) \\right)$$
For reconstruction back to physical scale:
$$\\hat{x}[n] = x_{\\text{phys,min}} + \\frac{d[n] - d_{\\text{min}}}{d_{\\text{max}} - d_{\\text{min}}} \\times (x_{\\text{phys,max}} - x_{\\text{phys,min}})$$
"""

import datetime
import gzip
import json
import math
import os
import re
import warnings
from fractions import Fraction
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from biosignal_simulator.core.record import SignalRecord, to_serializable


# =====================================================================
# Helpers shared by the formats
# =====================================================================

class _Channel(NamedTuple):
    """One channel of a record in a format that stores a flat list of signals."""
    role: str  # 'clean', 'noisy' or 'noise'
    component: str  # Name of the noise component, empty for the other roles
    index: Optional[int]  # Channel number, None for single-channel records
    samples: np.ndarray

    @property
    def label(self) -> str:
        """Compact name, e.g. 'CLEAN', 'NOISY_CH3' or 'N_GaussianNoise_CH0'."""
        name = f"N_{self.component}" if self.role == 'noise' else self.role.upper()
        if self.index is not None:
            return f"{name}_CH{self.index}"
        # A component name that itself ends in a channel number needs an explicit one
        return f"{name}_CH0" if re.search(r'_CH\d+$', name, flags=re.IGNORECASE) else name


def _list_channels(record: SignalRecord, include_noise: bool = True) -> List[_Channel]:
    """All channels of a record: clean, noisy, then the noise components."""
    groups = [('clean', '', record.clean), ('noisy', '', record.noisy)]
    if include_noise:
        groups += [('noise', name, component) for name, component in record.noise_components.items()]

    channels = []
    for role, component, samples in groups:
        if samples.ndim == 1:
            channels.append(_Channel(role, component, None, samples))
        else:
            channels += [_Channel(role, component, c, channel) for c, channel in enumerate(samples)]
    return channels


def _stack_channels(channels: List[_Channel]) -> np.ndarray:
    """Join channels in the order of their numbers; a single one gives a 1-D array."""
    ordered = sorted(channels, key=lambda channel: channel.index or 0)
    return ordered[0].samples if len(ordered) == 1 else np.stack([channel.samples for channel in ordered])


def _record_from_channels(channels: List[_Channel], fs: float, signal_type: str, **fields: Any) -> SignalRecord:
    """
    Build a record from a flat list of channels.

    Files from other sources have neither clean nor noisy channels; their signals are
    used for both.
    """
    groups: Dict[Tuple[str, str], List[_Channel]] = {}
    for channel in channels:
        groups.setdefault((channel.role, channel.component), []).append(channel)

    clean = _stack_channels(groups[('clean', '')]) if ('clean', '') in groups else None
    noisy = _stack_channels(groups[('noisy', '')]) if ('noisy', '') in groups else None
    if clean is None and noisy is None:
        clean = noisy = _stack_channels(groups[('recorded', '')])
    elif clean is None:
        clean = noisy.copy()
    elif noisy is None:
        noisy = clean.copy()

    return SignalRecord(
        signal_type=signal_type,
        fs=fs,
        t=np.arange(clean.shape[-1]) / fs,
        clean=clean,
        noisy=noisy,
        noise_components={
            component: _stack_channels(members)
            for (role, component), members in groups.items() if role == 'noise'
        },
        **fields
    )


def _measured_snr_db(clean: np.ndarray, noisy: np.ndarray) -> Optional[float]:
    """SNR of a stored record; None if both signals are the same."""
    p_signal = np.mean(np.square(clean))
    p_noise = np.mean(np.square(noisy - clean))
    if p_signal <= 0.0 or p_noise <= 0.0:
        return None
    return float(10.0 * np.log10(p_signal / p_noise))


def _metadata_dict(record: SignalRecord) -> Dict[str, Any]:
    """Everything of a record except the arrays, as plain JSON types."""
    return to_serializable({
        'signal_type': record.signal_type,
        'fs': record.fs,
        'snr_db': record.snr_db,
        'target_snr_db': record.target_snr_db,
        'signal_params': record.signal_params,
        'noise_params': record.noise_params,
        'metadata': record.metadata,
        'uuid': record._metadata_obj.uuid,
        'timestamp': record._metadata_obj.timestamp,
    })


def _record_from_arrays(
    t: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    noise_components: Dict[str, np.ndarray],
    metadata: Dict[str, Any]
) -> SignalRecord:
    """Rebuild a record from its arrays and the dictionary written by `_metadata_dict`."""
    return SignalRecord.from_dict({
        'signal_type': 'unknown',
        **{key: value for key, value in metadata.items() if value is not None},
        't': t,
        'clean': clean,
        'noisy': noisy,
        'noise_components': noise_components,
    })


def _prepare_directory(path: str) -> None:
    """Create the parent directory of an output file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def _guess_signal_type(labels: List[str]) -> str:
    """Deduce the signal type from channel names, including common clinical ones."""
    ecg_leads = {'MLI', 'MLII', 'MLIII', 'I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'}
    aliases = {'PLETH': 'ppg', 'GSR': 'eda'}
    for label in labels:
        for word in re.split(r'[^A-Za-z0-9]+', label):
            if word.lower() in ('ecg', 'eeg', 'emg', 'ppg', 'eda', 'resp'):
                return word.lower()
            if word.upper() in ecg_leads:
                return 'ecg'
            if word.upper() in aliases:
                return aliases[word.upper()]
    return 'unknown'


# =====================================================================
# European Data Format
# =====================================================================

_EDF_DIGITAL_MIN, _EDF_DIGITAL_MAX = -32768, 32767


def _edf_text(text: str, width: int) -> bytes:
    """Left-aligned ASCII field of fixed width; other characters become spaces."""
    ascii_only = "".join(c if 32 <= ord(c) < 127 else " " for c in str(text))
    return f"{ascii_only:<{width}}"[:width].encode('ascii')


def _edf_limit(value: float, upward: bool) -> str:
    """
    Text of a physical limit within the 8 characters that EDF allows.

    It is rounded away from the signal, so that no sample lies outside the limits. The
    decimal notation is preferred, because not every EDF reader accepts exponents.
    """
    round_outward = math.ceil if upward else math.floor
    for decimals in range(6, -1, -1):
        text = f"{round_outward(value * 10.0 ** decimals) / 10.0 ** decimals:.{decimals}f}"
        if len(text) <= 8:
            if abs(float(text) - value) <= 1e-3 * abs(value):
                return text
            break

    exponent = math.floor(math.log10(abs(value)))
    for decimals in range(3, -1, -1):
        mantissa = round_outward(value * 10.0 ** (decimals - exponent)) / 10.0 ** decimals
        text = f"{mantissa * 10.0 ** exponent:.{decimals}E}"
        if len(text) <= 8:
            return text
    raise ValueError(f"The amplitude {value} cannot be stored in an EDF header.")


def _edf_block(fs: float, requested_duration_s: float, n_signals: int) -> Tuple[int, str]:
    """
    Samples per data record and the text of its duration.

    The sampling rate of an EDF file is the ratio of the two, so the duration is changed
    if the requested one does not give the exact rate, e.g. to 10 s for 33.3 Hz.
    """
    def duration_text(duration: float) -> str:
        texts = (f"{duration:.{digits}g}" for digits in range(8, 0, -1))
        return next(text for text in texts if len(text) <= 8)

    n_samples = int(np.round(requested_duration_s * fs))
    if n_samples <= 0:
        raise ValueError("Record duration is too small for sampling rate.")
    text = duration_text(n_samples / fs)
    if np.isclose(n_samples / float(text), fs, rtol=1e-12):
        return n_samples, text

    ratio = Fraction(fs).limit_denominator(60)
    n_exact = ratio.numerator * max(1, round(requested_duration_s / ratio.denominator))
    if np.isclose(float(ratio), fs, rtol=1e-12) and n_exact * n_signals * 2 <= 10_000_000:
        return n_exact, duration_text(n_exact / fs)
    return n_samples, text


def _write_edf(
    path: str,
    channels: List[_Channel],
    record: SignalRecord,
    record_duration_s: float,
    patient_id: str,
    recording_id: str
) -> None:
    """Write channels of a record as EDF signals."""
    n_samples = len(record.t)
    samples_per_block, duration = _edf_block(record.fs, record_duration_s, len(channels))
    n_blocks = -(-n_samples // samples_per_block)

    fields: Dict[str, List[bytes]] = {name: [] for name in (
        'label', 'transducer', 'dimension', 'physical_min', 'physical_max',
        'digital_min', 'digital_max', 'prefilter', 'samples', 'reserved'
    )}
    digital = np.empty((len(channels), n_blocks, samples_per_block), dtype='<i2')
    for i, channel in enumerate(channels):
        if not np.all(np.isfinite(channel.samples)):
            raise ValueError(f"EDF cannot store the NaN or infinite values of '{channel.label}'.")

        low, high = float(np.min(channel.samples)), float(np.max(channel.samples))
        if high - low <= 1e-9 * max(abs(low), abs(high)):
            low, high = low - 0.5, low + 0.5  # Constant signal
        low_text, high_text = _edf_limit(low, upward=False), _edf_limit(high, upward=True)

        # Scale with the limits as they are written, so readers get the same amplitudes
        low, high = float(low_text), float(high_text)
        steps = _EDF_DIGITAL_MAX - _EDF_DIGITAL_MIN
        codes = np.round((channel.samples - low) / (high - low) * steps) + _EDF_DIGITAL_MIN
        codes = np.clip(codes, _EDF_DIGITAL_MIN, _EDF_DIGITAL_MAX)
        digital[i] = np.pad(codes, (0, n_blocks * samples_per_block - n_samples), mode='edge').reshape(n_blocks, -1)

        prefix = "" if channel.role == 'noise' else f"{record.signal_type.upper()} "
        index = "" if channel.index is None else channel.index
        fields['label'].append(_edf_text(prefix + channel.label, 16))
        fields['transducer'].append(_edf_text(f"BioSim;{channel.role};{channel.component};{index}", 80))
        fields['dimension'].append(_edf_text(record.unit, 8))
        fields['physical_min'].append(_edf_text(low_text, 8))
        fields['physical_max'].append(_edf_text(high_text, 8))
        fields['digital_min'].append(_edf_text(str(_EDF_DIGITAL_MIN), 8))
        fields['digital_max'].append(_edf_text(str(_EDF_DIGITAL_MAX), 8))
        fields['prefilter'].append(_edf_text("None", 80))
        fields['samples'].append(_edf_text(str(samples_per_block), 8))
        fields['reserved'].append(_edf_text("", 32))

    now = datetime.datetime.now(datetime.timezone.utc)
    header = b"".join([
        _edf_text("0", 8),
        _edf_text(patient_id, 80),
        _edf_text(recording_id, 80),
        _edf_text(now.strftime("%d.%m.%y"), 8),
        _edf_text(now.strftime("%H.%M.%S"), 8),
        _edf_text(str(256 * (1 + len(channels))), 8),
        # The last data record is filled up; the true length and exact rate are kept here
        _edf_text(f"BioSim n={n_samples} fs={record.fs:.12g}", 44),
        _edf_text(str(n_blocks), 8),
        _edf_text(duration, 8),
        _edf_text(str(len(channels)), 4),
    ] + [b"".join(values) for values in fields.values()])

    _prepare_directory(path)
    with open(path, 'wb') as f:
        f.write(header)
        f.write(digital.transpose(1, 0, 2).tobytes())


# =====================================================================
# PhysioNet WFDB
# =====================================================================

def _pack_212(samples: np.ndarray) -> bytes:
    """Pack 12-bit integers: two samples in three bytes, the last pair filled with zero."""
    if len(samples) % 2:
        samples = np.append(samples, 0)
    codes = (samples & 0xFFF).reshape(-1, 2)
    packed = np.empty((len(codes), 3), dtype=np.uint8)
    packed[:, 0] = codes[:, 0] & 0xFF
    packed[:, 1] = (codes[:, 0] >> 8) | ((codes[:, 1] >> 8) << 4)
    packed[:, 2] = codes[:, 1] & 0xFF
    return packed.tobytes()


def _unpack_212(content: bytes) -> np.ndarray:
    """Inverse of `_pack_212`."""
    content += bytes(-len(content) % 3)
    triples = np.frombuffer(content, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    codes = np.empty((len(triples), 2), dtype=np.int32)
    codes[:, 0] = triples[:, 0] | ((triples[:, 1] & 0x0F) << 8)
    codes[:, 1] = triples[:, 2] | ((triples[:, 1] >> 4) << 8)
    return np.where(codes >= 2048, codes - 4096, codes).ravel()


# Decoder and code of a missing sample for each supported storage format
_WFDB_FORMATS: Dict[int, Tuple[Callable[[bytes], np.ndarray], int]] = {
    16: (lambda content: np.frombuffer(content[:len(content) // 2 * 2], '<i2').astype(np.int32), -32768),
    32: (lambda content: np.frombuffer(content[:len(content) // 4 * 4], '<i4').astype(np.int64), -2 ** 31),
    61: (lambda content: np.frombuffer(content[:len(content) // 2 * 2], '>i2').astype(np.int32), -32768),
    80: (lambda content: np.frombuffer(content, np.uint8).astype(np.int32) - 128, -128),
    212: (_unpack_212, -2048),
}


def _wfdb_base_path(path: str) -> str:
    """Record path without the extension .hea or .dat."""
    path = os.fspath(path)
    root, extension = os.path.splitext(path)
    return root if extension.lower() in ('.hea', '.dat') else path


def _parse_wfdb_gain(text: str) -> Tuple[float, Optional[int], bool]:
    """
    Read a gain field as (gain, baseline, is_legacy).

    The standard form is `200(1024)/mV`. BioSignal Simulator up to version 0.1.3 wrote
    `200(mV)/1024`, which only its own importer understands.
    """
    legacy = re.fullmatch(r'([-+.\deE]+)\([^)\d-][^)]*\)/(-?\d+)', text)
    if legacy:
        return float(legacy.group(1)), int(legacy.group(2)), True
    standard = re.fullmatch(r'([-+.\deE]+)(?:\((-?\d+)\))?(?:/\S+)?', text)
    if not standard:
        raise ValueError(f"Cannot read the gain '{text}' of the WFDB header.")
    gain = float(standard.group(1))
    baseline = int(standard.group(2)) if standard.group(2) is not None else None
    return gain if gain != 0.0 else 200.0, baseline, False  # 0 means 'not calibrated', by default 200


def _parse_channel_label(label: str) -> Tuple[str, str, Optional[int]]:
    """Read (role, component, channel index) from a label such as 'NOISY_CH3' or 'N_Drift_CH0'."""
    match = re.fullmatch(r'(.*?)(?:_CH(\d+))?', label.strip(), flags=re.IGNORECASE)
    name = match.group(1)
    index = int(match.group(2)) if match.group(2) else None
    if name.upper().startswith('N_'):
        return 'noise', name[2:], index
    for role in ('clean', 'noisy'):
        if role in name.lower():
            return role, '', index
    return 'recorded', '', index


class BiosignalExporter:
    """
    Signal exporter supporting clinical binary and structured text formats.
    """

    @staticmethod
    def export_numpy(record: SignalRecord, path: str) -> None:
        """
        Export SignalRecord as a compressed NumPy archive (.npz).

        The arrays are `t`, `clean`, `noisy` and one per noise component under its own name;
        `metadata_json` holds the parameters.

        Parameters
        ----------
        record : SignalRecord
            The signal record object to export.
        path : str
            Target file path. NumPy appends '.npz' if it is missing.

        Raises
        ------
        ValueError
            If a noise component has the name of one of the other arrays.
        """
        reserved = {'t', 'clean', 'noisy', 'metadata_json', 'file'} & set(record.noise_components)
        if reserved:
            raise ValueError(f"Noise components cannot be named {sorted(reserved)} in a NumPy archive.")

        path = os.fspath(path)
        _prepare_directory(path)
        np.savez_compressed(
            path,
            t=record.t,
            clean=record.clean,
            noisy=record.noisy,
            metadata_json=json.dumps(_metadata_dict(record)),
            **record.noise_components
        )

    @staticmethod
    def export_dataframe(
        record: SignalRecord,
        column_prefix: str = "",
        include_time_index: bool = True,
        absolute_time: bool = False,
        start_datetime: Optional[datetime.datetime] = None
    ) -> object:
        """
        Convert SignalRecord to a pandas DataFrame.

        Parameters
        ----------
        record : SignalRecord
            The signal record object to convert.
        column_prefix : str
            Optional prefix for signal column names.
        include_time_index : bool
            If True, assigns time as index. Otherwise, time is a regular column.
        absolute_time : bool
            If True, generates absolute timestamps instead of relative seconds.
        start_datetime : datetime.datetime
            The reference datetime for absolute timestamps. Defaults to UTC now.

        Returns
        -------
        pd.DataFrame
            Columns `clean`, `noisy` and `noise_<component>`, with the suffix `_ch<number>`
            for multi-channel records.

        Raises
        ------
        ImportError
            If pandas is not installed.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "pandas is required for DataFrame export. Install it with `pip install pandas`."
            )

        data = {}
        for channel in _list_channels(record):
            name = f"noise_{channel.component}" if channel.role == 'noise' else channel.role
            suffix = "" if channel.index is None else f"_ch{channel.index}"
            data[f"{column_prefix}{name}{suffix}"] = channel.samples
        df = pd.DataFrame(data)

        if absolute_time:
            start = start_datetime or datetime.datetime.now(datetime.timezone.utc)
            time_name, time_values = 'timestamp', start + pd.to_timedelta(record.t, unit='s')
        else:
            time_name, time_values = 'time_s', record.t

        if include_time_index:
            df.index = pd.Index(time_values, name=time_name)
        else:
            df.insert(0, time_name, time_values)
        return df

    @staticmethod
    def export_csv(
        record: SignalRecord,
        path: str,
        delimiter: str = ",",
        timestamp_format: str = "relative",
        start_datetime: Optional[datetime.datetime] = None,
        write_header_comments: bool = True
    ) -> None:
        """
        Export SignalRecord to a CSV file with clinical metadata embedded in comments.

        Parameters
        ----------
        record : SignalRecord
            SignalRecord to export.
        path : str
            CSV output file path.
        delimiter : str
            Delimiter symbol (e.g. "," or ";").
        timestamp_format : str
            Either "relative" (seconds) or "absolute" (ISO 8601).
        start_datetime : Optional[datetime.datetime]
            Starting time for absolute timestamp calculations.
        write_header_comments : bool
            If True, prefixes the file with JSON-formatted metadata comments.
        """
        if timestamp_format.lower() not in ("relative", "absolute"):
            raise ValueError(f"timestamp_format must be 'relative' or 'absolute', got '{timestamp_format}'.")
        df = BiosignalExporter.export_dataframe(
            record=record,
            include_time_index=True,
            absolute_time=timestamp_format.lower() == "absolute",
            start_datetime=start_datetime
        )

        _prepare_directory(path)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            if write_header_comments:
                metadata = _metadata_dict(record)
                metadata['export_time'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                f.write(f"# Metadata: {json.dumps(metadata)}\n")
            df.to_csv(f, sep=delimiter)

    @staticmethod
    def export_hdf5(
        record: SignalRecord,
        path: str,
        compression: Optional[str] = "gzip",
        compression_opts: int = 4
    ) -> None:
        """
        Export SignalRecord to a structured HDF5 file with compression.

        Parameters
        ----------
        record : SignalRecord
            SignalRecord to export.
        path : str
            HDF5 file path.
        compression : Optional[str]
            Compression filter name ("gzip", "lzf", "szip"), or None.
        compression_opts : int
            Compression strength (1 to 9) of "gzip"; the other filters do not use it.
        """
        try:
            import h5py
        except ImportError:
            raise ImportError(
                "h5py is required for HDF5 export. Install it with `pip install h5py`."
            )

        filters: Dict[str, Any] = {'compression': compression}
        if compression == 'gzip':
            filters['compression_opts'] = compression_opts

        def add_array(group: Any, name: str, values: np.ndarray) -> None:
            # Chunks of whole channels for 1-D data, of 1000 samples of all channels otherwise
            n_samples = values.shape[-1]
            chunks = (min(10000, n_samples),) if values.ndim == 1 else (len(values), min(1000, n_samples))
            group.create_dataset(name, data=values, chunks=chunks, **filters)

        _prepare_directory(path)
        with h5py.File(path, 'w') as f:
            # Global Attributes
            f.attrs['file_format'] = "BioSignalSimulator_HDF5"
            f.attrs['fs'] = record.fs
            f.attrs['signal_type'] = record.signal_type
            f.attrs['snr_db'] = record.snr_db if record.snr_db is not None else float('nan')
            f.attrs['export_timestamp'] = datetime.datetime.now(datetime.timezone.utc).isoformat()

            signal_group = f.create_group('signal')
            add_array(signal_group, 't', record.t)
            add_array(signal_group, 'clean', record.clean)
            add_array(signal_group, 'noisy', record.noisy)

            noise_group = f.create_group('noise')
            noise_group.attrs['component_order'] = json.dumps(list(record.noise_components))
            for name, component in record.noise_components.items():
                add_array(noise_group.create_group(name), 'samples', component)

            # Parameter subtrees, and everything together for the importer
            metadata = _metadata_dict(record)
            metadata_group = f.create_group('metadata')
            metadata_group.create_dataset('signal_params', data=json.dumps(metadata['signal_params']))
            metadata_group.create_dataset('noise_params', data=json.dumps(metadata['noise_params']))
            metadata_group.create_dataset('custom_meta', data=json.dumps(metadata['metadata']))
            metadata_group.create_dataset('record_info', data=json.dumps(metadata))

    @staticmethod
    def export_edf(
        record: SignalRecord,
        path: str,
        record_duration_s: float = 1.0,
        patient_id: str = "Patient_01",
        recording_id: str = "Recording_01"
    ) -> None:
        """
        Export a SignalRecord to a European Data Format (EDF) file.

        All clean, noisy and noise channels are stored with 16 bits over the range of the
        channel. The last data record is filled with the final value; the importer of this
        library removes the filling again.

        Parameters
        ----------
        record : SignalRecord
            The signal record object to export.
        path : str
            The output EDF file path.
        record_duration_s : float
            Duration of an EDF record block in seconds. Default is 1.0 s. It is extended if
            the sampling rate has no whole number of samples in it.
        patient_id : str
            EDF Local Patient Identification (max 80 chars).
        recording_id : str
            EDF Local Recording Identification (max 80 chars).
        """
        _write_edf(path, _list_channels(record), record, record_duration_s, patient_id, recording_id)

    @staticmethod
    def export_edf_lite(record: SignalRecord, path: str, use_clean: bool = False) -> None:
        """
        Export only the first channel of the clean or noisy signal to an EDF file.

        Parameters
        ----------
        record : SignalRecord
            The signal record object to export.
        path : str
            The output EDF file path.
        use_clean : bool
            If True, exports the clean signal. Otherwise, exports the noisy signal.
        """
        samples = np.atleast_2d(record.clean if use_clean else record.noisy)[0]
        channel = _Channel('clean' if use_clean else 'noisy', '', None, samples)
        _write_edf(path, [channel], record, 1.0, "PatientX", "RecordX")

    @staticmethod
    def export_wfdb(
        record: SignalRecord,
        path: str,
        format_code: int = 16,
        include_noise: bool = True
    ) -> None:
        """
        Export a SignalRecord to PhysioNet WFDB format (.hea & .dat files).

        Supports Format 16 (16-bit 2's complement) and Format 212 (packed 12-bit).

        Parameters
        ----------
        record : SignalRecord
            SignalRecord to export.
        path : str
            The base file path without extension (e.g. "data/rec_001").
        format_code : int
            WFDB binary format code (16 or 212).
        include_noise : bool
            If True, the noise components are stored after the clean and noisy channels.
        """
        if format_code not in (16, 212):
            raise ValueError("Supported WFDB formats: 16 and 212.")

        path = _wfdb_base_path(path)
        name = os.path.basename(path)
        if re.search(r'\s', name):
            raise ValueError(f"WFDB record names cannot contain spaces: '{name}'.")
        if not re.fullmatch(r'[\w-]+', name, flags=re.ASCII):
            warnings.warn(
                f"The WFDB record name '{name}' has characters other than letters, digits, '_' and '-'; "
                "other WFDB software may not open it.",
                UserWarning,
                stacklevel=2,
            )

        # The most negative code means 'missing sample' and stays free
        resolution = 16 if format_code == 16 else 12
        code_max = 2 ** (resolution - 1) - 1
        unit = "NU" if record.unit == "a.u." else record.unit  # Normalized units

        channels = _list_channels(record, include_noise)
        codes = np.empty((len(channels), len(record.t)), dtype=np.int32)
        header = [f"{name} {len(channels)} {record.fs:.10g} {len(record.t)}"]
        for i, channel in enumerate(channels):
            valid = np.isfinite(channel.samples)
            low, high = (np.min(channel.samples[valid]), np.max(channel.samples[valid])) if np.any(valid) else (0.0, 0.0)
            if high - low <= 1e-9 * max(abs(low), abs(high)):
                low, high = low - 0.5, high + 0.5  # Constant signal

            # Scale with the gain as it is written, so readers get the same amplitudes
            gain_text = f"{2 * code_max / (high - low):.10g}"
            baseline = int(np.round(-code_max - low * float(gain_text)))
            scaled = np.clip(np.round(np.where(valid, channel.samples, 0.0) * float(gain_text) + baseline), -code_max, code_max)
            codes[i] = np.where(valid, scaled, -code_max - 1)

            checksum = int(np.sum(codes[i], dtype=np.int64)) & 0xFFFF
            checksum -= 0x10000 if checksum >= 0x8000 else 0
            header.append(
                f"{name}.dat {format_code} {gain_text}({baseline})/{unit} {resolution} 0 "
                f"{codes[i, 0]} {checksum} 0 {channel.label}"
            )

        header.append(f"# signal_type: {record.signal_type}")
        if record.target_snr_db is not None:
            header.append(f"# target_snr_db: {to_serializable(record.target_snr_db)}")

        _prepare_directory(path)
        interleaved = codes.T.ravel()
        with open(f"{path}.dat", 'wb') as f:
            f.write(interleaved.astype('<i2').tobytes() if format_code == 16 else _pack_212(interleaved))
        with open(f"{path}.hea", 'w', encoding='ascii', errors='replace', newline='\n') as f:
            f.write("\n".join(header) + "\n")

    @staticmethod
    def export_mat(record: SignalRecord, path: str) -> None:
        """
        Export SignalRecord variables into a MATLAB Workspace struct file.

        Parameters
        ----------
        record : SignalRecord
            SignalRecord to export.
        path : str
            MATLAB output path.
        """
        from scipy.io import savemat

        # Component names become field names, which MATLAB restricts to letters, digits and '_'
        fields: Dict[str, np.ndarray] = {}
        for name, component in record.noise_components.items():
            field = re.sub(r'\W', '_', name, flags=re.ASCII)
            field = field if field[:1].isalpha() else f"n{field}"
            while field in fields:
                field += "_"
            fields[field] = component

        metadata = _metadata_dict(record)
        record_struct = {
            't': record.t,
            'clean': record.clean,
            'noisy': record.noisy,
            'fs': record.fs,
            'signal_type': record.signal_type,
            'snr_db': record.snr_db if record.snr_db is not None else -999.0,
            'noise_components': fields,
            'noise_component_names': json.dumps(list(record.noise_components)),
            'signal_params': json.dumps(metadata['signal_params']),
            'noise_params': json.dumps(metadata['noise_params']),
            'custom_metadata': json.dumps(metadata['metadata']),
            'record_info': json.dumps(metadata),
        }

        _prepare_directory(path)
        savemat(path, {'record': record_struct}, long_field_names=True)

    @staticmethod
    def export_json(
        record: SignalRecord,
        path: str,
        indent: Optional[int] = 4,
        compress: bool = False
    ) -> None:
        """
        Serialize SignalRecord values and configuration dictionaries to JSON.

        Parameters
        ----------
        record : SignalRecord
            SignalRecord to serialize.
        path : str
            JSON target path.
        indent : Optional[int]
            Indentation level for formatting.
        compress : bool
            If True, saves as compressed GZIP format. Paths ending in '.gz' are always
            compressed.
        """
        path = os.fspath(path)
        _prepare_directory(path)
        open_file = gzip.open if compress or path.endswith('.gz') else open
        with open_file(path, 'wt', encoding='utf-8') as f:
            json.dump(record.to_dict(), f, indent=indent)


class BiosignalImporter:
    """
    Signal importer to load SignalRecord objects back from saved formats.

    EDF, WFDB and CSV files from other sources are accepted as well. Their channels are
    used as both the clean and the noisy signal.
    """

    @staticmethod
    def import_numpy(path: str) -> SignalRecord:
        """
        Import a SignalRecord from a compressed NumPy archive (.npz).

        Parameters
        ----------
        path : str
            Path to the NumPy archive.

        Returns
        -------
        SignalRecord
            The reconstructed SignalRecord.
        """
        path = os.fspath(path)
        if not os.path.exists(path) and os.path.exists(f"{path}.npz"):
            path = f"{path}.npz"

        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        metadata = json.loads(str(arrays.pop('metadata_json')))
        return _record_from_arrays(
            arrays.pop('t'), arrays.pop('clean'), arrays.pop('noisy'), arrays, metadata
        )

    @staticmethod
    def import_csv(path: str, delimiter: str = ",") -> SignalRecord:
        """
        Import a SignalRecord from a CSV file, parsing embedded JSON comment headers.

        Without such a header, the sampling rate follows from the time column (`time_s`,
        `timestamp` or the first column). Columns that are not named like those of
        `export_csv` are read as channels of a recorded signal.

        Parameters
        ----------
        path : str
            The CSV file path.
        delimiter : str
            Separator used in the CSV.

        Returns
        -------
        SignalRecord
            The reconstructed SignalRecord.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "pandas is required for CSV import. Install it with `pip install pandas`."
            )

        # Metadata from the header lines beginning with '#'
        metadata: Dict[str, Any] = {}
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.startswith('#'):
                    break
                text = line.lstrip('#').strip()
                try:
                    parsed = json.loads(text[len("Metadata:"):] if text.startswith("Metadata:") else text)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    metadata = parsed
                    break

        # Read the numbers exactly, which is the default from pandas 3.1 on
        pandas_version = tuple(int(part) for part in pd.__version__.split('.')[:2])
        options = {'float_precision': 'round_trip'} if pandas_version < (3, 1) else {}
        df = pd.read_csv(path, sep=delimiter, comment='#', **options)

        # Time in seconds from the start; absolute timestamps are stored as text
        time_column = next((name for name in ('time_s', 'timestamp') if name in df.columns), df.columns[0])
        if pd.api.types.is_numeric_dtype(df[time_column]):
            t = df[time_column].to_numpy(dtype=np.float64)
        else:
            timestamps = pd.DatetimeIndex([pd.Timestamp(text) for text in df[time_column]])
            t = np.asarray((timestamps - timestamps[0]).total_seconds(), dtype=np.float64)

        if metadata.get('fs') is None:
            spacing = (t[-1] - t[0]) / (len(t) - 1) if len(t) > 1 else 0.0
            metadata['fs'] = float(f"{1.0 / spacing:.9g}") if spacing > 0.0 else 250.0

        channels = []
        for column in df.columns:
            if column == time_column or not pd.api.types.is_numeric_dtype(df[column]):
                continue
            samples = df[column].to_numpy(dtype=np.float64)
            match = re.fullmatch(r'(clean|noisy|noise)(?:_(.+))?', column)
            role, rest = (match.group(1), match.group(2) or '') if match else ('recorded', '')
            channel_number = re.search(r'(?:^|_)ch(\d+)$', rest)
            index = None
            # A single-channel record has a plain 'clean' column; '_ch1' then belongs to a name
            if channel_number and 'clean' not in df.columns:
                index = int(channel_number.group(1))
                rest = rest[:channel_number.start()]
            channels.append(_Channel(role, rest if role == 'noise' else '', index, samples))
        if not channels:
            raise ValueError(f"The file {path} has no numeric signal column.")

        signals = _record_from_channels(channels, metadata['fs'], 'unknown')
        return _record_from_arrays(t, signals.clean, signals.noisy, signals.noise_components, metadata)

    @staticmethod
    def import_hdf5(path: str) -> SignalRecord:
        """
        Import a SignalRecord from an HDF5 archive.

        Parameters
        ----------
        path : str
            The HDF5 file path.

        Returns
        -------
        SignalRecord
            The reconstructed SignalRecord.
        """
        try:
            import h5py
        except ImportError:
            raise ImportError(
                "h5py is required for HDF5 import. Install it with `pip install h5py`."
            )

        with h5py.File(path, 'r') as f:
            def read_json(name: str) -> Any:
                return json.loads(f[f'metadata/{name}'][()]) if f'metadata/{name}' in f else {}

            metadata = {
                'signal_params': read_json('signal_params'),
                'noise_params': read_json('noise_params'),
                'metadata': read_json('custom_meta'),
                **read_json('record_info'),
                'fs': float(f.attrs['fs']),
                'signal_type': str(f.attrs['signal_type']),
                'snr_db': None if np.isnan(f.attrs['snr_db']) else float(f.attrs['snr_db']),
            }
            noise_group = f['noise']
            names = json.loads(noise_group.attrs['component_order']) if 'component_order' in noise_group.attrs else list(noise_group)
            noise_components = {
                name: (noise_group[name] if isinstance(noise_group[name], h5py.Dataset) else noise_group[name]['samples'])[:]
                for name in names
            }
            return _record_from_arrays(
                f['signal/t'][:], f['signal/clean'][:], f['signal/noisy'][:], noise_components, metadata
            )

    @staticmethod
    def import_edf(path: str) -> SignalRecord:
        """
        Import and reconstruct a SignalRecord from a European Data Format (EDF) file.

        Parameters
        ----------
        path : str
            The binary EDF file path.

        Returns
        -------
        SignalRecord
            Reconstructed SignalRecord. Parameters of the simulation are not part of an EDF
            file; the SNR is measured from the stored signals.
        """
        with open(path, 'rb') as f:
            content = f.read()
        if len(content) < 256 or content[:8].strip() != b'0':
            raise ValueError(f"The file {path} is not an EDF file.")

        position = 0

        def read(width: int) -> str:
            nonlocal position
            position += width
            return content[position - width:position].decode('latin-1').strip()

        read(8 + 80 + 80 + 8 + 8)  # Version, patient, recording, date and time
        header_length = int(read(8))
        reserved = read(44)
        n_blocks = int(read(8))
        block_duration = float(read(8))
        n_signals = int(read(4))
        if len(content) < header_length:
            raise ValueError(f"The header of the EDF file {path} is incomplete.")

        labels = [read(16) for _ in range(n_signals)]
        transducers = [read(80) for _ in range(n_signals)]
        for _ in range(n_signals):
            read(8)  # Physical dimension
        physical_min = [float(read(8)) for _ in range(n_signals)]
        physical_max = [float(read(8)) for _ in range(n_signals)]
        digital_min = [float(read(8)) for _ in range(n_signals)]
        digital_max = [float(read(8)) for _ in range(n_signals)]
        for _ in range(n_signals):
            read(80)  # Prefiltering
        samples_per_block = [int(read(8)) for _ in range(n_signals)]

        block_length = sum(samples_per_block)
        digital = np.frombuffer(content[header_length:len(content) - (len(content) - header_length) % 2], dtype='<i2')
        n_complete = len(digital) // max(block_length, 1)
        if n_blocks > n_complete:
            warnings.warn(f"The EDF file {path} is truncated: {n_complete} of {n_blocks} data records.", stacklevel=2)
        if n_blocks < 0:
            n_blocks = n_complete  # -1 stands for an unknown number
        n_blocks = min(n_blocks, n_complete)
        blocks = digital[:n_blocks * block_length].reshape(n_blocks, block_length)

        # Length and exact rate, noted by the exporter of this library
        note = re.search(r'n=(\d+) fs=(\S+)', reserved)

        channels: List[_Channel] = []
        used_labels: List[str] = []
        reference = None
        starts = np.concatenate(([0], np.cumsum(samples_per_block)))
        for i, label in enumerate(labels):
            if 'EDF ANNOTATIONS' in label.upper():
                continue
            reference = reference if reference is not None else i
            if samples_per_block[i] != samples_per_block[reference]:
                warnings.warn(f"Signal '{label}' is skipped: its sampling rate differs from '{labels[reference]}'.", stacklevel=2)
                continue

            codes = blocks[:, starts[i]:starts[i + 1]].ravel().astype(np.float64)
            scale = (physical_max[i] - physical_min[i]) / (digital_max[i] - digital_min[i])
            samples = physical_min[i] + (codes - digital_min[i]) * scale
            if note:
                samples = samples[:int(note.group(1))]

            tag = re.fullmatch(r'BioSim;(clean|noisy|noise);(.*);(\d*)', transducers[i])
            if tag:
                role, component, index = tag.group(1), tag.group(2), int(tag.group(3)) if tag.group(3) else None
            else:
                role, component, index = _parse_channel_label(label)
                component = component.lower()  # Labels of version 0.1.3 are in capitals
            channels.append(_Channel(role, component, index, samples))
            used_labels.append(label)
        if not channels:
            raise ValueError(f"The EDF file {path} contains no signal.")

        fs = float(note.group(2)) if note else samples_per_block[reference] / block_duration
        record = _record_from_channels(channels, fs, _guess_signal_type(used_labels))
        record.snr_db = _measured_snr_db(record.clean, record.noisy)
        return record

    @staticmethod
    def import_wfdb(path: str) -> SignalRecord:
        """
        Import a SignalRecord from a PhysioNet WFDB format (.hea & .dat files).

        Reads single-segment records in the formats 16, 32, 61, 80 and 212, e.g. those of
        the MIT-BIH databases. Missing samples become NaN.

        Parameters
        ----------
        path : str
            Base file path without extension (e.g. "data/rec_001").

        Returns
        -------
        SignalRecord
            Reconstructed SignalRecord.
        """
        path = _wfdb_base_path(path)
        if not os.path.exists(f"{path}.hea"):
            raise FileNotFoundError("Header (.hea) or Data (.dat) file is missing.")

        with open(f"{path}.hea", 'r', encoding='latin-1') as f:
            lines = [line.strip() for line in f if line.strip()]
        comments = [line[1:].strip() for line in lines if line.startswith('#')]
        lines = [line for line in lines if not line.startswith('#')]

        # First line: record_name n_signals fs n_samples [starttime] [startdate]
        fields = lines[0].split()
        if '/' in fields[0]:
            raise NotImplementedError("Multi-segment WFDB records are not supported.")
        n_signals = int(fields[1])
        fs = float(re.split(r'[/(]', fields[2])[0]) if len(fields) > 2 else 250.0
        n_samples = int(fields[3]) if len(fields) > 3 else 0

        # Signal lines, grouped by the file that holds the samples
        files: Dict[str, List[Dict[str, Any]]] = {}
        signals = []
        for i, line in enumerate(lines[1:n_signals + 1]):
            fields = line.split(maxsplit=8)
            storage = re.fullmatch(r'(\d+)(?:x(\d+))?(?::(\d+))?(?:\+(\d+))?', fields[1])
            if not storage or int(storage.group(2) or 1) != 1 or int(storage.group(3) or 0) != 0:
                raise NotImplementedError(f"WFDB Format {fields[1]} is not supported.")
            gain, baseline, is_legacy = _parse_wfdb_gain(fields[2]) if len(fields) > 2 else (200.0, None, False)
            if baseline is None:
                baseline = int(fields[4]) if len(fields) > 4 else 0  # The ADC zero by default
            signal = {
                'format': int(storage.group(1)),
                'offset': int(storage.group(4) or 0),
                'gain': gain,
                'baseline': baseline,
                'is_legacy': is_legacy,
                'label': fields[8].strip() if len(fields) > 8 else f"CH{i}",
            }
            signals.append(signal)
            files.setdefault(fields[0], []).append(signal)

        for file_name, members in files.items():
            sample_path = os.path.join(os.path.dirname(path), file_name)
            if not os.path.exists(sample_path):
                sample_path = f"{path}.dat"  # The record was renamed
            if not os.path.exists(sample_path):
                raise FileNotFoundError("Header (.hea) or Data (.dat) file is missing.")
            storage_format = members[0]['format']
            if storage_format not in _WFDB_FORMATS:
                raise NotImplementedError(f"WFDB Format {storage_format} is not supported.")

            decode, missing_code = _WFDB_FORMATS[storage_format]
            with open(sample_path, 'rb') as f:
                f.seek(members[0]['offset'])
                codes = decode(f.read())
            n_frames = len(codes) // len(members)
            if n_samples and n_frames < n_samples:
                warnings.warn(f"WFDB binary file is truncated: {n_frames} of {n_samples} samples.", stacklevel=2)
            n_frames = min(n_frames, n_samples) if n_samples else n_frames
            codes = codes[:n_frames * len(members)].reshape(n_frames, len(members))
            for column, signal in zip(codes.T, members):
                samples = (column - signal['baseline']) / signal['gain']
                if not signal['is_legacy']:
                    samples = np.where(column == missing_code, np.nan, samples)
                signal['samples'] = samples

        shortest = min(len(signal['samples']) for signal in signals)
        channels = [
            _Channel(*_parse_channel_label(signal['label']), signal['samples'][:shortest]) for signal in signals
        ]
        noted_type = next((text.split(':', 1)[1].strip() for text in comments if text.startswith('signal_type:')), None)
        record = _record_from_channels(
            channels, fs, noted_type or _guess_signal_type([signal['label'] for signal in signals])
        )
        record.snr_db = _measured_snr_db(record.clean, record.noisy)
        return record

    @staticmethod
    def import_mat(path: str) -> SignalRecord:
        """
        Import a SignalRecord from a MATLAB Workspace workspace struct file (.mat).

        Parameters
        ----------
        path : str
            MATLAB file path.

        Returns
        -------
        SignalRecord
            Reconstructed SignalRecord.
        """
        from scipy.io import loadmat

        content = loadmat(path)
        if 'record' not in content:
            raise KeyError("MATLAB workspace file does not contain 'record' structure.")
        struct = content['record'][0, 0]
        names = struct.dtype.names

        def read_json(name: str, default: Any) -> Any:
            return json.loads(str(struct[name][0])) if name in names and struct[name].size else default

        t = struct['t'].ravel()

        def read_array(values: np.ndarray) -> np.ndarray:
            """Channels in rows; MATLAB users often store them in columns."""
            if values.shape[-1] != len(t) and values.shape[0] == len(t):
                values = values.T
            return values[0] if len(values) == 1 else values

        snr_db = float(struct['snr_db'][0, 0])
        metadata = {
            'signal_params': read_json('signal_params', {}),
            'noise_params': read_json('noise_params', {}),
            'metadata': read_json('custom_metadata', {}),
            **read_json('record_info', {}),
            'fs': float(struct['fs'][0, 0]),
            'signal_type': str(struct['signal_type'][0]),
            'snr_db': None if snr_db == -999.0 else snr_db,
        }

        # An empty struct has no fields at all
        components = struct['noise_components']
        fields = (components.dtype.names or ()) if components.size else ()
        original_names = read_json('noise_component_names', list(fields))
        return _record_from_arrays(
            t,
            read_array(struct['clean']),
            read_array(struct['noisy']),
            {name: read_array(components[0, 0][field]) for name, field in zip(original_names, fields)},
            metadata
        )

    @staticmethod
    def import_json(path: str, compressed: bool = False) -> SignalRecord:
        """
        Import and reconstruct a SignalRecord from a JSON file.

        Parameters
        ----------
        path : str
            JSON target path.
        compressed : bool
            Not needed any more: gzip files are recognised by their content.

        Returns
        -------
        SignalRecord
            Reconstructed SignalRecord.
        """
        with open(path, 'rb') as f:
            content = f.read()
        if content[:2] == b'\x1f\x8b':
            content = gzip.decompress(content)
        return SignalRecord.from_dict(json.loads(content.decode('utf-8')))


# =====================================================================
# Format selection by file extension
# =====================================================================

_WRITERS: Dict[str, Callable[..., None]] = {
    '.npz': BiosignalExporter.export_numpy,
    '.csv': BiosignalExporter.export_csv,
    '.h5': BiosignalExporter.export_hdf5,
    '.hdf5': BiosignalExporter.export_hdf5,
    '.edf': BiosignalExporter.export_edf,
    '.mat': BiosignalExporter.export_mat,
    '.json': BiosignalExporter.export_json,
    '.json.gz': BiosignalExporter.export_json,
    '.hea': BiosignalExporter.export_wfdb,
    '.dat': BiosignalExporter.export_wfdb,
}
_READERS: Dict[str, Callable[..., SignalRecord]] = {
    '.npz': BiosignalImporter.import_numpy,
    '.csv': BiosignalImporter.import_csv,
    '.h5': BiosignalImporter.import_hdf5,
    '.hdf5': BiosignalImporter.import_hdf5,
    '.edf': BiosignalImporter.import_edf,
    '.mat': BiosignalImporter.import_mat,
    '.json': BiosignalImporter.import_json,
    '.json.gz': BiosignalImporter.import_json,
    '.hea': BiosignalImporter.import_wfdb,
    '.dat': BiosignalImporter.import_wfdb,
}

#: File extensions understood by `save_record` and `load_record`
SUPPORTED_EXTENSIONS = tuple(_WRITERS)


def _select_by_extension(path: str, table: Dict[str, Callable[..., Any]]) -> Callable[..., Any]:
    """Look up the function for a file name."""
    name = os.fspath(path).lower()
    for extension in sorted(table, key=len, reverse=True):
        if name.endswith(extension):
            return table[extension]
    raise ValueError(
        f"Cannot tell the file format of '{path}'. Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}."
    )


def save_record(record: SignalRecord, path: str, **options: Any) -> None:
    """
    Write a record in the format given by the file extension.

    Parameters
    ----------
    record : SignalRecord
        Record to write.
    path : str
        Target path ending in one of `SUPPORTED_EXTENSIONS`. '.hea' or '.dat' writes both
        files of a WFDB record.
    **options :
        Passed on to the exporter, e.g. `format_code=212` for WFDB.
    """
    _select_by_extension(path, _WRITERS)(record, path, **options)


def load_record(path: str, **options: Any) -> SignalRecord:
    """
    Read a record in the format given by the file extension.

    Parameters
    ----------
    path : str
        Source path ending in one of `SUPPORTED_EXTENSIONS`.
    **options :
        Passed on to the importer, e.g. `delimiter=';'` for CSV.

    Returns
    -------
    SignalRecord
        The loaded record.
    """
    return _select_by_extension(path, _READERS)(path, **options)
