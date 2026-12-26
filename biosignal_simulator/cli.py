"""
BioSignal Simulator Command Line Interface (CLI) Suite.

This module provides a command-line interface for the BioSignal Simulator, offering
parameter sweeps, signal validation diagnostics, an interactive configuration wizard,
and plotting utilities.

Subcommands:
  - generate: Generate biosignals from direct arguments or YAML configs.
  - validate: Perform integrity and physiological validation on simulated files.
  - sweep: Execute parameter grid sweeps (e.g. sweeping SNR or heart rate).
  - interactive: Launch a step-by-step terminal configuration wizard.
  - list: Display all available signal generators, noise models, and file formats.
  - plot: Render and save graphs from existing output files.

Errors are written to the standard error stream and end the program with exit code 1,
invalid arguments with exit code 2.
"""

import argparse
import csv
import dataclasses
import json
import os
import sys
import warnings
from typing import Any, Dict, List, NoReturn, Optional, Tuple

import numpy as np

import biosignal_simulator as bss
from biosignal_simulator.core.record import SignalRecord
from biosignal_simulator.io.exporters import SUPPORTED_EXTENSIONS, load_record, save_record
from biosignal_simulator.metrics.distortion import compute_correlation, compute_rmse
from biosignal_simulator.metrics.snr import compute_snr_wideband
from biosignal_simulator.utils.validation import validate_signal, generate_validation_report_html
from biosignal_simulator.utils.visualization import (
    plot_record,
    plot_multi_lead_ecg,
    plot_eeg_spectrogram_and_bands,
    plot_emg_fatigue_indicators,
    plot_eda_decomposition,
    generate_interactive_html_dashboard,
    _check_matplotlib
)

ASCII_BANNER = r"""
========================================================================
   ____  _       _____ _                   _   ____  _
  |  _ \(_)     / ____(_)                 | | |  _ \(_)
  | |_) |_  ___| (___  _  __ _ _ __   __ _| | | |_) |_ _ __ ___
  |  _ <| |/ _ \\___ \| |/ _` | '_ \ / _` | | |  _ <| | '_ ` _ \
  | |_) | | (_) |___) | | (_| | | | | (_| | | | |_) | | | | | | |
  |____/|_|\___/_____/|_|\__, |_| |_|\__,_|_| |____/|_|_| |_| |_|
                          __/ |
                         |___/       BIOPOTENTIAL SIMULATION PLATFORM
========================================================================
"""

# Signal types: configuration class, generator class, description
SIGNAL_TYPES: Dict[str, Tuple[type, type, str]] = {
    'ecg': (bss.ECGConfig, bss.ECGGenerator, "ECG cardiac rhythm engine (arrhythmias, 12 leads, VCG)"),
    'eeg': (bss.EEGConfig, bss.EEGGenerator, "EEG neural oscillations (sleep stages, seizures)"),
    'emg': (bss.EMGConfig, bss.EMGGenerator, "EMG intramuscular & surface (contractions, pathologies, fatigue)"),
    'ppg': (bss.PPGConfig, bss.PPGGenerator, "PPG pulse waveforms (dicrotic wave, VPG/APG derivatives)"),
    'eda': (bss.EDAConfig, bss.EDAGenerator, "EDA electrodermal activity (tonic SCL + phasic SCR)"),
    'resp': (bss.RespConfig, bss.RespGenerator, "Respiration waves (apnea, Biot, Cheyne-Stokes, Kussmaul)"),
}

# Noise types: model class, description
NOISE_TYPES: Dict[str, Tuple[type, str]] = {
    'gaussian': (bss.GaussianNoise, "white Gaussian noise"),
    'colored': (bss.ColoredNoise, "1/f^a noise with a selectable exponent"),
    'pink': (bss.PinkNoise, "1/f noise"),
    'brown': (bss.BrownNoise, "1/f^2 noise"),
    'blue': (bss.BlueNoise, "noise that rises with f"),
    'violet': (bss.VioletNoise, "noise that rises with f^2"),
    'baseline': (bss.BaselineWander, "low-frequency baseline drift and respiratory wander"),
    'powerline': (bss.PowerlineNoise, "50/60 Hz powerline interference + harmonics"),
    'motion': (bss.MotionArtifact, "cable displacement transients & movement artifacts"),
    'electrode': (bss.ElectrodeNoise, "electrode contact noise with popcorn (telegraph) steps"),
    'emg_artifact': (bss.EMGArtifact, "muscle activity bursts"),
    'impulse': (bss.ImpulseNoise, "random spikes"),
    'quantization': (bss.QuantizationNoise, "analog-to-digital converter resolution"),
    'crosstalk': (bss.CrosstalkNoise, "leakage from another biosignal"),
    'sensor_detachment': (bss.SensorDetachmentNoise, "temporary loss of electrode contact"),
    'electrode_displacement': (bss.ElectrodeDisplacementNoise, "baseline steps of shifted electrodes"),
    'light_leakage': (bss.LightLeakageNoise, "ambient light in optical sensors"),
    'packet_loss': (bss.PacketLossNoise, "wireless packet drops (Markov model)"),
}

CARDIAC_RHYTHMS = [
    "normal", "bradycardia", "tachycardia", "afib", "aflutter",
    "pvc", "pac", "vtach", "vfib", "av_block", "wenckebach",
    "complete_av_block", "rbbb", "lbbb", "wpw", "long_qt", "stemi", "ischemia"
]


def print_banner():
    """Print the platform welcome banner."""
    print(ASCII_BANNER)


def _fail(message: str) -> NoReturn:
    """Report an error and end the program."""
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(1)


def _colored(text: str, code: int) -> str:
    """Text with an ANSI colour if the output is a terminal."""
    if sys.stdout.isatty() and 'NO_COLOR' not in os.environ:
        return f"\033[{code}m{text}\033[0m"
    return text


def _create(class_: type, params: Dict[str, Any], label: str) -> Any:
    """Instance of a configuration or noise class, with a readable error for invalid parameters."""
    try:
        return class_(**params)
    except (TypeError, ValueError) as error:
        _fail(f"Invalid {label} settings: {error}")


def _create_generator(signal_type: str, params: Dict[str, Any]) -> Any:
    """Signal generator with the given configuration fields."""
    if signal_type not in SIGNAL_TYPES:
        _fail(f"Unknown or missing signal type '{signal_type}'. Available: {', '.join(SIGNAL_TYPES)}.")
    config_class, generator_class, _ = SIGNAL_TYPES[signal_type]
    return generator_class(_create(config_class, params, signal_type.upper()))


def _create_noise(noise_type: str, params: Dict[str, Any]) -> Any:
    """Noise model with the given configuration fields."""
    if noise_type not in NOISE_TYPES:
        _fail(f"Unknown noise type '{noise_type}'. Available: {', '.join(NOISE_TYPES)}.")
    return _create(NOISE_TYPES[noise_type][0], params, f"'{noise_type}' noise")


def _parse_noise(specs: Optional[List[str]], seed: Optional[int]) -> List[Any]:
    """Noise models from command line entries such as 'powerline' or 'gaussian:15' (type:snr_db)."""
    entries = []
    for i, spec in enumerate(specs or []):
        noise_type, _, snr_text = spec.partition(':')
        model = _create_noise(noise_type.lower(), {} if seed is None else {'seed': seed + 1 + i})
        if not snr_text:
            entries.append(model)
            continue
        try:
            entries.append((model, float(snr_text)))
        except ValueError:
            _fail(f"'{snr_text}' in '{spec}' is not an SNR in dB. Use e.g. {noise_type}:15.")
    return entries


def _load(path: str) -> SignalRecord:
    """Record of a file in any supported format."""
    try:
        return load_record(path)
    except Exception as error:
        _fail(f"Cannot load '{path}': {error}")


def _save(record: SignalRecord, path: str) -> None:
    """Write a record in the format given by the file extension."""
    try:
        save_record(record, path)
    except Exception as error:
        _fail(f"Cannot write '{path}': {error}")


def _mix(generator: Any, noise_models: List[Any], target_snr_db: Optional[float]) -> SignalRecord:
    """Mix signal and noise."""
    try:
        return bss.SignalMixer(
            signal_generator=generator,
            noise_models=noise_models,
            target_snr_db=target_snr_db
        ).mix()
    except Exception as error:
        _fail(f"Cannot mix signal and noise: {error}")


def prompt_user(text: str, default: Any, val_type: type = str, choices: Optional[List[Any]] = None) -> Any:
    """Prompt user for input in interactive mode with type checking and validation."""
    choice_str = f" ({'/'.join(map(str, choices))})" if choices else ""
    default_str = f" [default: {default}]" if default is not None else ""

    while True:
        try:
            inp = input(f"{text}{choice_str}{default_str}: ").strip()
            if not inp:
                if default is not None:
                    return default
                else:
                    print("Error: Input is required.")
                    continue

            # Convert type
            if val_type == bool:
                if inp.lower() in ['y', 'yes', 'true', '1']:
                    return True
                elif inp.lower() in ['n', 'no', 'false', '0']:
                    return False
                else:
                    print("Error: Please enter y or n.")
                    continue
            else:
                converted = val_type(inp)

            # Verify choices
            if choices and converted not in choices:
                print(f"Error: Invalid choice. Select from {choices}.")
                continue

            return converted
        except ValueError:
            print(f"Error: Invalid format. Expected {val_type.__name__}.")


class CliCommandSuite:
    """
    Subcommand execution mapping handler.
    """

    @staticmethod
    def handle_generate(args: argparse.Namespace) -> None:
        """Execute biosignal generation."""
        print_banner()

        if args.config:
            print(f"Loading simulation script from '{args.config}'...")
            CliCommandSuite._run_from_dict(
                CliCommandSuite._read_yaml(args.config), args.output, args.snr, args.seed
            )
            return

        # Direct argument parsing. Options that were not given keep the default of the configuration.
        sig_type = args.type.lower()
        fields = {field.name for field in dataclasses.fields(SIGNAL_TYPES[sig_type][0])}
        params = {'duration_s': args.duration}
        for option, field, value in (
            ('--fs', 'fs', args.fs), ('--hr', 'heart_rate', args.hr), ('--rhythm', 'rhythm', args.rhythm),
            ('--lead-type', 'lead_type', args.lead_type), ('--seed', 'seed', args.seed),
        ):
            if value is None:
                continue
            if field == 'rhythm' and sig_type == 'ecg':
                field = 'rhythm_type'
            if field not in fields:
                _fail(f"{option} does not apply to {sig_type.upper()} signals.")
            params[field] = value

        print(f"Initializing {sig_type.upper()} Signal Generator...")
        generator = _create_generator(sig_type, params)
        noise_models = _parse_noise(args.noise, args.seed)

        print("Synthesizing waveforms and injecting noise contamination...")
        record = _mix(generator, noise_models, args.snr)

        out_path = args.output or "simulated_record.npz"
        print(f"Exporting biopotentials to '{out_path}'...")
        _save(record, out_path)
        print(record)
        print("Signal generation and export completed successfully.")

    @staticmethod
    def _read_yaml(path: str) -> Dict[str, Any]:
        """Dictionary of a YAML configuration file."""
        try:
            import yaml
        except ImportError:
            _fail("PyYAML is required for parsing configuration files. Run `pip install pyyaml`.")
        try:
            with open(path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f)
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
            _fail(f"Cannot read configuration file: {error}")
        if not isinstance(cfg, dict):
            _fail(f"'{path}' does not contain a configuration with the sections signal, noise, mixer and output.")
        return cfg

    @staticmethod
    def _run_from_dict(
        cfg: Dict[str, Any],
        output: Optional[str] = None,
        target_snr_db: Optional[float] = None,
        seed: Optional[int] = None
    ) -> None:
        """
        Run a simulation from a configuration dictionary.

        Sections: `signal` (type, params), `noise` (list of type, params, optional snr_db),
        `mixer` (target_snr_db) and `output` (path). The other arguments replace the
        values of the dictionary.
        """
        def section(parent: Dict[str, Any], name: str, kind: type) -> Any:
            """Entry of the given kind, empty if it is missing."""
            value = parent.get(name)
            if value is None:
                return kind()
            if not isinstance(value, kind):
                _fail(f"'{name}' in the configuration must be a {'list' if kind is list else 'mapping'}.")
            return value

        sig_cfg = section(cfg, 'signal', dict)
        sig_params = dict(section(sig_cfg, 'params', dict))
        if seed is not None:
            sig_params['seed'] = seed
        generator = _create_generator(str(sig_cfg.get('type', '')).lower(), sig_params)

        noise_models = []
        for i, item in enumerate(section(cfg, 'noise', list)):
            if not isinstance(item, dict):
                _fail("Entries of 'noise' in the configuration must have a 'type' and optional 'params'.")
            noise_params = dict(section(item, 'params', dict))
            if seed is not None:
                noise_params['seed'] = seed + 1 + i
            model = _create_noise(str(item.get('type', '')).lower(), noise_params)
            snr_db = item.get('snr_db')
            noise_models.append(model if snr_db is None else (model, snr_db))

        if target_snr_db is None:
            target_snr_db = section(cfg, 'mixer', dict).get('target_snr_db')
        record = _mix(generator, noise_models, target_snr_db)

        out_path = output or section(cfg, 'output', dict).get('path') or 'output.npz'
        _save(record, out_path)
        print(record)
        print(f"Successfully generated and exported signal to '{out_path}'")

    @staticmethod
    def handle_validate(args: argparse.Namespace) -> None:
        """Perform signal diagnostics and validation check."""
        print_banner()
        print(f"Loading signal record for verification: '{args.input}'...")
        record = _load(args.input)
        print("Record loaded successfully. Analyzing waveforms and metrics...")

        signal_type = (args.type or record.signal_type).lower()
        try:
            report = validate_signal(record.noisy, record.fs, signal_type)
        except ValueError as error:
            _fail(f"Cannot analyze the record: {error}")

        # Print CLI summary
        print("\n" + "="*50)
        print("            SIGNAL VALIDATION REPORT")
        print("="*50)
        print(f"Signal Class:       {signal_type.upper()}")
        print(f"Sampling Frequency: {record.fs:g} Hz")
        print(f"Channels:           {record.n_channels}")
        print(f"Total Duration:     {record.duration_s:.2f} s")
        print(f"Total Data Points:  {record.n_samples}")
        print("Overall Status:     " + (_colored("VALID", 92) if report.is_valid else _colored("WARNINGS PENDING", 93)))
        print("-"*50)

        print("Measured Metrics:")
        for k, v in report.metrics.items():
            print(f"  - {k:<28}: {v:.4f}" if isinstance(v, float) else f"  - {k:<28}: {v}")

        print("-"*50)
        print("Active Warnings:")
        for w in report.warnings:
            print(f"  [!] {_colored(w, 93)}")
        if not report.warnings:
            print("  None.")
        if signal_type not in SIGNAL_TYPES:
            print("  The signal type is unknown, so only the signal integrity was checked. Set it with --type.")
        print("="*50 + "\n")

        # Export HTML report if requested
        if args.html:
            print(f"Exporting HTML validation report to '{args.html}'...")
            try:
                generate_validation_report_html(record, report, args.html)
            except OSError as error:
                _fail(f"Cannot write the HTML report: {error}")
            print("HTML report generated successfully.")

    @staticmethod
    def handle_sweep(args: argparse.Namespace) -> None:
        """Run parameter sweep experiments."""
        print_banner()
        print("Initializing Parameter Grid Sweep Experiment...")

        sweep_values = CliCommandSuite._parse_values(args.values)
        sig_type = args.type.lower()
        param_name = {'hr': 'heart_rate'}.get(args.param, args.param)
        fields = [field.name for field in dataclasses.fields(SIGNAL_TYPES[sig_type][0])]
        if param_name != 'snr' and param_name not in fields:
            _fail(f"{sig_type.upper()} has no parameter '{param_name}'. Available: snr, {', '.join(fields)}.")

        print(f"Sweeping '{param_name}' over: {sweep_values}")
        print(f"Signal: {sig_type.upper()}, Noise: {', '.join(args.noise)}")

        columns = ['sweep_value', 'snr_target_db', 'snr_achieved_db', 'rmse', 'correlation']
        rows = []
        for value in sweep_values:
            print(f"  Running simulation step for {param_name} = {value}...")
            params = {'duration_s': args.duration}
            if args.fs is not None:
                params['fs'] = args.fs
            if args.seed is not None:
                params['seed'] = args.seed
            target_snr_db = args.snr
            try:
                if param_name == 'snr':
                    target_snr_db = float(value)
                else:
                    params[param_name] = value
                config_class, generator_class, _ = SIGNAL_TYPES[sig_type]
                record = bss.SignalMixer(
                    signal_generator=generator_class(config_class(**params)),
                    noise_models=_parse_noise(args.noise, args.seed),
                    target_snr_db=target_snr_db
                ).mix()
            except (TypeError, ValueError) as error:
                print(f"    Simulation failed at step {value}: {error}", file=sys.stderr)
                continue

            # Metrics are averaged over the channels
            pairs = list(zip(np.atleast_2d(record.clean), np.atleast_2d(record.noisy)))
            rows.append([
                value,
                target_snr_db,
                float(np.mean([compute_snr_wideband(clean, noisy, record.fs) for clean, noisy in pairs])),
                float(np.mean([compute_rmse(clean, noisy) for clean, noisy in pairs])),
                float(np.mean([compute_correlation(clean, noisy) for clean, noisy in pairs])),
            ])
        if not rows:
            _fail("No simulation step succeeded.")

        # Export stats
        out_csv = args.output or "sweep_results.csv"
        print(f"Sweep completed. Saving experimental metrics to '{out_csv}'...")
        try:
            os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
            with open(out_csv, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                writer.writerows(rows)
        except OSError as error:
            _fail(f"Cannot write '{out_csv}': {error}")

        # Display summary table in CLI
        print("\nSweep summary results:")
        print("".join(f"{name:>17}" for name in columns))
        for row in rows:
            print("".join(f"{cell:>17.6g}" if isinstance(cell, (int, float)) else f"{cell!s:>17}" for cell in row))
        print()

    @staticmethod
    def _parse_values(text: str) -> List[Any]:
        """Sweep values from a JSON list or from values separated by commas."""
        try:
            values = json.loads(text)
        except json.JSONDecodeError:
            def convert(item: str) -> Any:
                try:
                    return float(item)
                except ValueError:
                    return item
            values = [convert(item.strip(' "\'')) for item in text.strip('[] ').split(',')]
        if not isinstance(values, list):
            values = [values]
        if not values or values == ['']:
            _fail("No sweep values given. Provide them as a list, e.g. \"[0, 5, 10, 15, 20]\".")
        return values

    @staticmethod
    def handle_interactive(args: argparse.Namespace) -> None:
        """Launch the step-by-step terminal wizard configuration interface."""
        print_banner()
        print("Welcome to the BioSignal Simulator Wizard!")
        print("Follow the prompts below to configure and run your customized simulation.\n")

        # 1. Signal selection
        sig_type = prompt_user("Select biopotential signal type", "ecg", choices=list(SIGNAL_TYPES))
        sig_params = {
            'fs': prompt_user("Enter sampling rate (Hz)", SIGNAL_TYPES[sig_type][0]().fs, float),
            'duration_s': prompt_user("Enter signal duration (seconds)", 60.0 if sig_type in ("eda", "resp") else 10.0, float),
        }

        if sig_type == "ecg":
            sig_params['heart_rate'] = prompt_user("Enter baseline heart rate (bpm)", 75.0, float)
            if prompt_user("Inject Premature Ventricular Contractions (PVCs)? (y/n)", False, bool):
                sig_params['rhythm_type'] = 'pvc'
        elif sig_type == "eeg":
            sig_params['state'] = prompt_user("Brain state", "relaxed", choices=[
                "active", "relaxed", "n1_sleep", "n2_sleep", "n3_sleep", "rem_sleep", "epileptiform_spikes"
            ])
        elif sig_type == "emg":
            sig_params['contraction_level'] = prompt_user("Contraction level [0-1]", 1.0, float)
            if prompt_user("Simulate muscle fatigue? (y/n)", False, bool):
                sig_params['pathology'] = 'fatigue'
        elif sig_type == "ppg":
            sig_params['heart_rate'] = prompt_user("Heart rate/pulse rate baseline (bpm)", 75.0, float)
        elif sig_type == "eda":
            sig_params['event_rate_hz'] = prompt_user("Skin conductance response peaks per minute", 3.0, float) / 60.0
        elif sig_type == "resp":
            sig_params['resp_rate_hz'] = prompt_user("Baseline respiration rate (breaths/min)", 15.0, float) / 60.0

        # 2. Noise selection
        print("\n--- Noise Models Selection ---")
        noise_models = []
        noise_types = ["gaussian", "colored", "baseline", "powerline", "motion", "electrode", "emg_artifact", "sensor_detachment"]
        for n_t in noise_types:
            if prompt_user(f"Add {n_t.replace('_', ' ')} noise model? (y/n)", False, bool):
                noise_params = {}
                if n_t == "colored":
                    noise_params['exponent'] = prompt_user("Select spectral decay exponent (1=pink, 2=brownian)", 1.0, float)
                noise_models.append(_create_noise(n_t, noise_params))

        # SNR
        target_snr = None
        if noise_models and prompt_user("Scale noise to a target SNR ratio? (y/n)", True, bool):
            target_snr = prompt_user("Enter target wideband SNR (dB)", 15.0, float)

        # 3. Output exporter
        print("\n--- Output Configuration ---")
        extensions = {'npz': '.npz', 'csv': '.csv', 'hdf5': '.hdf5', 'edf': '.edf', 'wfdb': '.hea', 'mat': '.mat', 'json': '.json'}
        out_format = prompt_user("Choose export format", "npz", choices=list(extensions))
        extension = extensions[out_format]
        out_filename = prompt_user("Enter target filename", f"wizard_sim_{sig_type}{extension}")
        if not out_filename.lower().endswith(extension):
            out_filename += extension

        # Mix and synthesize
        print("\nSynthesizing waveforms according to specifications...")
        record = _mix(_create_generator(sig_type, sig_params), noise_models, target_snr)
        _save(record, out_filename)
        print(f"\n[+] Success! Signal exported to '{out_filename}'.")

        # Generate companion validation report and interactive dashboard next to the record
        base_path = out_filename[:-len(extension)]
        report_name = f"{base_path}_validation.html"
        print(f"Generating validation report: '{report_name}'...")
        report = validate_signal(record.noisy, record.fs, record.signal_type)
        generate_validation_report_html(record, report, report_name)

        dashboard_name = f"{base_path}_dashboard.html"
        print(f"Generating interactive dashboard: '{dashboard_name}'...")
        generate_interactive_html_dashboard(record, dashboard_name)

        print("\nWizard completed. Open HTML dashboards to view zoomable wave traces.")

    @staticmethod
    def handle_list(args: argparse.Namespace) -> None:
        """List all available signal generators, noise models, and file formats."""
        print_banner()
        print("="*60)
        print("          PLATFORM ALGORITHMS & CAPABILITIES")
        print("="*60)
        print("Signal Waveform Generators:")
        for name, (_, _, description) in SIGNAL_TYPES.items():
            print(f"  - {name:<22}: {description}")
        print("-"*60)
        print("Cardiac Rhythms (ECG):")
        for start in range(0, len(CARDIAC_RHYTHMS), 6):
            print("  " + ", ".join(CARDIAC_RHYTHMS[start:start + 6]))
        print("-"*60)
        print("Noise Contaminations & Artifacts:")
        for name, (_, description) in NOISE_TYPES.items():
            print(f"  - {name:<22}: {description}")
        print("-"*60)
        print("File Formats (validate and plot read them as well):")
        for name, description in (
            ('.npz', "compressed NumPy archive"),
            ('.csv', "text table with metadata in header comments"),
            ('.h5, .hdf5', "HDF5 with gzip compression"),
            ('.edf', "European Data Format"),
            ('.hea, .dat', "WFDB (PhysioNet) format 16"),
            ('.mat', "MATLAB struct"),
            ('.json, .json.gz', "JSON text"),
        ):
            print(f"  - {name:<22}: {description}")
        print("="*60 + "\n")

    @staticmethod
    def handle_plot(args: argparse.Namespace) -> None:
        """Render and save signal figures."""
        print_banner()
        print(f"Loading '{args.input}' for visualization...")
        record = _load(args.input)
        style = args.style.lower()
        print(f"Rendering graphic using visualization style: '{style}'...")

        if style == "dashboard":
            out_path = args.output or "interactive_dashboard.html"
            if not out_path.lower().endswith(('.html', '.htm')):
                out_path = os.path.splitext(out_path)[0] + ".html"
            print(f"Exporting self-contained interactive dashboard to '{out_path}'...")
            try:
                generate_interactive_html_dashboard(record, out_path)
            except OSError as error:
                _fail(f"Cannot write '{out_path}': {error}")
            print("Dashboard generated successfully.")
            return

        out_path = args.output or "signal_plot.png"
        plot_functions = {
            "standard": plot_record,
            "ecg-12": plot_multi_lead_ecg,
            "eeg-bands": plot_eeg_spectrogram_and_bands,
            "emg-fatigue": plot_emg_fatigue_indicators,
            "eda-decomp": plot_eda_decomposition,
        }
        try:
            plt = _check_matplotlib()
            plt.switch_backend("Agg")  # Figures are only saved, which works without a display
            fig = plot_functions[style](record)
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
        except (ImportError, OSError, ValueError) as error:
            _fail(f"Cannot create the plot: {error}")
        print(f"Successfully saved rendered graphic to '{out_path}'")


def _build_parser() -> argparse.ArgumentParser:
    """Parser with all subcommands."""
    parser = argparse.ArgumentParser(prog="biosignal-sim", description="BioSignal Platform CLI Engine")
    parser.add_argument("--version", action="version", version=f"biosignal-simulator {bss.__version__}")
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")
    signal_types = list(SIGNAL_TYPES)
    formats = ", ".join(SUPPORTED_EXTENSIONS)
    fs_help = "Sampling frequency in Hz (default: depends on the signal, e.g. 500 for ECG and 2000 for EMG)"
    noise_help = (
        "Contamination models as type or type:snr_db, e.g. gaussian:15 powerline. "
        "Run 'biosignal-sim list' for all types"
    )

    # 1. generate subparser
    parser_gen = subparsers.add_parser("generate", help="Synthesize clean and contaminated physiological waveforms")
    parser_gen.add_argument("--type", "-t", default="ecg", choices=signal_types, help="Signal class type")
    parser_gen.add_argument("--fs", "-f", type=float, help=fs_help)
    parser_gen.add_argument("--duration", "-d", default=10.0, type=float, help="Signal length (seconds)")
    parser_gen.add_argument("--hr", type=float, help="Heart rate of ECG and pulse rate of PPG (default: 75 bpm)")
    parser_gen.add_argument("--rhythm", "-r", choices=CARDIAC_RHYTHMS, help="Cardiac rhythm / arrhythmia type of ECG; PPG has normal and afib (default: normal)")
    parser_gen.add_argument("--lead-type", choices=["single", "12lead", "vcg"], help="ECG leads (default: single, lead II)")
    parser_gen.add_argument("--noise", "-n", nargs="+", help=noise_help)
    parser_gen.add_argument("--snr", type=float, help="Target SNR of the sum of all additive noises (dB)")
    parser_gen.add_argument("--seed", type=int, help="Seed for reproducible signals and noise")
    parser_gen.add_argument("--output", "-o", help=f"Target output file path (default: simulated_record.npz). Formats: {formats}")
    parser_gen.add_argument("--config", "-c", help="Path to YAML script configuration file. It replaces all options except --output, --snr and --seed")

    # 2. validate subparser
    parser_val = subparsers.add_parser("validate", help="Execute signal integrity and biological verification")
    parser_val.add_argument("input", help="Simulated data file path to validate")
    parser_val.add_argument("--type", "-t", choices=signal_types, help="Override biological type class")
    parser_val.add_argument("--html", help="Generate companion styled HTML quality validation report")

    # 3. sweep subparser
    parser_swp = subparsers.add_parser("sweep", help="Perform parameter grid sweep experiments")
    parser_swp.add_argument("--type", "-t", default="ecg", choices=signal_types, help="Signal class type")
    parser_swp.add_argument("--param", "-p", default="heart_rate", help="Parameter to sweep: snr or a field of the signal configuration (e.g. heart_rate)")
    parser_swp.add_argument("--values", "-v", default="[60, 80, 100, 120]", help="List of values, e.g. \"[60, 80, 100]\" or normal,afib,pvc")
    parser_swp.add_argument("--fs", "-f", type=float, help=fs_help)
    parser_swp.add_argument("--duration", "-d", default=5.0, type=float, help="Signal length (seconds)")
    parser_swp.add_argument("--noise", "-n", nargs="+", default=["gaussian"], help=noise_help)
    parser_swp.add_argument("--snr", default=15.0, type=float, help="Target SNR if the SNR is not swept (default: 15 dB)")
    parser_swp.add_argument("--seed", type=int, help="Seed for reproducible signals and noise")
    parser_swp.add_argument("--output", "-o", help="Target CSV output stats file path (default: sweep_results.csv)")

    # 4. interactive subparser
    subparsers.add_parser("interactive", help="Start terminal setup wizard")

    # 5. list subparser
    subparsers.add_parser("list", help="Print all signal classes, noise models, and file formats")

    # 6. plot subparser
    parser_plt = subparsers.add_parser("plot", help="Generate and save visual signal diagnostics")
    parser_plt.add_argument("input", help="Simulated record data path")
    parser_plt.add_argument("--output", "-o", help="Output file path (e.g. plot.png)")
    parser_plt.add_argument("--style", "-s", default="standard", choices=["standard", "ecg-12", "eeg-bands", "emg-fatigue", "eda-decomp", "dashboard"], help="Graphic template layout")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    """
    CLI subcommands routing and parsing entryway.

    Parameters
    ----------
    argv : Optional[List[str]]
        Arguments without the program name (default: those of the command line).
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Help routing if empty parameters
    if args.command is None:
        parser.print_help()
        sys.exit(0)

    # Command handlers mapping
    handlers = {
        "generate": CliCommandSuite.handle_generate,
        "validate": CliCommandSuite.handle_validate,
        "sweep": CliCommandSuite.handle_sweep,
        "interactive": CliCommandSuite.handle_interactive,
        "list": CliCommandSuite.handle_list,
        "plot": CliCommandSuite.handle_plot
    }
    with warnings.catch_warnings():
        warnings.showwarning = lambda message, *_: print(f"Warning: {message}", file=sys.stderr)
        try:
            handlers[args.command](args)
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
