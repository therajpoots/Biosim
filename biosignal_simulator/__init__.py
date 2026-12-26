from biosignal_simulator._version import __version__
from biosignal_simulator.core import (
    BaseSignal,
    BaseNoiseModel,
    SignalRecord,
    ECGConfig,
    EEGConfig,
    EMGConfig,
    PPGConfig,
    EDAConfig,
    RespConfig,
    GaussianNoiseConfig,
    ColoredNoiseConfig,
    BaselineWanderConfig,
    PowerlineNoiseConfig,
    MotionArtifactConfig,
    ElectrodeNoiseConfig,
    EMGArtifactConfig,
    ImpulseNoiseConfig,
    QuantizationNoiseConfig,
    CrosstalkNoiseConfig,
    SensorDetachmentConfig,
    ElectrodeDisplacementConfig,
    LightLeakageConfig,
    PacketLossConfig,
    ConfigSerializer,
    BenchmarkSuite,
    sweep_config,
    ClinicalPresets
)
from biosignal_simulator.signals import (
    ECGGenerator,
    EEGGenerator,
    EMGGenerator,
    PPGGenerator,
    EDAGenerator,
    RespGenerator,
    make_ppg_normal,
    make_ppg_tachycardia,
    make_ppg_bradycardia,
    make_vpg,
    make_apg,
    make_ppg_motion_artifact,
    make_ppg_light_leakage
)
from biosignal_simulator.noise import (
    GaussianNoise,
    ColoredNoise,
    PinkNoise,
    BrownNoise,
    BlueNoise,
    VioletNoise,
    BaselineWander,
    PowerlineNoise,
    MotionArtifact,
    ElectrodeNoise,
    EMGArtifact,
    ImpulseNoise,
    QuantizationNoise,
    CrosstalkNoise,
    SensorDetachmentNoise,
    ElectrodeDisplacementNoise,
    LightLeakageNoise,
    PacketLossNoise
)
from biosignal_simulator.composer import (
    SignalMixer,
    SNRController,
    CompositeSNRController,
    DynamicSNRController,
    NoiseScheduler,
    StepSchedule,
    RampSchedule,
    PeriodicSchedule,
    SigmoidSchedule,
    StochasticSchedule,
    CompositeSchedule,
    ArtifactInjector
)
from biosignal_simulator.io import BiosignalExporter, BiosignalImporter, save_record, load_record
from biosignal_simulator.utils import (
    validate_signal,
    generate_validation_report_html,
    plot_record,
    plot_psd_comparison,
    plot_noise_characterization,
    plot_snr_sweep,
    plot_filter_response,
    plot_multi_lead_ecg,
    plot_eeg_spectrogram_and_bands,
    plot_emg_fatigue_indicators,
    plot_eda_decomposition,
    generate_interactive_html_dashboard
)

list_generators = BaseSignal.list_generators
get_generator = BaseSignal.get_generator
