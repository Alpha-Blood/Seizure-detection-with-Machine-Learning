"""Synthetic tests for streaming equivalence and robustness training."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eegseizure.phase6_data import causal_resample
from eegseizure.postprocess import AlarmTimeline, k_of_n
from eegseizure.preprocess import bandpass_filter, notch_filter
from eegseizure.realtime import CausalFilter, CausalResampler, StreamingDetector, VotingAlarm, chunks
from eegseizure.robustness import augment_signal, quantize, recording_seed
from eegseizure.serial_source import AdcLineDecoder, serial_samples
from eegseizure.record import summarize_recording


def settings() -> dict:
    """Return a small synthetic streaming configuration."""
    return {"target_fs": 250, "bandpass": [0.5, 40], "filter_order": 4, "notch": 50,
            "notch_quality_factor": 30, "window_s": 4, "step_s": 2,
            "phase6": {"resample_half_length_factor": 10, "resample_kaiser_beta": 5,
                       "refractory_s": 60},
            "phase7": {"voting_k": 3, "voting_n": 5}}


@pytest.mark.parametrize("source,target", [(256, 250), (250, 250), (200, 250), (250, 200)])
def test_resampler_chunk_equivalence(source: int, target: int) -> None:
    """Arbitrary chunk boundaries preserve the one-sided FIR output."""
    x = np.random.default_rng(42).normal(size=10003)
    resampler = CausalResampler(source, target, 10, 5)
    pieces = [resampler.process(part) for part in np.array_split(x, 117)]
    actual = np.concatenate(pieces)
    np.testing.assert_allclose(actual, causal_resample(x, source, target, 10, 5), atol=1e-12)
    assert len(resampler.process(np.empty(0))) == 0


def test_filter_and_stream_windows() -> None:
    """Streaming windows match independently filtered causal samples."""
    config = settings()
    x = np.random.default_rng(8).normal(size=256 * 20)
    raw = causal_resample(x, 256, 250, 10, 5)
    filtered = bandpass_filter(raw, 250, 0.5, 40, 4, causal=True)
    filtered = notch_filter(filtered, 250, 50, 30, causal=True)
    filt = CausalFilter(250, [0.5, 40], 4, 50, 30)
    np.testing.assert_allclose(np.concatenate([filt.process(p) for p in np.array_split(raw, 25)]),
                               filtered, atol=1e-12)
    detector = StreamingDetector(256, config, lambda window, fs: float(np.mean(window)), 0.01)
    decisions = [d for part in chunks(x, 256, 0.37) for d in detector.process(part)]
    expected = np.array([filtered[i:i + 1000].mean() for i in range(0, len(filtered) - 999, 500)])
    np.testing.assert_allclose([d.score for d in decisions], expected, atol=1e-12)
    assert [d.start_s for d in decisions] == list(range(0, len(decisions) * 2, 2))


def test_voting_matches_offline_events() -> None:
    """Stateful votes and refractory alarms match the batch evaluator."""
    scores = np.random.default_rng(2).uniform(size=100)
    meta = pd.DataFrame({"patient": "p", "file": "f", "window_start_s": np.arange(100) * 2})
    annotations = pd.DataFrame(columns=["patient", "file", "seizure_start_s", "seizure_end_s"])
    timeline = AlarmTimeline.build(meta, annotations, 4, 2, 10, 60)
    votes = k_of_n(scores, timeline.resets, 0.5, 3, 5)
    alarms = np.zeros(len(scores), bool)
    alarms[timeline.alarm_indices(votes, 60)] = True
    state = VotingAlarm(0.5, 3, 5, 60)
    actual = [state.update(score, i * 2 + 4) for i, score in enumerate(scores)]
    np.testing.assert_array_equal([v for v, _ in actual], votes)
    np.testing.assert_array_equal([a for _, a in actual], alarms)


def test_augmentation_and_adc() -> None:
    """Perturbations are reproducible, causal and optionally quantized."""
    config = {"amplitude_scale_range": [0.8, 1.2], "noise_std_uv": 5,
              "drift_amplitude_uv": 15, "drift_hz": 0.1, "mains_amplitude_uv": 10,
              "mains_hz": 50, "adc_bits": None, "adc_half_range_uv": None}
    x = np.arange(100, dtype=float)
    np.testing.assert_array_equal(augment_signal(x, 250, config, 1), augment_signal(x, 250, config, 1))
    assert recording_seed(1, "a", "b") != recording_seed(1, "a", "c")
    q = quantize(np.array([-20, -10, 0, 10, 20]), 2, 10)
    np.testing.assert_allclose(q, [-10, -10, 10 / 3, 10, 10])
    with pytest.raises(ValueError):
        augment_signal(x, 250, {**config, "adc_bits": 8}, 1)


def test_training_augmentation_is_fold_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the supplied training indices enter the augmented estimator."""
    import eegseizure.phase7 as phase7

    captured = {}
    def fit(name, params, x, y, config):
        """Capture synthetic training data."""
        captured["x"], captured["y"] = x, y
        return object()
    monkeypatch.setattr(phase7, "_fit_model", fit)
    x = np.arange(10)[:, None]
    phase7.fit_variant(x, x + 100, np.arange(10) % 2, np.array([1, 3, 5]), "augmented", {})
    np.testing.assert_array_equal(captured["x"].ravel(), [1, 3, 5, 101, 103, 105])
    np.testing.assert_array_equal(captured["y"], [1, 1, 1, 1, 1, 1])


def test_adc_decoder_frames_and_discontinuities() -> None:
    """Partial frames, counter wrap and ADC conversion are handled explicitly."""
    decoder = AdcLineDecoder(4, 4.0, 2.0, 2.0)
    assert decoder(b"4294967295,").size == 0
    samples = decoder(b"7\n0,8\n1,15\n")
    np.testing.assert_allclose(samples, [-62500, 62500, 937500])
    with pytest.raises(ValueError, match="discontinuity"):
        decoder(b"3,5\n")
    with pytest.raises(ValueError, match="out of range"):
        AdcLineDecoder(4, 4, 1, 0)(b"0,16\n")
    with pytest.raises(ValueError, match="Expected"):
        AdcLineDecoder(4, 4, 1, 0)(b"invalid\n")


def test_serial_transport_uses_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """The transport can be tested without a physical serial port."""
    import sys
    from types import SimpleNamespace

    class FakeSerial:
        """Provide one synthetic serial read."""

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, count):
            return b"0,8\n"

    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=FakeSerial))
    stream = serial_samples("fake", 115200, 256, 1, AdcLineDecoder(4, 4, 2, 2))
    np.testing.assert_allclose(next(stream), [62500])
    stream.close()


def test_sanity_summary_uses_synthetic_signal() -> None:
    """A synthetic alpha tone appears in the alpha-band summary."""
    from eegseizure.config import load_config

    config = load_config()
    t = np.arange(250 * 10) / 250
    summary = summarize_recording(10 * np.sin(2 * np.pi * 10 * t), 250, config)
    assert np.isfinite(summary.to_numpy()).all()
    assert summary["alpha_relative_power"] > summary["beta_relative_power"]
