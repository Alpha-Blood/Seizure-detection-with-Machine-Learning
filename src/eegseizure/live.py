"""Run the proposed UNO R4 serial stream after calibrating the BioAmp."""

from __future__ import annotations

import joblib
from collections.abc import Iterator

from eegseizure.config import load_config
from eegseizure.realtime import Decision
from eegseizure.serial_source import AdcLineDecoder
from eegseizure.simulate import run_serial


def live_decisions(config_path: str = "config.yaml") -> Iterator[Decision]:
    """Yield decisions using the configured port and measured calibration."""
    config = load_config(config_path)
    hardware = config["phase7"]["hardware"]
    required = ("port", "gain", "offset_v")
    if any(hardware[key] is None for key in required):
        raise ValueError("Set the serial port and measured BioAmp gain and offset_v before live use")
    decoder = AdcLineDecoder(int(hardware["adc_bits"]), float(hardware["adc_reference_v"]),
                             float(hardware["gain"]), float(hardware["offset_v"]))
    bundle = joblib.load(config["phase7"]["model_file"])
    yield from run_serial(str(hardware["port"]), int(hardware["baud_rate"]), float(hardware["sample_fs"]),
                          int(hardware["read_bytes"]), float(hardware["timeout_s"]), decoder, bundle)


if __name__ == "__main__":
    for decision in live_decisions():
        print(f"{decision.decision_s:.1f}s score={decision.score:.3f} alarm={decision.alarm}", flush=True)
