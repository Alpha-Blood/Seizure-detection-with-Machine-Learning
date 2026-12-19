"""Protocol-independent serial transport for the streaming detector."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np


class AdcLineDecoder:
    """Decode proposed sequence,ADC-count lines using explicit calibration."""

    def __init__(self, bits: int, reference_v: float, gain: float, offset_v: float,
                 max_frame_bytes: int = 64):
        if not 1 <= bits <= 24 or reference_v <= 0 or gain <= 0 or max_frame_bytes < 1:
            raise ValueError("Valid ADC resolution, reference, gain and frame size are required")
        self.bits, self.reference, self.gain, self.offset = bits, reference_v, gain, offset_v
        self.max_frame_bytes = max_frame_bytes
        self.buffer = b""
        self.previous: int | None = None

    def __call__(self, data: bytes) -> np.ndarray:
        """Retain partial lines and reject malformed or discontinuous samples."""
        self.buffer += data
        lines = self.buffer.split(b"\n")
        self.buffer = lines.pop()
        if len(self.buffer) > self.max_frame_bytes:
            raise ValueError("Serial frame exceeds the configured size")
        samples = []
        for line in lines:
            if len(line) > self.max_frame_bytes:
                raise ValueError("Serial frame exceeds the configured size")
            try:
                sequence, code = (int(part) for part in line.strip().split(b","))
            except (ValueError, TypeError) as exc:
                raise ValueError("Expected sequence,ADC-count serial frame") from exc
            if not 0 <= sequence < 2**32 or not 0 <= code < 2**self.bits:
                raise ValueError("Serial sequence or ADC count out of range")
            if self.previous is not None and sequence != (self.previous + 1) % 2**32:
                raise ValueError("Sample sequence discontinuity; reset the detector before resuming")
            self.previous = sequence
            voltage = (code + 0.5) * self.reference / 2**self.bits
            samples.append((voltage - self.offset) / self.gain * 1e6)
        return np.asarray(samples, dtype=float)


def serial_samples(port: str, baudrate: int, read_bytes: int, timeout_s: float,
                   decoder: Callable[[bytes], np.ndarray]) -> Iterator[np.ndarray]:
    """Yield decoded microvolt samples from a serial connection.

    The supplied stateful decoder must retain partial frames between reads and
    convert device values to microvolts. An empty array means no complete frame.
    """
    if baudrate <= 0 or read_bytes < 1 or timeout_s <= 0:
        raise ValueError("Baud rate, read size and timeout must be positive")
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError("Install the hardware extra to use serial transport") from exc
    with serial.Serial(port, baudrate=baudrate, timeout=timeout_s) as connection:
        while True:
            data = connection.read(read_bytes)
            if data:
                values = np.asarray(decoder(data), dtype=float)
                if values.ndim != 1 or not np.isfinite(values).all():
                    raise ValueError("Decoder must return finite one-dimensional microvolt samples")
                if len(values):
                    yield values
