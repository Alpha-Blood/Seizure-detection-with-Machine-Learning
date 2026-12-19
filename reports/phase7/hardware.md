# Hardware integration status

The target is an Arduino UNO R4 with the BioAmp EXG Pill. Upside Down Labs recommends the R4 for its 14-bit ADC and describes the Pill as a configurable, single-channel analog front end. Its gain can be changed, so the input-referred microvolt conversion needs calibration. [BioAmp EXG Pill documentation](https://docs.upsidedownlabs.tech/hardware/bioamp/bioamp-exg-pill/index.html)

Arduino documents a 10-bit default and up to 14-bit ADC resolution on the UNO R4 Minima. The proposed sketch explicitly requests 14 bits. The configured 5 V reference is nominal and needs verification for the actual board and reference setting. [Arduino ADC resolution guide](https://docs.arduino.cc/tutorials/uno-r4-minima/adc-resolution), [Arduino UNO R4 Minima manual](https://docs.arduino.cc/tutorials/uno-r4-minima/cheat-sheet/)

## Proposed stream

The included sketch emits one `sequence,adc_count` line per sample at a nominal 250 Hz over 115200 baud USB serial. Sequence gaps stop the receiver so a discontinuous signal cannot silently enter the detector. This protocol is untested on the physical board. The vendor's EEG firmware is a separate implementation. [Upside Down Labs EEG firmware](https://docs.upsidedownlabs.tech/software/bioamp/brain-bioamp-arduino-firmware/index.html)

Set the port, measured gain and output offset in `phase7.hardware` before running the live reader. The decoder assumes a linear gain and uses the ADC bin midpoint. Confirm the actual sample rate, reference, gain, offset and clipping on the assembled system. The synthetic ADC quantisation option remains unset until the input-referred range is known.

## Safety and outstanding checks

Use the institution's approved electrical-safety and human-participant procedures with a qualified supervisor before attaching electrodes. A prototype and USB connection require an appropriate isolation assessment. Do not connect a person to an unassessed mains-connected setup. The vendor also advises disconnecting the laptop charger during acquisition. Battery operation alone does not establish electrical safety.

Physical acquisition, calibration, eye-blink/jaw-clench/eyes-closed checks and live serial verification remain pending. Healthy recordings can check signal quality and artefacts. They cannot validate seizure detection.
