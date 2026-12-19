// Proposed raw ADC stream for the Arduino UNO R4.
// Each line contains an unsigned sample sequence and a 14-bit ADC count.
#include <Arduino.h>

constexpr unsigned long SAMPLE_RATE_HZ = 250;
constexpr unsigned long BAUD_RATE = 115200;
constexpr unsigned long PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;
constexpr int INPUT_PIN = A0;
constexpr int ADC_BITS = 14;

unsigned long next_sample_us;
uint32_t sequence_number = 0;

void setup() {
  analogReadResolution(ADC_BITS);
  Serial.begin(BAUD_RATE);
  next_sample_us = micros() + PERIOD_US;
}

void loop() {
  unsigned long now = micros();
  long lateness = (long)(now - next_sample_us);
  if (lateness < 0) return;

  // Mark missed sampling slots in the sequence for the receiver to detect.
  unsigned long skipped = (unsigned long)lateness / PERIOD_US;
  sequence_number += skipped;
  next_sample_us += skipped * PERIOD_US;
  int reading = analogRead(INPUT_PIN);
  Serial.print(sequence_number++);
  Serial.print(',');
  Serial.println(reading);
  next_sample_us += PERIOD_US;
}
