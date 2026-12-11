// AI Corti: ESP32 DevKit or Arduino Uno + MAX30102 + Grove GSR, USB 115200 baud.
// Install "SparkFun MAX3010x Pulse and Proximity Sensor Library" in Arduino IDE.
// MAX30105 is the library's class name; it also supports MAX30102 (not MAX30100).
#include <Arduino.h>
#include <Wire.h>
#include <MAX30105.h>
#include <math.h>

#if defined(ARDUINO_ARCH_AVR)
// Arduino Uno: MAX30102 SDA->A4, SCL->A5, VIN->5V; Grove GSR SIG->A0, VCC->5V.
// Grove on 5V + the Uno's 10-bit ADC at 5V is exactly Seeed's reference setup.
const int GSR_PIN = A0;
#else
// Defaults for a classic ESP32 DevKit. Check/change these for your actual board.
const int SDA_PIN = 21, SCL_PIN = 22, GSR_PIN = 34;
const float GSR_SUPPLY_MV = 3300.0f; // Measure actual Grove supply for calibration.
#endif
const float GSR_CALIBRATION_10BIT = 538.0f; // No-contact value (2026-12-11, pot set, straps off); see LIVE_CAPTURE.md.
// NOT resistor-checked: no 100k/1M on hand (2026-12-11). Expect raw ~363 with 100k, ~517 with 1M.
const bool GSR_CALIBRATION_VERIFIED = true; // Verify with known resistors first.
const byte LED_CURRENT = 0x1F; // Adjust for signal strength; keep fixed during sessions.
const uint32_t MIN_IR_CONTACT = 10000; // Initial heuristic; tune with your module.
const uint32_t PULSE_MAX = 262143; // 18-bit MAX30102 ADC at pulse width 411 us.
MAX30105 pulseSensor;
bool sensorReady = false, capturing = false;
uint32_t sequence = 0, originUs = 0, lastCheckUs = 0, prevUs = 0;
float prevIr = NAN;
bool havePrev = false;
const uint32_t GRID_US = 10000; // Exact 100 Hz output, timed by the board's crystal.

bool calibrated() {
  return GSR_CALIBRATION_VERIFIED && isfinite(GSR_CALIBRATION_10BIT)
         && GSR_CALIBRATION_10BIT > 0 && GSR_CALIBRATION_10BIT < 1023;
}

float gsrMicrosiemens(float reading) {
  // Seeed's equation, using equivalent 10-bit counts at the supply reference.
  // https://wiki.seeedstudio.com/Grove-GSR_Sensor/
  if (!calibrated() || reading <= 0 || reading >= GSR_CALIBRATION_10BIT) return NAN;
  const float resistance = ((1024.0f + 2.0f * reading) * 10000.0f)
                           / (GSR_CALIBRATION_10BIT - reading);
  return resistance > 0 ? 1000000.0f / resistance : NAN;
}

void setup() {
  Serial.begin(115200);
#if defined(ARDUINO_ARCH_AVR)
  Wire.begin();
  Wire.setWireTimeout(25000, true); // AVR Wire otherwise hangs forever on a stuck/miswired bus.
#else
  Wire.begin(SDA_PIN, SCL_PIN);
  analogReadResolution(12);
  analogSetPinAttenuation(GSR_PIN, ADC_11db);
#endif
  // After the Uno resets (every time the port opens) the first read fails and
  // the next one works, so give it a few tries.
  for (int i = 0; i < 5 && !sensorReady; i++) {
    sensorReady = pulseSensor.begin(Wire, I2C_SPEED_FAST);
    if (!sensorReady) delay(10);
  }
  if (sensorReady) {
    // Native 100 Hz, no FIFO averaging, red + IR, 18-bit ADC. Server resamples to 64 Hz.
    pulseSensor.setup(LED_CURRENT, 1, 2, 100, 411, 4096);
    pulseSensor.disableFIFORollover();
    pulseSensor.shutDown();
  }
}

void emit(float ir) {
  float gsr = NAN, eda = NAN;
  if (sequence % 25 == 0) {
#if defined(ARDUINO_ARCH_AVR)
    const int raw = analogRead(GSR_PIN);
    if (raw > 0 && raw < 1023) { // Rails mean disconnected or saturated.
      gsr = raw;
      eda = gsrMicrosiemens(gsr);
    }
#else
    const uint32_t mv = analogReadMilliVolts(GSR_PIN);
    if (mv > 150 && mv < 3050) { // Classic ESP32 usable ADC range at 11 dB.
      gsr = mv * 1024.0f / GSR_SUPPLY_MV;
      eda = gsrMicrosiemens(gsr);
    }
#endif
  }
  Serial.print(sequence); Serial.print(','); Serial.print(sequence * GRID_US); Serial.print(',');
  if (isfinite(ir)) Serial.print(ir, 0); else Serial.print(F("nan"));
  Serial.print(',');
  if (isfinite(eda) && eda >= 0 && eda <= 100) Serial.print(eda, 5); else Serial.print(F("nan"));
  Serial.print(',');
  if (isfinite(gsr)) Serial.print(gsr, 3); else Serial.print(F("nan"));
  Serial.println();
}

void loop() {
  while (Serial.available()) {
    const char command = Serial.read();
    if (command == 'X') { capturing = false; if (sensorReady) pulseSensor.shutDown(); }
    if (command == 'S') {
      if (!sensorReady) { Serial.println(F("ERROR,MAX30102 not found; check I2C wiring")); continue; }
      pulseSensor.shutDown(); pulseSensor.clearFIFO();
      while (pulseSensor.available()) pulseSensor.nextSample();
      Serial.print(F("CORTI,1,100,4,")); Serial.print(calibrated() ? 1 : 0);
      Serial.print(','); Serial.println(PULSE_MAX);
      sequence = 0; originUs = 0; lastCheckUs = micros(); havePrev = false; capturing = true;
      pulseSensor.wakeUp();
    }
  }
  if (!capturing) { delay(1); return; }
  // Library FIFO ring is small. Stop on a service stall rather than silently losing timing.
  const uint32_t now = micros();
  if (now - lastCheckUs > 20000) {
    Serial.println(F("ERROR,Sensor service stalled; reconnect"));
    capturing = false; pulseSensor.shutDown(); return;
  }
  lastCheckUs = now;
  pulseSensor.check();
  // The MAX30102's own oscillator is a few % off (one module measured 104.8 Hz
  // for "100 Hz"), and the app rejects >2% drift. So re-time the samples onto an
  // exact 10 ms grid of the board clock, interpolating between neighbouring
  // samples. NaN (no finger / clipped) on either side gives NaN.
  while (pulseSensor.available()) {
    const uint32_t raw = pulseSensor.getFIFOIR();
    pulseSensor.nextSample();
    const uint32_t stamp = micros();
    const float ir = (raw >= MIN_IR_CONTACT && raw < PULSE_MAX) ? (float)raw : NAN;
    if (!havePrev) { originUs = prevUs = stamp; prevIr = ir; havePrev = true; }
    while ((int32_t)(stamp - (originUs + sequence * GRID_US)) >= 0) {
      const uint32_t at = originUs + sequence * GRID_US;
      const float frac = stamp == prevUs ? 1.0f : (float)(at - prevUs) / (float)(stamp - prevUs);
      emit(prevIr + frac * (ir - prevIr));
      if (++sequence >= 60000) { capturing = false; pulseSensor.shutDown(); return; }
    }
    prevUs = stamp; prevIr = ir;
  }
}
