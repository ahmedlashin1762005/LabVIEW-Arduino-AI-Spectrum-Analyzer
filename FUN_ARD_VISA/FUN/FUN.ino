#include <math.h>

int waveType = 0;       // 0=Sine, 1=Square, 2=Triangle, 3=Sawtooth
float freq = 2.0;       // Hz
float amp = 2.0;        // Volts
float offset = 2.5;     // Volts

unsigned long lastSampleMicros = 0;
const unsigned long sampleInterval = 5000; // 5 ms -> 200 Hz sampling
String inputBuffer = "";

void setup() {
  Serial.begin(38400);
  pinMode(9, OUTPUT);

  // Fast PWM 8-bit on Pin 9 (62.5 kHz)
  TCCR1A = _BV(COM1A1) | _BV(WGM10);
  TCCR1B = _BV(WGM12) | _BV(CS10);
  OCR1A = 127;
}

void parseCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  int c1 = cmd.indexOf(',');
  int c2 = cmd.indexOf(',', c1 + 1);
  int c3 = cmd.indexOf(',', c2 + 1);

  if (c1 > 0 && c2 > c1 && c3 > c2) {
    waveType = cmd.substring(0, c1).toInt();
    freq     = cmd.substring(c1 + 1, c2).toFloat();
    amp      = cmd.substring(c2 + 1, c3).toFloat();
    offset   = cmd.substring(c3 + 1).toFloat();
  }
}

void loop() {
  while (Serial.available() > 0) {
    char ch = Serial.read();
    if (ch == '\n') {
      parseCommand(inputBuffer);
      inputBuffer = "";
    } else {
      inputBuffer += ch;
    }
  }

  float t = micros() / 1000000.0;
  float phase = fmod(freq * t, 1.0);
  float normVal = 0.0;

  switch (waveType) {
    case 0: normVal = sin(2.0 * PI * phase); break;
    case 1: normVal = (phase < 0.5) ? 1.0 : -1.0; break;
    case 2: normVal = (phase < 0.5) ? (4.0 * phase - 1.0) : (3.0 - 4.0 * phase); break;
    case 3: normVal = 2.0 * phase - 1.0; break;
  }

  float vOut = constrain(offset + amp * normVal, 0.0, 5.0);
  OCR1A = (int)((vOut / 5.0) * 255.0);

  unsigned long now = micros();
  if (now - lastSampleMicros >= sampleInterval) {
    lastSampleMicros = now;
    float measuredV = analogRead(A0) * (5.0 / 1023.0);
    Serial.println(measuredV, 3);
  }
}