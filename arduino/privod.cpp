#include <Servo.h>

Servo platformServo;
Servo laserServo;

const int PLATFORM_SERVO_PIN = 9;
const int LASER_SERVO_PIN = 11;

const int STOP_PULSE_INITIAL = 1456;
const int STOP_PULSE_AFTER_MOVE = 1456;
const int SPEED_OFFSET = 30;
const int FORWARD_PULSE = STOP_PULSE_INITIAL + SPEED_OFFSET;
const unsigned long PLATFORM_RUN_TIME_MS = 500;

const int LASER_ANGLE_START = 0;
const int LASER_ANGLE_END = 40;
const int LASER_STEP_DELAY_MS = 240;

const unsigned long HOLD_TIME_MS = 1200;

void sweepLaserBackAndForth() {
  for (int angle = LASER_ANGLE_START; angle <= LASER_ANGLE_END; angle++) {
    laserServo.write(angle);
    delay(LASER_STEP_DELAY_MS);
  }
  delay(HOLD_TIME_MS);

  for (int angle = LASER_ANGLE_END; angle >= LASER_ANGLE_START; angle--) {
    laserServo.write(angle);
    delay(LASER_STEP_DELAY_MS);
  }
  delay(HOLD_TIME_MS);
}

void rotatePlatformStep() {
  platformServo.writeMicroseconds(FORWARD_PULSE);
  delay(PLATFORM_RUN_TIME_MS);
  platformServo.writeMicroseconds(STOP_PULSE_AFTER_MOVE);
  delay(HOLD_TIME_MS);
}

void stopAllServos() {
  platformServo.writeMicroseconds(STOP_PULSE_INITIAL);
  laserServo.write(LASER_ANGLE_START);
}

void setup() {
  Serial.begin(9600);
  Serial.setTimeout(100);

  platformServo.attach(PLATFORM_SERVO_PIN);
  platformServo.writeMicroseconds(STOP_PULSE_INITIAL);

  laserServo.write(LASER_ANGLE_START);
  laserServo.attach(LASER_SERVO_PIN);

  delay(1500);
  Serial.println("ARDUINO_READY");
}

void loop() {
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();

    if (command == "PING") {
      Serial.println("PONG");
    } else if (command == "SWEEP_LASER") {
      sweepLaserBackAndForth();
      Serial.println("SWEEP_DONE");
    } else if (command == "ROTATE_PLATFORM") {
      rotatePlatformStep();
      Serial.println("ROTATE_DONE");
    } else if (command == "STOP_ALL") {
      stopAllServos();
      Serial.println("STOPPED");
    }
  }
}