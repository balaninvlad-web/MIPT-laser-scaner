#include <Servo.h>

Servo myServo;
int stopPulse = 1466; // Стандартный центр в микросекундах

void setup() {
    Serial.begin(9600);
    myServo.attach(9);
    myServo.writeMicroseconds(stopPulse);
    Serial.println("Отправляйте + или - в монитор порта для подстройки (по 2 мкс):");
}

void loop() {
if (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '+') stopPulse += 2;
    if (c == '-') stopPulse -= 2;
    
    if (c == '+' || c == '-') {
    myServo.writeMicroseconds(stopPulse);
    Serial.print("Текущий импульс: ");
    Serial.println(stopPulse);
    }
}
}