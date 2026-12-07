#include <Servo.h>

Servo myServo1; 
Servo myServo2; 

const int BUTTON_PIN = 2; 

const int STOP_PULSE_1 = 1456;  
const int STOP_PULSE_2 = 1466;  
const int SPEED_OFFSET_1 = 30;  
const int FORWARD_PULSE_1 = STOP_PULSE_2 + SPEED_OFFSET_1; 
const int BACKWARD_PULSE_1 = STOP_PULSE_2 - SPEED_OFFSET_1; 
const unsigned long RUN_TIME_1 = 500; 

const int ANGLE_START = 0;   
const int ANGLE_END = 40;    
const int SERVO_SPEED = 70;

const unsigned long HOLD_TIME = 500; 

void setup() {
  Serial.begin(9600); // Открываем порт для связи с Python
  
  pinMode(BUTTON_PIN, INPUT);

  myServo1.attach(9);
  myServo1.writeMicroseconds(STOP_PULSE_1); 

  myServo2.write(ANGLE_START); 
  myServo2.attach(11);

  delay(1500); 
}

// Вспомогательная функция, которая ставит Arduino на паузу,
// пока от Python не придет нужное слово
void waitForPython(String expectedMessage) {
  while (true) {
    if (Serial.available() > 0) {
      String msg = Serial.readStringUntil('\n'); // Читаем строку
      msg.trim(); // Убираем скрытые символы переноса строки
      
      if (msg == expectedMessage) {
        break; // Если пришло то, что ждали - выходим из цикла ожидания
      }
    }
  }
}

void loop() {
      // === ШАГ 1: Первый привод проворачивается ===
      myServo1.writeMicroseconds(FORWARD_PULSE_1);
      delay(RUN_TIME_1);
      myServo1.writeMicroseconds(STOP_PULSE_1); 
      delay(HOLD_TIME);                          

      // === ШАГ 2: Второй привод делает движение туда-обратно ===
      for (int pos = ANGLE_START; pos <= ANGLE_END; pos++) {
        myServo2.write(pos);
        delay(SERVO_SPEED); 
      }
      delay(HOLD_TIME);

      for (int pos = ANGLE_END; pos >= ANGLE_START; pos--) {
        myServo2.write(pos);
        delay(SERVO_SPEED); 
      }
      delay(HOLD_TIME);     

    // Защита от дребезга и долгого удержания
    while (digitalRead(BUTTON_PIN) == HIGH) {
      delay(50);
    }
}