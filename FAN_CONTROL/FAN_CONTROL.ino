/*
 * ============================================================
 *  Smart Fan Controller – ESP32  v2
 *  ANFIS + PID + Manual 4 mức tốc độ
 *
 *  MQTT Topics:
 *    PUBLISH  → project/fan/status   (JSON, 1s)
 *    SUBSCRIBE← project/fan/pid      (JSON: kp,ki,kd)
 *    SUBSCRIBE← project/fan/control  (JSON: mode, level)
 *    SUBSCRIBE← project/fan/anfis    (JSON: cập nhật params)
 *    PUBLISH  → project/fan/alert    (JSON: bất thường)
 *
 *  Chế độ manual – 4 mức:
 *    level 0 → 0 RPM   (tắt)
 *    level 1 → 93 RPM
 *    level 2 → 186 RPM
 *    level 3 → 280 RPM
 *
 *  Pinout:
 *    DHT22→GPIO4 | ENCA→GPIO34 | ENCB→GPIO35
 *    ENA→GPIO18(PWM) | IN1→GPIO19 | IN2→GPIO21
 * ============================================================
 */

#include <DHT.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <WiFiClientSecure.h>
#include <ArduinoJson.h>
#include <math.h>

// ── Pins ─────────────────────────────────────────────────────
#define DHTPIN   4
#define DHTTYPE  DHT22
#define ENCA     34
#define ENCB     35
#define ENA      18
#define IN1      19
#define IN2      21

// ── WiFi & MQTT ───────────────────────────────────────────────
const char* WIFI_SSID   = "1234";
const char* WIFI_PASS   = "02122005";
const char* MQTT_SERVER = "fd1b40adf3a24e02bb793de983f6a6ad.s1.eu.hivemq.cloud";
const int   MQTT_PORT   = 8883;
const char* MQTT_USER   = "trongtaiuit";
const char* MQTT_PASS   = "Trongtaiuit@123";

const char* TOPIC_STATUS = "project/fan/status";
const char* TOPIC_PID    = "project/fan/pid";
const char* TOPIC_CTRL   = "project/fan/control";
const char* TOPIC_ANFIS  = "project/fan/anfis";
const char* TOPIC_ALERT  = "project/fan/alert";

// ── 4 mức tốc độ manual ──────────────────────────────────────
const float MANUAL_RPM[4] = { 0.0f, 93.0f, 186.0f, 280.0f };

// ── Encoder ───────────────────────────────────────────────────
volatile long encoderPos = 0;

//base PPR X TỈ SỐ TRUYỀN = 11X21.3=234.4
const float PPR = 234.4f;

// ── Hardware Objects ──────────────────────────────────────────
DHT              dht(DHTPIN, DHTTYPE);
WiFiClientSecure espClient;
PubSubClient     mqttClient(espClient);

void IRAM_ATTR readEncoder() {
  encoderPos += (digitalRead(ENCB) > 0) ? 1 : -1;
}

// ════════════════════════════════════════════════════════════
//  ANFIS – 5 lớp 
// ════════════════════════════════════════════════════════════
#define N_MF_TEMP 3
#define N_MF_HUM  3
#define N_RULES   9

struct ANFISParams {

  float cx[N_MF_TEMP] = { 20.662f, 24.324f, 33.078f };
  float sx[N_MF_TEMP] = {  3.433f,  3.745f,  2.664f };


  float cy[N_MF_HUM]  = { 29.720f, 54.879f, 80.039f };
  float sy[N_MF_HUM]  = {  9.607f,  9.833f,  9.938f };


  float p[N_RULES] = {
     19.669f,  11.991f,  -9.180f,
     60.805f,  50.929f,  12.482f,
      3.171f,   2.368f,   0.857f
  };
  float q[N_RULES] = {
      0.289f,   0.802f,  -0.210f,
     -1.119f,  -3.407f,  -0.349f,
     -0.621f,  -1.824f,  -0.410f
  };
  float r[N_RULES] = {
    -190.192f, -148.615f,  129.013f,
   -1567.370f,-1051.237f,  -18.409f,
      70.419f,  237.858f,  263.137f
  };

  // Kết nối luật: rule i = temp_MF[ix[i]] × hum_MF[iy[i]]
  const uint8_t ix[N_RULES] = { 0,0,0, 1,1,1, 2,2,2 };
  const uint8_t iy[N_RULES] = { 0,1,2, 0,1,2, 0,1,2 };
} anfis;

// Gaussian MF: μ = exp(-(x-c)²/(2σ²))
float gaussianMF(float x, float c, float s) {
  float d = (x - c) / s;
  return expf(-0.5f * d * d);
}

// ANFIS inference 5 lớp
float anfisInfer(float temp, float hum) {
  // Layer 1 – Fuzzification
  float mu_x[N_MF_TEMP], mu_y[N_MF_HUM];
  for (int i = 0; i < N_MF_TEMP; i++) mu_x[i] = gaussianMF(temp, anfis.cx[i], anfis.sx[i]);
  for (int i = 0; i < N_MF_HUM;  i++) mu_y[i] = gaussianMF(hum,  anfis.cy[i], anfis.sy[i]);

  // Layer 2 – Rule Strength (T-norm = product)
  float w[N_RULES], w_sum = 0.0f;
  for (int i = 0; i < N_RULES; i++) {
    w[i]   = mu_x[anfis.ix[i]] * mu_y[anfis.iy[i]];
    w_sum += w[i];
  }
  if (w_sum < 1e-9f) return 0.0f;

  // Layer 3 – Normalization
  float w_bar[N_RULES];
  for (int i = 0; i < N_RULES; i++) w_bar[i] = w[i] / w_sum;

  // Layer 4 – Consequence Sugeno: f_i = p_i*T + q_i*H + r_i
  float out = 0.0f;
  for (int i = 0; i < N_RULES; i++)
    out += w_bar[i] * (anfis.p[i] * temp + anfis.q[i] * hum + anfis.r[i]);

  // Layer 5 – Output
  return constrain(out, 0.0f, 280.0f);
}

void updateANFISParams(const char* json_str) {
  StaticJsonDocument<1024> doc;
  if (deserializeJson(doc, json_str) != DeserializationError::Ok) return;
  if (doc.containsKey("cx")) {
    for (int i = 0; i < N_MF_TEMP; i++) anfis.cx[i] = doc["cx"][i];
    for (int i = 0; i < N_MF_TEMP; i++) anfis.sx[i] = doc["sx"][i];
  }
  if (doc.containsKey("cy")) {
    for (int i = 0; i < N_MF_HUM; i++) anfis.cy[i] = doc["cy"][i];
    for (int i = 0; i < N_MF_HUM; i++) anfis.sy[i] = doc["sy"][i];
  }
  if (doc.containsKey("p")) {
    for (int i = 0; i < N_RULES; i++) anfis.p[i] = doc["p"][i];
    for (int i = 0; i < N_RULES; i++) anfis.q[i] = doc["q"][i];
    for (int i = 0; i < N_RULES; i++) anfis.r[i] = doc["r"][i];
  }
  Serial.println("[ANFIS] Params updated via MQTT");
}


//  Shared State

SemaphoreHandle_t xMutex;

struct FanState {
  float temperature = 0;
  float humidity    = 0;
  float targetRPM   = 0;
  float currentRPM  = 0;
  float kp = 5.0f, ki = 0.1f, kd = 0.1f;
  int   pwmOutput   = 0;

 
  bool  autoMode    = true;
  int   manualLevel = 0;         // 0/1/2/3
  float manualTarget = 0.0f;     // RPM tương ứng với level

  bool  anomaly     = false;
  char  anomalyMsg[80] = {0};
  float mu_x[N_MF_TEMP] = {0};
  float mu_y[N_MF_HUM]  = {0};
} state;


//  MQTT Callback

void mqttCallback(char* topic, byte* payload, unsigned int length) {
  char buf[512];
  if (length >= sizeof(buf)) return;
  memcpy(buf, payload, length);
  buf[length] = '\0';

  StaticJsonDocument<512> doc;
  if (deserializeJson(doc, buf) != DeserializationError::Ok) return;

  // ── Cập nhật PID ─────────────────────────────────────────
  if (strcmp(topic, TOPIC_PID) == 0) {
    if (xSemaphoreTake(xMutex, pdMS_TO_TICKS(100))) {
      if (doc.containsKey("kp")) state.kp = doc["kp"].as<float>();
      if (doc.containsKey("ki")) state.ki = doc["ki"].as<float>();
      if (doc.containsKey("kd")) state.kd = doc["kd"].as<float>();
      xSemaphoreGive(xMutex);
      Serial.printf("[PID] Kp=%.2f Ki=%.3f Kd=%.3f\n", state.kp, state.ki, state.kd);
    }
  }

  // ── Điều khiển chế độ + mức tốc độ ──────────────────────
  if (strcmp(topic, TOPIC_CTRL) == 0) {
    if (xSemaphoreTake(xMutex, pdMS_TO_TICKS(100))) {

      // Chuyển mode: "auto" hoặc "manual"
      if (doc.containsKey("mode")) {
        const char* m = doc["mode"].as<const char*>();
        state.autoMode = (strcmp(m, "auto") == 0);
        Serial.printf("[CTRL] Mode → %s\n", state.autoMode ? "AUTO" : "MANUAL");
      }

      // Nhận mức tốc độ 0/1/2/3 khi ở manual mode
      if (doc.containsKey("level") && !state.autoMode) {
        int lv = doc["level"].as<int>();
        lv = constrain(lv, 0, 3);           // giới hạn 0–3
        state.manualLevel  = lv;
        state.manualTarget = MANUAL_RPM[lv];
        Serial.printf("[CTRL] Manual level=%d → target=%.0f RPM\n",
                      lv, state.manualTarget);
      }

      xSemaphoreGive(xMutex);
    }
  }

  // ── Cập nhật tham số ANFIS qua MQTT ──────────────────────
  if (strcmp(topic, TOPIC_ANFIS) == 0) {
    updateANFISParams(buf);
  }
}

// ════════════════════════════════════════════════════════════
//  Task 1: ANFIS Inference (Core 0, mỗi 2s)
// ════════════════════════════════════════════════════════════
void TaskANFIS(void *pvParameters) {
  for (;;) {
    float t = dht.readTemperature();
    float h = dht.readHumidity();

    if (!isnan(t) && !isnan(h)) {
      float rpm = anfisInfer(t, h);

      float mu_x[N_MF_TEMP], mu_y[N_MF_HUM];
      for (int i = 0; i < N_MF_TEMP; i++) mu_x[i] = gaussianMF(t, anfis.cx[i], anfis.sx[i]);
      for (int i = 0; i < N_MF_HUM;  i++) mu_y[i] = gaussianMF(h, anfis.cy[i], anfis.sy[i]);

      if (xSemaphoreTake(xMutex, pdMS_TO_TICKS(200))) {
        state.temperature = t;
        state.humidity    = h;
        // Chỉ ghi targetRPM từ ANFIS khi đang ở auto mode
        if (state.autoMode) state.targetRPM = rpm;
        for (int i = 0; i < N_MF_TEMP; i++) state.mu_x[i] = mu_x[i];
        for (int i = 0; i < N_MF_HUM;  i++) state.mu_y[i] = mu_y[i];
        xSemaphoreGive(xMutex);
      }
      Serial.printf("[ANFIS] T=%.1f H=%.1f → RPM=%.1f\n", t, h, rpm);
    }
    vTaskDelay(pdMS_TO_TICKS(2000));
  }
}

// ════════════════════════════════════════════════════════════
//  Task 2: PID Control (Core 1, mỗi 100ms)
// ════════════════════════════════════════════════════════════
void TaskPID(void *pvParameters) {
  long  prevPos = 0;
  float e_prev  = 0, e_sum = 0;
  const float DT = 0.1f;

  for (;;) {
    // Đo RPM từ encoder
    long pos = encoderPos;
    float rpm = ((pos - prevPos) / PPR) * 60.0f / DT;
    if (rpm < 0) rpm = 0;
    prevPos = pos;

    // Lấy target và params (thread-safe)
    float target, kp, ki, kd;
    bool  isAuto;
    if (xSemaphoreTake(xMutex, pdMS_TO_TICKS(50))) {
      state.currentRPM = rpm;
      // Auto mode: target từ ANFIS | Manual mode: target từ mức đã chọn
      isAuto = state.autoMode;
      target = isAuto ? state.targetRPM : state.manualTarget;
      kp = state.kp; ki = state.ki; kd = state.kd;
      xSemaphoreGive(xMutex);
    } else { vTaskDelay(pdMS_TO_TICKS(100)); continue; }

    // PID với anti-windup
    float e  = target - rpm;
    e_sum   += e * DT;
    e_sum    = constrain(e_sum, -500.0f, 500.0f);
    float u  = kp * e + ki * e_sum + kd * (e - e_prev) / DT;
    e_prev   = e;

    int pwm = (int)constrain(u, 0, 255);

    // Tắt hẳn khi target = 0
    if (target < 1.0f) {
      pwm   = 0;
      e_sum = 0;
      e_prev = 0;
    }
    // Vượt dead zone motor (dưới 60 không quay được)
    else if (pwm > 0 && pwm < 60) {
      pwm = 60;
    }

    digitalWrite(IN1, HIGH);
    digitalWrite(IN2, LOW);
    analogWrite(ENA, pwm);

    if (xSemaphoreTake(xMutex, pdMS_TO_TICKS(20))) {
      state.pwmOutput = pwm;
      // Khi manual: cập nhật targetRPM để publish lên MQTT cho web biết
      if (!isAuto) state.targetRPM = target;
      xSemaphoreGive(xMutex);
    }
    vTaskDelay(pdMS_TO_TICKS(100));
  }
}

// ════════════════════════════════════════════════════════════
//  Task 3: Phát hiện bất thường (Core 0, mỗi 500ms)
// ════════════════════════════════════════════════════════════
void TaskAnomalyDetect(void *pvParameters) {
  static float tempHist[10] = {0};
  static int   idx = 0, fill = 0;

  for (;;) {
    float t, target, current;
    bool  isAuto;
    if (xSemaphoreTake(xMutex, pdMS_TO_TICKS(100))) {
      t       = state.temperature;
      target  = state.targetRPM;
      current = state.currentRPM;
      isAuto  = state.autoMode;
      xSemaphoreGive(xMutex);
    } else { vTaskDelay(pdMS_TO_TICKS(500)); continue; }

    tempHist[idx % 10] = t; idx++; if (fill < 10) fill++;

    bool anomaly = false;
    char msg[80] = {0};

    // Kiểm tra RPM lệch (chỉ khi target > 20 để tránh false alarm khi vừa bật)
    if (target > 20.0f) {
      float dev = fabsf(current - target) / target * 100.0f;
      if (dev > 40.0f) {
        anomaly = true;
        snprintf(msg, sizeof(msg), "RPM lệch %.0f%% (tgt=%.0f act=%.0f)", dev, target, current);
      } else if (dev > 25.0f) {
        anomaly = true;
        snprintf(msg, sizeof(msg), "RPM lệch %.0f%% – PID chưa hội tụ", dev);
      }
    }

    // Quạt quay khi target = 0
    if (target < 1.0f && current > 30.0f && !anomaly) {
      anomaly = true;
      snprintf(msg, sizeof(msg), "Quạt quay %.0fRPM khi target=0", current);
    }

    // Nhiệt độ tăng đột biến
    if (fill >= 5 && !anomaly) {
      float avg = 0;
      for (int i = 1; i <= 5; i++) avg += tempHist[(idx - i + 10) % 10];
      avg /= 5.0f;
      if (t - avg > 4.0f) {
        anomaly = true;
        snprintf(msg, sizeof(msg), "Nhiệt tăng đột biến +%.1fC", t - avg);
      }
    }

    // Overtemp
    if (t > 39.0f && !anomaly) {
      anomaly = true;
      snprintf(msg, sizeof(msg), "Overtemp: %.1fC", t);
    }

    if (xSemaphoreTake(xMutex, pdMS_TO_TICKS(100))) {
      state.anomaly = anomaly;
      if (anomaly) strncpy(state.anomalyMsg, msg, sizeof(state.anomalyMsg));
      else         state.anomalyMsg[0] = '\0';
      xSemaphoreGive(xMutex);
    }

    if (anomaly && mqttClient.connected()) {
      StaticJsonDocument<160> a;
      a["msg"] = msg; a["temp"] = t; a["target"] = target; a["current"] = current;
      char ab[200]; serializeJson(a, ab);
      mqttClient.publish(TOPIC_ALERT, ab);
      Serial.printf("[ALERT] %s\n", msg);
    }
    vTaskDelay(pdMS_TO_TICKS(500));
  }
}

// ════════════════════════════════════════════════════════════
//  Task 4: MQTT Publish (Core 0, mỗi 1s)
// ════════════════════════════════════════════════════════════
void TaskMQTT(void *pvParameters) {
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("[WiFi] Connecting");
  while (WiFi.status() != WL_CONNECTED) {
    Serial.print("."); vTaskDelay(pdMS_TO_TICKS(500));
  }
  Serial.printf("\n[WiFi] IP: %s\n", WiFi.localIP().toString().c_str());

  espClient.setInsecure();
  mqttClient.setServer(MQTT_SERVER, MQTT_PORT);
  mqttClient.setCallback(mqttCallback);
  mqttClient.setBufferSize(512);

  for (;;) {
    if (!mqttClient.connected()) {
      String cid = "ESP32_v2_" + String((uint32_t)ESP.getEfuseMac(), HEX);
      Serial.print("[MQTT] Connecting...");
      if (mqttClient.connect(cid.c_str(), MQTT_USER, MQTT_PASS)) {
        Serial.println(" OK");
        mqttClient.subscribe(TOPIC_PID);
        mqttClient.subscribe(TOPIC_CTRL);
        mqttClient.subscribe(TOPIC_ANFIS);
      } else {
        Serial.printf(" FAIL rc=%d\n", mqttClient.state());
        vTaskDelay(pdMS_TO_TICKS(5000)); continue;
      }
    }
    mqttClient.loop();

    // Snapshot
    float t, h, tgt, cur, kp, ki, kd;
    int pwm, level; bool autoMode, anomaly; char aMsg[80];
    float mu_x[N_MF_TEMP], mu_y[N_MF_HUM];

    if (xSemaphoreTake(xMutex, pdMS_TO_TICKS(100))) {
      t=state.temperature; h=state.humidity;
      tgt=state.targetRPM; cur=state.currentRPM;
      kp=state.kp; ki=state.ki; kd=state.kd;
      pwm=state.pwmOutput; autoMode=state.autoMode;
      level=state.manualLevel; anomaly=state.anomaly;
      strncpy(aMsg, state.anomalyMsg, sizeof(aMsg));
      for (int i=0;i<N_MF_TEMP;i++) mu_x[i]=state.mu_x[i];
      for (int i=0;i<N_MF_HUM; i++) mu_y[i]=state.mu_y[i];
      xSemaphoreGive(xMutex);
    } else { vTaskDelay(pdMS_TO_TICKS(1000)); continue; }

    // Build JSON payload
    StaticJsonDocument<512> doc;
    doc["temp"]       = serialized(String(t, 1));
    doc["hum"]        = serialized(String(h, 1));
    doc["targetRPM"]  = (int)tgt;
    doc["currentRPM"] = (int)cur;
    doc["pwm"]        = pwm;
    doc["kp"]         = serialized(String(kp, 2));
    doc["ki"]         = serialized(String(ki, 3));
    doc["kd"]         = serialized(String(kd, 3));
    doc["mode"]       = autoMode ? "auto" : "manual";
    doc["level"]      = level;              // 0/1/2/3 – web dùng để highlight nút
    doc["ai_mode"]    = "ANFIS";
    doc["anomaly"]    = anomaly;
    if (anomaly) doc["anomalyMsg"] = aMsg;

    // ANFIS debug – web hiển thị giá trị MF
    JsonArray mux = doc.createNestedArray("mu_x");
    JsonArray muy = doc.createNestedArray("mu_y");
    for (int i=0;i<N_MF_TEMP;i++) mux.add(serialized(String(mu_x[i], 3)));
    for (int i=0;i<N_MF_HUM; i++) muy.add(serialized(String(mu_y[i], 3)));

    char buf[512]; serializeJson(doc, buf);
    mqttClient.publish(TOPIC_STATUS, buf);

    vTaskDelay(pdMS_TO_TICKS(1000));
  }
}

// ════════════════════════════════════════════════════════════
//  Setup
// ════════════════════════════════════════════════════════════
void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println("\n=== Smart Fan Controller v2 – ANFIS + PID + Manual 4 mức ===");

  pinMode(ENA, OUTPUT); pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(ENCA, INPUT_PULLUP); pinMode(ENCB, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENCA), readEncoder, RISING);

  dht.begin();
  xMutex = xSemaphoreCreateMutex();
  configASSERT(xMutex);

  Serial.println("[ANFIS] MF Nhiệt độ:");
  for (int i=0;i<N_MF_TEMP;i++)
    Serial.printf("  MF%d: c=%.3f σ=%.3f\n", i+1, anfis.cx[i], anfis.sx[i]);
  Serial.println("[ANFIS] MF Độ ẩm:");
  for (int i=0;i<N_MF_HUM;i++)
    Serial.printf("  MF%d: c=%.3f σ=%.3f\n", i+1, anfis.cy[i], anfis.sy[i]);
  Serial.println("[MANUAL] Mức 0=0RPM | Mức 1=93RPM | Mức 2=186RPM | Mức 3=280RPM");

  xTaskCreatePinnedToCore(TaskANFIS,         "ANFIS",   4096, NULL, 1, NULL, 0);
  xTaskCreatePinnedToCore(TaskPID,           "PID",     4096, NULL, 3, NULL, 1);
  xTaskCreatePinnedToCore(TaskAnomalyDetect, "Anomaly", 4096, NULL, 1, NULL, 0);
  xTaskCreatePinnedToCore(TaskMQTT,          "MQTT",    8192, NULL, 2, NULL, 0);

  Serial.println("[Setup] All tasks started.");
}

void loop() {
  vTaskDelay(pdMS_TO_TICKS(10000));
}
