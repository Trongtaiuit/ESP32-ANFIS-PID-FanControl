# Smart Fan Controller — Điều khiển tốc độ quạt theo nhiệt độ & độ ẩm (ANFIS + PID trên ESP32)

Đồ án môn học **Logic mờ cho ứng dụng hệ thống nhúng** — Đề tài: *Điều khiển tốc độ quạt theo nhiệt độ và độ ẩm*.

Hệ thống dùng **ESP32** đọc nhiệt độ/độ ẩm từ cảm biến DHT22, đưa qua một mạng **ANFIS (Adaptive Neuro-Fuzzy Inference System)** 5 lớp đã được huấn luyện offline để suy ra **tốc độ quạt mục tiêu (RPM)**, sau đó dùng vòng **PID** với phản hồi encoder để điều khiển động cơ DC qua driver L298N. Toàn bộ trạng thái được đẩy lên **MQTT (HiveMQ Cloud)** và hiển thị/điều khiển qua một **dashboard web** thời gian thực.

---

## 1. Mục tiêu & vấn đề giải quyết

Quạt cơ truyền thống chỉ có vài mức tốc độ cố định (rời rạc), gây bất tiện:
- Người dùng phải tự bật/tắt hoặc chỉnh nút thủ công mỗi khi nhiệt độ/độ ẩm thay đổi.
- Mức 1 thường không đủ mát nhưng mức 2 lại quá lạnh — không có mức "lửng" tối ưu.

Đồ án giải quyết bằng cách **tự động hoá** việc chọn tốc độ quạt bằng logic mờ thích nghi (ANFIS), đồng thời vẫn giữ tuỳ chọn điều khiển thủ công 4 mức và giám sát từ xa qua web.

---

## 2. Kiến trúc tổng thể

```
Cảm biến DHT22 ──► ANFIS (AI, 5 lớp, 9 luật Sugeno) ──► targetRPM
                                                             │
                                                             ▼
                Encoder GA25 ◄── Motor GA25 ◄── PWM ◄── PID (Kp,Ki,Kd)
                    │
                    ▼
            currentRPM (phản hồi)
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
  Phát hiện bất thường      MQTT publish (HiveMQ Cloud, TLS)
  (RPM lệch, overtemp...)         │
                                  ▼
                          Web Dashboard (realtime chart,
                          điều khiển PID, chế độ auto/manual,
                          dự đoán AI, log cảnh báo)
```

Toàn bộ logic chạy trên ESP32 dưới **FreeRTOS**, chia thành 4 task chạy song song trên 2 lõi:

| Task | Lõi | Chu kỳ | Priority | Nhiệm vụ |
|---|---|---|---|---|
| `TaskANFIS` | Core 0 | 2s | 1 | Đọc DHT22 → suy luận ANFIS → `targetRPM` |
| `TaskPID` | Core 1 | 100ms | 3 | Đọc encoder → tính RPM thực → vòng PID → xuất PWM cho motor |
| `TaskAnomalyDetect` | Core 0 | 500ms | 1 | Phát hiện lệch RPM, overtemp, tăng nhiệt đột biến |
| `TaskMQTT` | Core 0 | 1s | 2 | Kết nối WiFi/MQTT, publish trạng thái, nhận lệnh điều khiển |

---

## 3. Phần cứng

| Linh kiện | Vai trò |
|---|---|
| **ESP32 Dev Module** | Vi điều khiển trung tâm, chạy FreeRTOS, WiFi + MQTT |
| **DHT22** | Cảm biến nhiệt độ (°C) và độ ẩm (%) |
| **L298N** | Driver cầu H điều khiển động cơ DC bằng PWM |
| **Động cơ DC GA25 + Encoder** | Cơ cấu chấp hành (quạt), phản hồi tốc độ quay qua encoder (PPR = 234.4 sau hộp số) |
| **Nguồn 12V DC Adapter** | Cấp nguồn cho L298N/motor; ESP32 tự hạ áp 12V→3.3V |

### Sơ đồ chân (pinout)

| Tín hiệu | GPIO ESP32 |
|---|---|
| DHT22 DATA | GPIO4 |
| Encoder A (ENCA) | GPIO34 |
| Encoder B (ENCB) | GPIO35 |
| L298N ENA (PWM tốc độ) | GPIO18 |
| L298N IN1 | GPIO19 |
| L298N IN2 | GPIO21 |

Nguồn 12V cấp song song cho L298N và (qua bộ hạ áp on-board) cho ESP32; GND của tất cả các khối được nối chung.

---

## 4. Bộ não AI: ANFIS 5 lớp

### 4.1 Vì sao dùng ANFIS thay vì Fuzzy Mamdani thuần?

File `anfis_trainer.py` cho thấy quy trình 2 bước:

1. **`original_fuzzy()`**: một bộ **Fuzzy Mamdani 7 luật** "gốc" (kiểu luật IF-THEN kinh điển, dùng hàm thành viên hình thang `trapezoid`, defuzzify bằng trọng tâm) — đóng vai trò **nguồn sinh dữ liệu huấn luyện** (ground truth), với 3 mức nhiệt (Lạnh/Mát/Nóng) và 3 mức ẩm (Thấp/TB/Cao) kết hợp thành 7 luật, output là RPM trong khoảng 0–280.
2. **`generate_training_data()`**: sinh 3000 mẫu ngẫu nhiên (nhiệt độ 15–40°C, độ ẩm 20–95%), cho qua fuzzy gốc, thêm nhiễu Gaussian (σ=3 RPM) để mô phỏng dữ liệu thực tế → lưu vào `training_data.json`.
3. **ANFIS được huấn luyện để "học lại" và làm mượt hoá** ánh xạ (nhiệt độ, độ ẩm) → RPM của bộ fuzzy gốc, dùng **Gaussian membership function** (mượt và có đạo hàm liên tục hơn hàm thang), phù hợp để nhúng lên vi điều khiển và tinh chỉnh online qua MQTT.

### 4.2 Cấu trúc 5 lớp (kiến trúc Sugeno bậc 1)

Với đầu vào `x = nhiệt độ`, `y = độ ẩm`:

- **Lớp 1 — Fuzzification**: tính độ thuộc bằng hàm Gaussian
  `μ(x) = exp(-(x-c)²/(2σ²))`
  → 3 MF cho nhiệt độ (`cx`, `sx`), 3 MF cho độ ẩm (`cy`, `sy`).
- **Lớp 2 — Rule Strength**: với mỗi luật `i` trong 9 luật (tổ hợp 3×3), độ mạnh luật `wᵢ = μx[idx_x[i]] · μy[idx_y[i]]` (T-norm = tích).
- **Lớp 3 — Normalization**: chuẩn hoá `w̄ᵢ = wᵢ / Σw`.
- **Lớp 4 — Rule Consequence (Sugeno bậc 1)**: mỗi luật có một hàm tuyến tính hậu đề
  `fᵢ = pᵢ·x + qᵢ·y + rᵢ`
- **Lớp 5 — Output**: tổng hợp có trọng số `RPM = Σ(w̄ᵢ · fᵢ)`, sau đó giới hạn (`clamp`) trong khoảng [0, 280].

9 luật là tổ hợp đầy đủ của 3 MF nhiệt độ × 3 MF độ ẩm (`idx_x = [0,0,0,1,1,1,2,2,2]`, `idx_y = [0,1,2,0,1,2,0,1,2]`).

### 4.3 Huấn luyện kiểu Hybrid Learning

`ANFIS.train()` áp dụng đúng phương pháp kinh điển của ANFIS (Jang, 1993):

- **Pha thuận (Forward pass) — Least Squares Estimation (LSE)**: với tham số MF cố định, hệ phương trình giữa `w̄ᵢ·x`, `w̄ᵢ·y`, `w̄ᵢ` và output mục tiêu là **tuyến tính** theo `(p, q, r)` → giải trực tiếp bằng `np.linalg.lstsq` để cập nhật hậu đề Sugeno mỗi epoch (tối ưu toàn cục, hội tụ nhanh).
- **Pha ngược (Backward pass) — Gradient Descent**: cố định `(p,q,r)` vừa cập nhật, lan truyền ngược sai số `err = output − target` qua chain rule để tính gradient cho `(cx, sx, cy, sy)` (tâm và độ rộng của các hàm Gaussian), cập nhật bằng `lr` trên một batch ngẫu nhiên (mặc định 256 mẫu/epoch).
- Sau mỗi epoch: **clamp** sigma (≥0, tránh chia 0) và clamp tâm MF vào miền vật lý hợp lệ (nhiệt độ 15–42°C, độ ẩm 10–100%).
- Theo dõi hội tụ bằng RMSE (RPM) sau mỗi 10 epoch.

Kết quả huấn luyện được lưu 2 dạng:
- `anfis_model.npy` — model đầy đủ (numpy, dùng để tiếp tục huấn luyện/so sánh trong Python).
- `anfis_params.json` — tham số đã "đóng gói" gọn để **nạp trực tiếp vào firmware ESP32** hoặc gửi qua MQTT để cập nhật online.

### 4.4 Tham số ANFIS đã huấn luyện (đang dùng trong `anfis_params.json` / firmware)

**MF nhiệt độ** (3 tập mờ, dạng Gaussian):

| MF | Tâm (°C) | Sigma |
|---|---|---|
| MF1 | 20.66 | 3.43 |
| MF2 | 24.32 | 3.74 |
| MF3 | 33.08 | 2.66 |

**MF độ ẩm** (3 tập mờ):

| MF | Tâm (%) | Sigma |
|---|---|---|
| MF1 | 29.72 | 9.61 |
| MF2 | 54.88 | 9.83 |
| MF3 | 80.04 | 9.94 |

**9 luật Sugeno** `RPM_i = p·T + q·H + r`, với `p`, `q`, `r` được liệt kê trong `anfis_params.json` (đã học từ dữ liệu, không cần chỉnh tay). Output cuối luôn được giới hạn về khoảng **[0, 280] RPM**.

---

## 5. Vòng điều khiển PID (phần cứng thời gian thực)

`TaskPID` chạy mỗi 100ms trên core 1 (ưu tiên cao nhất) để đảm bảo phản hồi động cơ mượt:

1. Đo vị trí encoder (`ENCA` ngắt cứng RISING, đọc chiều qua `ENCB`), suy ra RPM thực tế:
   `RPM = (Δposition / PPR) × 60 / DT` với `PPR = 234.4` (số xung/vòng trục ra sau hộp số) và `DT = 0.1s`.
2. Xác định **target**: nếu đang ở chế độ **auto** → lấy `targetRPM` do ANFIS tính; nếu **manual** → lấy `manualTarget` tương ứng mức 0–3 đã chọn.
3. Tính sai số `e = target − RPM_thực`, cập nhật bộ tích phân (`e_sum`, có **anti-windup**: giới hạn ±500), tính đạo hàm sai số.
4. Ngõ ra điều khiển: `u = Kp·e + Ki·Σe·DT + Kd·(Δe/DT)`, chuyển thành PWM 0–255.
5. Hai xử lý đặc biệt:
   - Nếu `target < 1 RPM` → tắt hẳn PWM = 0 và reset tích phân/đạo hàm (tránh windup khi quạt tắt).
   - Nếu `0 < PWM < 60` → ép PWM lên tối thiểu 60 (vượt **dead-zone** cơ học của động cơ — dưới ngưỡng này motor không đủ lực khởi động).
6. Xuất PWM ra `ENA` (driver L298N), chiều quay cố định (`IN1=HIGH, IN2=LOW`).

`Kp, Ki, Kd` có thể chỉnh trực tiếp từ dashboard web (mặc định `Kp=5.0, Ki=0.1, Kd=0.1`) và gửi xuống ESP32 qua MQTT topic `project/fan/pid`.

---

## 6. Chế độ thủ công (Manual — 4 mức)

Ngoài chế độ **Auto** (ANFIS tự quyết định RPM theo nhiệt độ/độ ẩm), người dùng có thể chuyển **Manual** và chọn 1 trong 4 mức cố định:

| Mức | RPM | Ý nghĩa |
|---|---|---|
| 0 | 0 | Tắt |
| 1 | 93 | Thấp |
| 2 | 186 | Vừa |
| 3 | 280 | Cao |

Dù ở chế độ nào, vòng PID vẫn luôn hoạt động để bám theo target — chỉ khác nguồn sinh ra target (ANFIS hay mức cố định).

---

## 7. Phát hiện bất thường (Anomaly Detection)

`TaskAnomalyDetect` (mỗi 500ms) theo dõi các dấu hiệu lỗi/rủi ro:

- **Lệch RPM lớn** so với target (chỉ xét khi target > 20 RPM để tránh báo động giả lúc mới bật):
  - lệch > 40% → cảnh báo nghiêm trọng (nghi ngờ encoder/motor lỗi).
  - lệch > 25% → cảnh báo PID chưa hội tụ.
- **Quạt vẫn quay dù target = 0** (RPM thực > 30) → nghi lỗi mạch điều khiển IN1/IN2.
- **Nhiệt độ tăng đột biến**: so trung bình 5 mẫu gần nhất, nếu tăng > 4°C → cảnh báo.
- **Overtemp**: nhiệt độ > 39°C → cảnh báo quá nhiệt.

Khi phát hiện bất thường, ESP32 publish message JSON lên topic `project/fan/alert` để dashboard hiển thị log cảnh báo thời gian thực.

---

## 8. Giao tiếp MQTT (HiveMQ Cloud, TLS 8883/8884)

| Topic | Chiều | Nội dung |
|---|---|---|
| `project/fan/status` | ESP32 → publish (1s) | `temp, hum, targetRPM, currentRPM, pwm, kp, ki, kd, mode, level, ai_mode, anomaly, anomalyMsg, mu_x, mu_y` |
| `project/fan/pid` | Web → subscribe | `{ kp, ki, kd }` — chỉnh hệ số PID online |
| `project/fan/control` | Web → subscribe | `{ mode: "auto"/"manual", level: 0-3 }` — chuyển chế độ / chọn mức |
| `project/fan/anfis` | Web → subscribe | `{ cx, sx, cy, sy, p, q, r }` — cập nhật tham số ANFIS online (không cần nạp lại firmware) |
| `project/fan/alert` | ESP32 → publish (khi có bất thường) | `{ msg, temp, target, current }` |

ESP32 dùng `WiFiClientSecure` (TLS, `setInsecure()`) + `PubSubClient`. Dashboard web dùng thư viện `mqtt.js` kết nối qua WebSocket bảo mật (`wss://...:8884/mqtt`).

---

## 9. Dashboard Web (`dashboard.html`)

Giao diện single-page, style "dark/cyberpunk terminal", các thành phần chính:

- **Kết nối MQTT trực tiếp từ trình duyệt** tới HiveMQ Cloud qua WebSocket (không cần backend riêng).
- **Thẻ số liệu (metric cards)**: nhiệt độ, độ ẩm, targetRPM, currentRPM realtime.
- **Biểu đồ thời gian thực** (Chart.js) theo dõi diễn biến RPM/nhiệt độ/độ ẩm.
- **Điều khiển PID**: 3 thanh trượt Kp/Ki/Kd, publish trực tiếp lên `project/fan/pid`.
- **Chuyển chế độ Auto/Manual** + 4 nút chọn mức tốc độ (0–3), publish lên `project/fan/control`.
- **Hiển thị giá trị hàm thuộc (`mu_x`, `mu_y`)** ESP32 gửi kèm — trực quan hoá mức độ kích hoạt từng tập mờ.
- **Nhật ký bất thường (anomaly log)**: nhận và hiển thị cảnh báo từ `project/fan/alert`, kèm bộ quy tắc chấm điểm rủi ro nội bộ (JS) tương tự logic trên ESP32 để đối chiếu.
- **Tính năng "AI ↗" (Dự đoán / Phân tích bất thường bằng AI)**: gọi trực tiếp Anthropic API (`api.anthropic.com/v1/messages`, model `claude-sonnet-4-...`) từ trình duyệt để sinh nhận định/dự đoán bằng ngôn ngữ tự nhiên dựa trên dữ liệu cảm biến và log hiện tại — đây là lớp phân tích bổ sung, độc lập với vòng điều khiển thời gian thực trên ESP32.

> Lưu ý bảo mật: file `dashboard.html` hiện chứa sẵn thông tin đăng nhập MQTT (HiveMQ) ở dạng code cứng. Khi triển khai thực tế/chia sẻ công khai, nên thay bằng cơ chế nhập thông tin xác thực phía người dùng hoặc proxy qua backend để tránh lộ credentials.

---

## 10. Cấu trúc file trong đồ án

| File | Vai trò |
|---|---|
| `FAN_CONTROL.ino` | Firmware ESP32 (Arduino/FreeRTOS): đọc cảm biến, suy luận ANFIS, vòng PID, phát hiện bất thường, giao tiếp MQTT |
| `anfis_trainer.py` | Script Python: sinh dữ liệu huấn luyện từ fuzzy Mamdani gốc, huấn luyện ANFIS (hybrid learning), so sánh với fuzzy gốc, export tham số |
| `anfis_params.json` | Tham số ANFIS đã huấn luyện (dùng để nhúng vào firmware / gửi qua MQTT) |
| `anfis_model.npy` | Model ANFIS đầy đủ dạng numpy (để huấn luyện tiếp/so sánh trong Python) |
| `training_data.json` | Bộ dữ liệu huấn luyện (nhiệt độ, độ ẩm, RPM mục tiêu) sinh từ fuzzy gốc + nhiễu |
| `dashboard.html` | Giao diện web giám sát & điều khiển thời gian thực qua MQTT |
| Báo cáo đồ án (PDF/slide) | Trình bày vấn đề, sơ đồ kết nối, sơ đồ nguyên lý, video demo |

---

## 11. Quy trình triển khai từ đầu đến cuối

1. **Sinh dữ liệu & huấn luyện ANFIS (trên máy tính, Python)**
   ```bash
   pip install numpy
   python anfis_trainer.py --all --epochs 80 --lr 0.005
   ```
   Lệnh này lần lượt: sinh `training_data.json` từ fuzzy Mamdani gốc → huấn luyện ANFIS bằng hybrid learning (LSE + Gradient Descent) → so sánh ANFIS với fuzzy gốc → export `anfis_params.json` và `anfis_model.npy`.

2. **Nạp tham số vào firmware**: copy các giá trị `cx, sx, cy, sy, p, q, r` từ `anfis_params.json` vào struct `ANFISParams` trong `FAN_CONTROL.ino` (đã có sẵn ở bản hiện tại), hoặc gửi trực tiếp qua MQTT topic `project/fan/anfis` mà **không cần nạp lại firmware**.

3. **Nạp firmware lên ESP32** (Arduino IDE, board "ESP32 Dev Module"), cài các thư viện: `DHT sensor library`, `WiFi`, `PubSubClient`, `WiFiClientSecure`, `ArduinoJson`.

4. **Đấu nối phần cứng** theo sơ đồ ở mục 3.

5. **Mở `dashboard.html`** trên trình duyệt (chạy tại local hoặc host tĩnh bất kỳ) — dashboard tự kết nối tới cùng broker HiveMQ Cloud mà ESP32 đang publish, hiển thị dữ liệu thời gian thực và cho phép điều khiển.

---

## 12. Tóm tắt luồng xử lý một chu kỳ điều khiển

1. Mỗi 2s: DHT22 đo nhiệt độ/độ ẩm → ANFIS (5 lớp, 9 luật Sugeno) suy ra `targetRPM` (chỉ áp dụng khi ở chế độ Auto).
2. Mỗi 100ms: đọc RPM thực từ encoder → PID so sánh với target (từ ANFIS hoặc từ mức manual) → xuất PWM điều khiển motor qua L298N.
3. Mỗi 500ms: kiểm tra các dấu hiệu bất thường (lệch RPM, overtemp, tăng nhiệt đột biến, quạt quay sai trạng thái).
4. Mỗi 1s: đóng gói toàn bộ trạng thái thành JSON, publish lên MQTT; đồng thời lắng nghe lệnh điều khiển (đổi PID, đổi chế độ/mức, cập nhật tham số ANFIS) từ dashboard.
5. Dashboard web hiển thị trực quan toàn bộ trạng thái, cho phép người dùng can thiệp bất kỳ lúc nào, và có thể gọi AI (Claude) để phân tích/dự đoán bổ sung.

---

## 13. Điểm nổi bật kỹ thuật của đồ án

- Kết hợp **AI (ANFIS neuro-fuzzy)** với **điều khiển kinh điển (PID)**: ANFIS đóng vai trò "bộ não" ra quyết định mức tốc độ mong muốn dựa trên điều kiện môi trường, PID đảm nhiệm bám sát target theo thời gian thực bằng phản hồi encoder — tách biệt rõ giữa "quyết định cái gì" và "thực thi như thế nào".
- **Huấn luyện offline, suy luận online**: mô hình ANFIS được huấn luyện trên máy tính (có label sinh từ fuzzy Mamdani + nhiễu thực tế), nhưng suy luận (inference) chạy trực tiếp trên ESP32 bằng phép toán đơn giản (Gaussian, tích, tổng có trọng số) — phù hợp tài nguyên vi điều khiển.
- **Tham số có thể cập nhật online** qua MQTT mà không cần nạp lại firmware, hỗ trợ tinh chỉnh mô hình theo dữ liệu thực tế sau khi triển khai.
- **Kiến trúc đa nhiệm FreeRTOS** phân chia rõ theo mức độ ưu tiên thời gian thực (PID ưu tiên cao nhất, chạy riêng lõi để không bị ảnh hưởng bởi mạng/MQTT).
- **Giám sát & cảnh báo bất thường** tích hợp sẵn, giúp phát hiện sớm lỗi cơ khí/điện (encoder, driver, động cơ, quá nhiệt).
