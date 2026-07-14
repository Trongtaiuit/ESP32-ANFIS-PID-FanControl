import numpy as np
import json
import argparse
import os

#fuzzy goc
def trapezoid(x, a, b, c, d):
    """Hàm thang hình thang (trapezoidal membership function)"""
    if x <= a or x >= d:
        return 0.0
    elif b <= x <= c:
        return 1.0
    elif a < x < b:
        return (x - a) / (b - a)
    else:
        return (d - x) / (d - c)

def original_fuzzy(temp, hum):
    """Fuzzy Logic gốc từ ESP32 code - 7 luật Mamdani"""
    tLanh  = trapezoid(temp,  0,  0, 20, 24)
    tMat   = trapezoid(temp, 20, 24, 24, 28)
    tNong  = trapezoid(temp, 26, 30, 40, 40)
    hThap  = trapezoid(hum,   0,  0, 30, 45)
    hTrung = trapezoid(hum,  35, 55, 55, 75)
    hCao   = trapezoid(hum,  65, 80,100,100)

   # 7 luật
    w = [0.0] * 7
    w[0] = tLanh                          # Luật 1: Lạnh → Tắt
    w[1] = min(tMat, hThap)               # Luật 2: Mát & Thấp → Rất chậm
    w[2] = min(tMat, hTrung)              # Luật 3: Mát & TB → Chậm
    w[3] = min(tMat, hCao)                # Luật 4: Mát & Cao → Chậm vừa
    w[4] = min(tNong, hThap)              # Luật 5: Nóng & Thấp → Hơi nhanh
    w[5] = min(tNong, hTrung)             # Luật 6: Nóng & TB → Nhanh
    w[6] = min(tNong, hCao)               # Luật 7: Nóng & Cao → Rất nhanh

    # Defuzzify tìm trọng tâm
    centroids = [0, 40, 80, 130, 180, 230, 260]
    wsum = sum(w)
    if wsum < 1e-9:
        return 0.0
    rpm = sum(w[i] * centroids[i] for i in range(7)) / wsum
    return max(0.0, min(280.0, rpm))
#training data
def generate_training_data(n_points=2000, noise_std=3.0, save_path="training_data.json"):
    print(f"[GEN] Sinh {n_points} điểm dữ liệu từ Fuzzy gốc...")
    np.random.seed(42)
    temps = np.random.uniform(15, 40, n_points)
    hums  = np.random.uniform(20, 95, n_points)
    rpms  = np.array([original_fuzzy(t, h) for t, h in zip(temps, hums)])
 # Thêm nhiễu nhỏ mô phỏng dữ liệu thực tế
    rpms += np.random.normal(0, noise_std, n_points)
    rpms  = np.clip(rpms, 0, 280)

    data = {
        "temps": temps.tolist(),
        "hums":  hums.tolist(),
        "rpms":  rpms.tolist(),
        "n": n_points
    }
    with open(save_path, "w") as f:
        json.dump(data, f)
    print(f"[GEN] Đã lưu → {save_path}")
    print(f"[GEN] RPM range: {rpms.min():.1f} – {rpms.max():.1f}")
    return temps, hums, rpms

#anfis 5 tầng
class ANFIS:
    """
    ANFIS với mô hình Sugeno bậc 1
    Input:  x=nhiệt độ, y=độ ẩm
    Output: z=RPM

    Membership functions: Gaussian (khác slide dùng sigmoid
    nhưng Gaussian mượt hơn và gradient ổn hơn)
      μ(x) = exp(-(x-c)²/(2σ²))

    Tham số học:
      - Layer 1: c, sigma của MF (gradient descent)
      - Layer 4: p, q, r của hậu đề Sugeno (least squares)
    """

    def __init__(self, n_rules=7):
        self.n_rules = n_rules
        self._init_params()

    def _init_params(self):
        # Khởi tạo centers MF nhiệt độ (x) – 3 MF
        self.cx = np.array([20.0, 28.0, 35.0])   # centers
        self.sx = np.array([ 3.0,  3.0,  4.0])   # sigmas

        # Khởi tạo centers MF độ ẩm (y) – 3 MF
        self.cy = np.array([30.0, 55.0, 80.0])
        self.sy = np.array([10.0, 10.0, 10.0])

        # Hậu đề Sugeno: z_i = p_i*x + q_i*y + r_i
        # 9 luật (3 MF_temp × 3 MF_hum)
        self.n_rules = 9
        np.random.seed(0)
        self.p = np.random.randn(self.n_rules) * 0.1
        self.q = np.random.randn(self.n_rules) * 0.1
        self.r = np.random.uniform(0, 200, self.n_rules)

        # Kết nối luật: rule i = (temp_mf[i//3], hum_mf[i%3])
        # idx_x[i], idx_y[i]
        self.idx_x = [i // 3 for i in range(9)]  # [0,0,0,1,1,1,2,2,2]
        self.idx_y = [i %  3 for i in range(9)]  # [0,1,2,0,1,2,0,1,2]

    def gaussian_mf(self, x, c, s):
        return np.exp(-0.5 * ((x - c) / s) ** 2)

    def forward(self, x, y):
        """
        Forward pass qua 5 lớp ANFIS
        Returns: (output, w_bar, f_i, mu_x, mu_y)
        """
        # Layer 1 – Fuzzification
        mu_x = np.array([self.gaussian_mf(x, self.cx[i], self.sx[i]) for i in range(3)])
        mu_y = np.array([self.gaussian_mf(y, self.cy[i], self.sy[i]) for i in range(3)])

        # Layer 2 – Rule Strength (T-norm = product)
        w = np.array([mu_x[self.idx_x[i]] * mu_y[self.idx_y[i]] for i in range(9)])

        # Layer 3 – Normalization
        w_sum = w.sum() + 1e-12
        w_bar = w / w_sum

        # Layer 4 – Rule Consequence (Sugeno)
        f_i = self.p * x + self.q * y + self.r

        # Layer 5 – Output
        output = np.dot(w_bar, f_i)
        return output, w_bar, f_i, mu_x, mu_y, w

    def predict(self, X, Y):
        return np.array([self.forward(x, y)[0] for x, y in zip(X, Y)])

    def train(self, X, Y, Z_target, epochs=100, lr=0.01, verbose=True):
        """
        Hybrid learning:
          Forward: cập nhật p,q,r bằng Least Squares (LSE)
          Backward: cập nhật cx,sx,cy,sy bằng Gradient Descent
        """
        history = []

        for epoch in range(epochs):
            # ── Giai đoạn 1: LSE cập nhật p,q,r ──
            # Build matrix A: row i = [w_bar_0*x, w_bar_0*y, w_bar_0, ..., w_bar_8*x, ...]
            n = len(X)
            A = np.zeros((n, self.n_rules * 3))
            for k in range(n):
                _, w_bar, _, _, _, _ = self.forward(X[k], Y[k])
                for i in range(self.n_rules):
                    A[k, i*3]   = w_bar[i] * X[k]
                    A[k, i*3+1] = w_bar[i] * Y[k]
                    A[k, i*3+2] = w_bar[i]

            # Least squares: theta = (A'A)^-1 A' Z
            try:
                theta, _, _, _ = np.linalg.lstsq(A, Z_target, rcond=None)
                for i in range(self.n_rules):
                    self.p[i] = theta[i*3]
                    self.q[i] = theta[i*3+1]
                    self.r[i] = theta[i*3+2]
            except:
                pass

            # ── Giai đoạn 2: Gradient Descent cập nhật MF params ──
            # Tính gradient theo chain rule
            grad_cx = np.zeros(3)
            grad_sx = np.zeros(3)
            grad_cy = np.zeros(3)
            grad_sy = np.zeros(3)

            total_loss = 0.0
            batch_idx = np.random.choice(n, min(256, n), replace=False)

            for k in batch_idx:
                xk, yk, zk = X[k], Y[k], Z_target[k]
                out, w_bar, f_i, mu_x, mu_y, w = self.forward(xk, yk)

                err = out - zk
                total_loss += err ** 2

                w_sum = w.sum() + 1e-12

                # dL/d(output) = 2*err
                # dL/d(w_bar_i) = 2*err * f_i
                # dL/d(w_i) = 2*err * (f_i*w_sum - dot(w_bar,f_i)*w_sum) / w_sum^2
                #            = 2*err * (f_i - out) / w_sum

                d_wi = 2 * err * (f_i - out) / w_sum  # shape (9,)

                # dL/d(mu_x[m]) = sum over rules where idx_x[i]==m of d_wi[i]*mu_y[idx_y[i]]
                for i in range(self.n_rules):
                    mx = self.idx_x[i]
                    my = self.idx_y[i]
                    d_mux = d_wi[i] * mu_y[my]
                    d_muy = d_wi[i] * mu_x[mx]

                    # dmu_x/d_cx = mu_x*(x-cx)/sx^2
                    grad_cx[mx] += d_mux * mu_x[mx] * (xk - self.cx[mx]) / (self.sx[mx]**2)
                    grad_sx[mx] += d_mux * mu_x[mx] * ((xk - self.cx[mx])**2) / (self.sx[mx]**3)
                    grad_cy[my] += d_muy * mu_y[my] * (yk - self.cy[my]) / (self.sy[my]**2)
                    grad_sy[my] += d_muy * mu_y[my] * ((yk - self.cy[my])**2) / (self.sy[my]**3)

            # Update MF params
            self.cx -= lr * grad_cx / len(batch_idx)
            self.sx -= lr * grad_sx / len(batch_idx)
            self.cy -= lr * grad_cy / len(batch_idx)
            self.sy -= lr * grad_sy / len(batch_idx)

            # Clamp sigma to positive
            self.sx = np.clip(self.sx, 0.5, 20.0)
            self.sy = np.clip(self.sy, 1.0, 30.0)

            # Clamp centers to valid range
            self.cx = np.clip(self.cx, 15.0, 42.0)
            self.cy = np.clip(self.cy, 10.0, 100.0)

            rmse = np.sqrt(total_loss / len(batch_idx))
            history.append(rmse)

            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                # Full RMSE
                Z_pred = self.predict(X, Y)
                full_rmse = np.sqrt(np.mean((Z_pred - Z_target)**2))
                print(f"  Epoch {epoch+1:3d}/{epochs} | RMSE={full_rmse:.3f} RPM")

        return history

    def export_params(self, path="anfis_params.json"):
        """Export tham số cho ESP32"""
        params = {
            "version": "ANFIS_v1",
            "description": "ANFIS parameters for GA25 fan controller",
            "n_mf_temp": 3,
            "n_mf_hum":  3,
            "n_rules":   9,
            "mf_temp": {
                "centers": self.cx.tolist(),
                "sigmas":  self.sx.tolist()
            },
            "mf_hum": {
                "centers": self.cy.tolist(),
                "sigmas":  self.sy.tolist()
            },
            "rules_p": self.p.tolist(),
            "rules_q": self.q.tolist(),
            "rules_r": self.r.tolist(),
            "rule_connections": {
                "idx_x": self.idx_x,
                "idx_y": self.idx_y
            },
            "output_range": [0, 280]
        }
        with open(path, "w") as f:
            json.dump(params, f, indent=2)
        print(f"[EXPORT] Tham số ANFIS → {path}")
        return params

    def compare_with_fuzzy(self, test_cases=None):
        """So sánh ANFIS vs Fuzzy gốc"""
        if test_cases is None:
            test_cases = [
                (18, 40, "Lạnh"),
                (24, 35, "Mát-Thấp"),
                (24, 55, "Mát-TB"),
                (24, 80, "Mát-Cao"),
                (32, 35, "Nóng-Thấp"),
                (32, 60, "Nóng-TB"),
                (32, 85, "Nóng-Cao"),
                (35, 90, "Rất nóng-Cao"),
            ]

        print("\n" + "="*60)
        print(f"{'Trường hợp':<15} {'T°C':>4} {'H%':>4} {'Fuzzy':>8} {'ANFIS':>8} {'Δ':>8}")
        print("="*60)
        total_err = 0
        for t, h, name in test_cases:
            fuzzy_out = original_fuzzy(t, h)
            anfis_out, *_ = self.forward(t, h)
            anfis_out = max(0, min(280, anfis_out))
            err = abs(anfis_out - fuzzy_out)
            total_err += err
            flag = " !" if err > 20 else ""
            print(f"{name:<15} {t:>4.0f} {h:>4.0f} {fuzzy_out:>8.1f} {anfis_out:>8.1f} {err:>7.1f}{flag}")
        print("="*60)
        print(f"{'MAE trung bình':>42} {total_err/len(test_cases):>7.1f} RPM")
        print()


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="ANFIS Trainer cho điều khiển quạt")
    parser.add_argument("--generate", action="store_true", help="Sinh dữ liệu huấn luyện")
    parser.add_argument("--train",    action="store_true", help="Huấn luyện ANFIS")
    parser.add_argument("--test",     action="store_true", help="Kiểm tra và export")
    parser.add_argument("--all",      action="store_true", help="Chạy tất cả bước")
    parser.add_argument("--epochs",   type=int, default=80, help="Số epochs")
    parser.add_argument("--lr",       type=float, default=0.005, help="Learning rate")
    args = parser.parse_args()

    DATA_FILE   = "training_data.json"
    PARAMS_FILE = "anfis_params.json"
    MODEL_FILE  = "anfis_model.npy"

    if args.generate or args.all:
        generate_training_data(n_points=3000, save_path=DATA_FILE)

    model = ANFIS()

    if args.train or args.all:
        if not os.path.exists(DATA_FILE):
            print("[WARN] Chưa có dữ liệu, tự động sinh...")
            generate_training_data(save_path=DATA_FILE)

        with open(DATA_FILE) as f:
            data = json.load(f)
        X = np.array(data["temps"])
        Y = np.array(data["hums"])
        Z = np.array(data["rpms"])

        print(f"\n[TRAIN] Bắt đầu huấn luyện ANFIS ({args.epochs} epochs)...")
        print(f"[TRAIN] Dataset: {len(X)} mẫu | LR={args.lr}")
        history = model.train(X, Y, Z, epochs=args.epochs, lr=args.lr)

        # Lưu model
        np.save(MODEL_FILE, {
            "cx": model.cx, "sx": model.sx,
            "cy": model.cy, "sy": model.sy,
            "p":  model.p,  "q":  model.q, "r": model.r
        })
        print(f"[TRAIN] Model → {MODEL_FILE}")

        Z_pred = model.predict(X, Y)
        final_rmse = np.sqrt(np.mean((Z_pred - Z)**2))
        print(f"[TRAIN] Final RMSE: {final_rmse:.2f} RPM")

    if args.test or args.all:
        # Load model nếu có
        if os.path.exists(MODEL_FILE):
            saved = np.load(MODEL_FILE, allow_pickle=True).item()
            model.cx = saved["cx"]; model.sx = saved["sx"]
            model.cy = saved["cy"]; model.sy = saved["sy"]
            model.p  = saved["p"];  model.q  = saved["q"];  model.r = saved["r"]
            print("[TEST] Đã load model từ file")

        model.compare_with_fuzzy()

        params = model.export_params(PARAMS_FILE)
        print("\n[PARAMS] Tham số MF nhiệt độ:")
        for i in range(3):
            print(f"  MF{i+1}: center={params['mf_temp']['centers'][i]:.2f}  sigma={params['mf_temp']['sigmas'][i]:.2f}")
        print("[PARAMS] Tham số MF độ ẩm:")
        for i in range(3):
            print(f"  MF{i+1}: center={params['mf_hum']['centers'][i]:.2f}  sigma={params['mf_hum']['sigmas'][i]:.2f}")

    if not any([args.generate, args.train, args.test, args.all]):
        print("Dùng: python anfis_trainer.py --all")
        print("  hoặc: --generate  --train  --test  (từng bước)")

if __name__ == "__main__":
    main()
