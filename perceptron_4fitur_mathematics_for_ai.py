import time
import numpy as np
import pandas as pd

DATA_PATH = "dataset_cuaca_random.csv"
ALPHA = 0.1
EPOCHS = 5

VERBOSE_STEPS = 50

SHUFFLE_EACH_EPOCH = False
RANDOM_SEED = 42

STEP_DELAY_SECONDS = 0.03
NOISE_STD = 2.0
FLIP_RATIO = 0.25

LOG_STEP_BASENAME = "perceptron_step_log_cuaca"
LOG_EPOCH_BASENAME = "perceptron_epoch_summary_cuaca"


def hr(ch="="):
    return ch * 92

def sign(net: float) -> int:
    return 1 if net >= 0 else -1

def evaluate_accuracy(Xb_eval: np.ndarray, y_eval: np.ndarray, w_eval: np.ndarray) -> float:
    preds = np.array([sign(float(np.dot(w_eval, x))) for x in Xb_eval], dtype=int)
    return float((preds == y_eval).mean())

def fmt_w(w: np.ndarray, nd=3) -> str:
    return f"[w0={w[0]: .{nd}f} w1={w[1]: .{nd}f} w2={w[2]: .{nd}f} w3={w[3]: .{nd}f} w4={w[4]: .{nd}f}]"

def standardize(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    return (X - mu) / sd

def generate_random_weather(n=50, noise_std=2.0, flip_ratio=0.25, save_path=DATA_PATH):
    rng = np.random.default_rng()  # TANPA seed -> setiap run beda

    suhu = rng.uniform(20, 40, n)         # °C
    lembap = rng.uniform(40, 95, n)       # %
    tekanan = rng.uniform(1000, 1025, n)  # hPa
    angin = rng.uniform(0, 10, n)         # m/s

    X = np.column_stack([suhu, lembap, tekanan, angin])

    w_true = np.array([-15, 0.6, -0.4, 0.03, -0.8])  # [bias,w1,w2,w3,w4]
    Xb = np.column_stack([np.ones(n), X])

    score = Xb @ w_true + rng.normal(0, noise_std, n)
    y = np.where(score >= 0, 1, -1).astype(int)
    k = max(1, int(round(flip_ratio * n)))
    flip_idx = rng.choice(n, size=k, replace=False)
    y[flip_idx] *= -1

    df = pd.DataFrame({
        "x1": np.round(suhu, 2),
        "x2": np.round(lembap, 2),
        "x3": np.round(tekanan, 2),
        "x4": np.round(angin, 2),
        "y": y
    })
    df.to_csv(save_path, index=False)
    print(f"[OK] Dataset CUACA RANDOM dibuat: {save_path} | n={n} | flipped={k} | noise_std={noise_std}")
    return df

if __name__ == "__main__":
    # ===== timestamp (untuk nama file log agar tidak bentrok)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    LOG_STEP_PATH = f"{LOG_STEP_BASENAME}_{timestamp}.csv"
    LOG_EPOCH_PATH = f"{LOG_EPOCH_BASENAME}_{timestamp}.csv"

    # 1) buat dataset
    generate_random_weather(n=50, noise_std=NOISE_STD, flip_ratio=FLIP_RATIO, save_path=DATA_PATH)

    # 2) load dataset
    df = pd.read_csv(DATA_PATH)
    required_cols = {"x1","x2","x3","x4","y"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Kolom wajib: {required_cols}. Kolom kamu: {df.columns.tolist()}")
    if len(df) < 50:
        raise ValueError(f"Dataset kamu cuma {len(df)} baris. Minimal 50 baris.")

    # pastikan y -1/+1
    if set(df["y"].unique()).issubset({0, 1}):
        df["y"] = df["y"].replace({0: -1, 1: 1})
    if not set(df["y"].unique()).issubset({-1, 1}):
        raise ValueError("Label y harus hanya -1 dan +1 (atau 0/1).")

    X_raw = df[["x1","x2","x3","x4"]].to_numpy(float)
    y = df["y"].to_numpy(int)

    # 3) normalisasi fitur
    X = standardize(X_raw)

    # 4) tambah bias x0=1
    Xb = np.hstack([np.ones((len(X),1)), X])  # (50,5)

    # 5) init bobot
    w = np.zeros(5, dtype=float)

    rng = np.random.default_rng(RANDOM_SEED)

    log_rows = []
    epoch_summary = []

    print(hr("="))
    print("PERCEPTRON FINAL — DATA CUACA RANDOM (4 FITUR)")
    print(hr("="))
    print(f"DATA_PATH           : {DATA_PATH}")
    print(f"n_data              : {len(Xb)}")
    print(f"ALPHA               : {ALPHA}")
    print(f"EPOCHS              : {EPOCHS}")
    print(f"SHUFFLE_EACH_EPOCH  : {SHUFFLE_EACH_EPOCH}")
    print(f"VERBOSE_STEPS       : {VERBOSE_STEPS}")
    print(f"STEP_DELAY_SECONDS  : {STEP_DELAY_SECONDS}")
    print(f"NOISE_STD / FLIP    : {NOISE_STD} / {FLIP_RATIO}")
    print(f"init w              : {fmt_w(w, 3)}")
    print(hr("-"))

    # Header ringkasan epoch (langsung terlihat)
    print(f"{'Epoch':>5} | {'Acc(DURING)':>12} {'Acc(AFTER)':>11} | {'Updates':>7} | {'Dur(s)':>8} | w_end")
    print(hr("-"))

    t_all_start = time.perf_counter()

    for epoch in range(1, EPOCHS+1):
        t_epoch_start = time.perf_counter()

        # urutan data
        order = rng.permutation(len(Xb)) if SHUFFLE_EACH_EPOCH else np.arange(len(Xb))

        correct_pass = 0
        updates = 0

        # step-by-step
        for step_no, idx in enumerate(order, start=1):
            t_step_start = time.perf_counter()

            x_i = Xb[idx]
            y_i = y[idx]

            w_before = w.copy()
            net = float(np.dot(w, x_i))
            y_pred = sign(net)

            correct = int(y_pred == y_i)
            correct_pass += correct

            # update jika salah
            if correct == 0:
                w = w + ALPHA * y_i * x_i
                updates += 1

            w_after = w.copy()

            # delay biar “terasa proses”
            if STEP_DELAY_SECONDS > 0:
                time.sleep(STEP_DELAY_SECONDS)

            step_dur = time.perf_counter() - t_step_start

            # tampil step (opsional)
            show = (VERBOSE_STEPS == "all") or (isinstance(VERBOSE_STEPS, int) and step_no <= VERBOSE_STEPS)
            if show:
                err01 = 0 if correct == 1 else 1
                print(
                    f"  step {step_no:02d}/50 | idx={idx+1:02d} | "
                    f"net={net: .3f} | y={y_i:+d} pred={y_pred:+d} | err={err01} | "
                    f"upd={updates:02d} | w={fmt_w(w_after, 3)} | dt={step_dur: .4f}s"
                )

            # log step
            log_rows.append({
                "epoch": epoch,
                "step": step_no,
                "data_index_original": int(idx)+1,
                "x0": x_i[0], "x1": x_i[1], "x2": x_i[2], "x3": x_i[3], "x4": x_i[4],
                "y_true": y_i,
                "net": net,
                "y_pred": y_pred,
                "correct": correct,
                "error_0_1": 0 if correct == 1 else 1,
                "updates_so_far_in_epoch": updates,
                "step_duration_sec": step_dur,
                "w0_before": w_before[0], "w1_before": w_before[1], "w2_before": w_before[2], "w3_before": w_before[3], "w4_before": w_before[4],
                "w0_after": w_after[0], "w1_after": w_after[1], "w2_after": w_after[2], "w3_after": w_after[3], "w4_after": w_after[4],
            })

        # ringkasan epoch
        acc_during = correct_pass / len(Xb)
        acc_after = evaluate_accuracy(Xb, y, w)
        epoch_dur = time.perf_counter() - t_epoch_start

        epoch_summary.append({
            "epoch": epoch,
            "accuracy_during": acc_during,
            "accuracy_after": acc_after,
            "updates": updates,
            "epoch_duration_sec": epoch_dur,
            "w0_end": w[0], "w1_end": w[1], "w2_end": w[2], "w3_end": w[3], "w4_end": w[4],
        })

        print(f"{epoch:>5} | {acc_during:>12.4f} {acc_after:>11.4f} | {updates:>7d} | {epoch_dur:>8.3f} | {fmt_w(w, 3)}")
        print(hr("-"))

    total_dur = time.perf_counter() - t_all_start

    # save logs
    pd.DataFrame(log_rows).to_csv(LOG_STEP_PATH, index=False)
    pd.DataFrame(epoch_summary).to_csv(LOG_EPOCH_PATH, index=False)

    # Print ringkasan akurasi epoch 1..5 (yang kamu minta)
    print("\n" + hr("="))
    print("RINGKASAN AKURASI EPOCH 1–5")
    print(hr("="))
    for s in epoch_summary:
        print(
            f"Epoch {s['epoch']} | "
            f"Akurasi DURING = {s['accuracy_during']:.4f} | "
            f"Akurasi AFTER  = {s['accuracy_after']:.4f} | "
            f"Updates = {s['updates']}"
        )

    print("\n" + hr("="))
    print("SELESAI")
    print(hr("="))
    print(f"Final weights : {fmt_w(w, 6)}")
    print(f"Total durasi  : {total_dur:.3f} s")
    print(f"Dataset saved : {DATA_PATH}")
    print(f"Step log saved: {LOG_STEP_PATH}")
    print(f"Epoch summary : {LOG_EPOCH_PATH}")