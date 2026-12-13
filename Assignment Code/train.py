import csv
import json
import random
from MLP import MLP


def load_and_clean_csv(filepath):
    """
    Loads ce889_dataCollection.csv: x_target, y_target, new_vel_y, new_vel_x
    Removes duplicates/corrupted rows and reorders outputs to [vel_x, vel_y] for GameLoop.py.
    """
    seen = set()
    rows = []

    with open(filepath, "r") as f:
        reader = csv.reader(f)
        for line in reader:
            if len(line) < 4:
                continue
            try:
                x_target = float(line[0])
                y_target = float(line[1])
                vel_y = float(line[2])
                vel_x = float(line[3])
            except ValueError:
                continue

            row_tuple = (x_target, y_target, vel_x, vel_y)
            if row_tuple not in seen:
                seen.add(row_tuple)
                rows.append([x_target, y_target, vel_x, vel_y])

    return rows


def compute_norm_params(rows):
    mins = [min(r[i] for r in rows) for i in range(4)]
    maxs = [max(r[i] for r in rows) for i in range(4)]
    return {"mins": mins, "maxs": maxs}


def normalize_rows(rows, norm_params):
    mins = norm_params["mins"]
    maxs = norm_params["maxs"]
    dataset = []

    for r in rows:
        norm_r = []
        for i in range(4):
            denom = maxs[i] - mins[i]
            val = (r[i] - mins[i]) / denom if denom != 0 else 0.0
            norm_r.append(val)
        dataset.append(([norm_r[0], norm_r[1]], [norm_r[2], norm_r[3]]))

    return dataset


def main():
    random.seed(42)

    print("1. Loading and cleaning dataset...")
    raw_rows = load_and_clean_csv("ce889_dataCollection.csv")
    total_rows = len(raw_rows)
    print(f"Unique valid rows loaded: {total_rows}")

    # 70% Train / 15% Validation / 15% Test split
    random.shuffle(raw_rows)
    train_end = int(total_rows * 0.70)
    val_end = int(total_rows * 0.85)

    train_raw = raw_rows[:train_end]
    val_raw = raw_rows[train_end:val_end]
    test_raw = raw_rows[val_end:]

    # Fit Min-Max ONLY on training data to prevent data leakage
    norm_params = compute_norm_params(train_raw)
    train_data = normalize_rows(train_raw, norm_params)
    val_data = normalize_rows(val_raw, norm_params)
    test_data = normalize_rows(test_raw, norm_params)

    print(f"Split -> Train: {len(train_data)} (70%) | Val: {len(val_data)} (15%) | Test: {len(test_data)} (15%)\n")

    results_log = {
        "hidden_sweep": [],
        "lr_sweep": [],
        "momentum_sweep": [],
        "best_model": {}
    }

    # --- EXPERIMENT 1: Hidden Layer Size ---
    print("=== Experiment 1: Tuning Hidden Neurons ===")
    best_h = 8
    best_h_val = float("inf")
    for h in [4, 6, 8, 12, 16]:
        random.seed(42)
        mlp = MLP(2, h, 2, learning_rate=0.1, momentum=0.9, lr_decay=0.005)
        tr, va, ep, _ = mlp.train(train_data, val_data, max_epochs=250, patience=15, verbose=False)
        print(f"Hidden={h:2d} | Train RMSE: {tr:.5f} | Val RMSE: {va:.5f} | Best Epoch: {ep}")
        results_log["hidden_sweep"].append({"hidden": h, "train_rmse": tr, "val_rmse": va, "best_epoch": ep})
        if va < best_h_val:
            best_h_val = va
            best_h = h
    print(f"-> Best Hidden Size: {best_h}\n")

    # --- EXPERIMENT 2: Learning Rate ---
    print("=== Experiment 2: Tuning Learning Rate ===")
    best_lr = 0.1
    best_lr_val = float("inf")
    for lr in [0.01, 0.05, 0.1, 0.2, 0.5]:
        random.seed(42)
        mlp = MLP(2, best_h, 2, learning_rate=lr, momentum=0.9, lr_decay=0.005)
        tr, va, ep, _ = mlp.train(train_data, val_data, max_epochs=250, patience=15, verbose=False)
        print(f"LR={lr:<4} | Train RMSE: {tr:.5f} | Val RMSE: {va:.5f} | Best Epoch: {ep}")
        results_log["lr_sweep"].append({"lr": lr, "train_rmse": tr, "val_rmse": va, "best_epoch": ep})
        if va < best_lr_val:
            best_lr_val = va
            best_lr = lr
    print(f"-> Best Learning Rate: {best_lr}\n")

    # --- EXPERIMENT 3: Momentum ---
    print("=== Experiment 3: Tuning Momentum ===")
    best_mom = 0.9
    best_mom_val = float("inf")
    for mom in [0.0, 0.5, 0.7, 0.9]:
        random.seed(42)
        mlp = MLP(2, best_h, 2, learning_rate=best_lr, momentum=mom, lr_decay=0.005)
        tr, va, ep, _ = mlp.train(train_data, val_data, max_epochs=250, patience=15, verbose=False)
        print(f"Momentum={mom:<3} | Train RMSE: {tr:.5f} | Val RMSE: {va:.5f} | Best Epoch: {ep}")
        results_log["momentum_sweep"].append({"momentum": mom, "train_rmse": tr, "val_rmse": va, "best_epoch": ep})
        if va < best_mom_val:
            best_mom_val = va
            best_mom = mom
    print(f"-> Best Momentum: {best_mom}\n")

    # --- FINAL MODEL TRAINING WITH WINNING HYPERPARAMETERS ---
    print(f"=== Training Final Winning Model (H={best_h}, LR={best_lr}, Mom={best_mom}) ===")
    random.seed(42)
    final_mlp = MLP(2, best_h, 2, learning_rate=best_lr, momentum=best_mom, lr_decay=0.005)
    tr_rmse, val_rmse, best_ep, history = final_mlp.train(train_data, val_data, max_epochs=250, patience=15, verbose=True)
    test_rmse = final_mlp.compute_rmse(test_data)

    print(f"\nFINAL RESULTS -> Train RMSE: {tr_rmse:.5f} | Val RMSE: {val_rmse:.5f} | Test RMSE: {test_rmse:.5f}")

    final_mlp.save_model("model_weights.json", norm_params)

    results_log["best_model"] = {
        "hidden": best_h,
        "lr": best_lr,
        "momentum": best_mom,
        "train_rmse": tr_rmse,
        "val_rmse": val_rmse,
        "test_rmse": test_rmse,
        "best_epoch": best_ep,
        "stopped_epoch": len(history["train_rmse"]),
        "history": history
    }

    with open("experiment_results.json", "w") as f:
        json.dump(results_log, f, indent=2)

    print("Saved model_weights.json and experiment_results.json!")


if __name__ == "__main__":
    main()