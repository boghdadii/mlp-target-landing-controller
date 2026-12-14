import csv
import json
import random
from MLP import MLP


def load_and_clean_csv(filepath):
    # read csv (x_target, y_target, new_vel_y, new_vel_x)
    # remove duplicate or invalid rows and reorder outputs to vel_x, vel_y for GameLoop.py
    seen = set()
    rows = []
    with open(filepath, "r") as f:
        reader = csv.reader(f)
        for line in reader:
            # skip incomplete rows
            if len(line) < 4:
                continue
            try:
                # parse columns as floats
                x_target = float(line[0])
                y_target = float(line[1])
                vel_y = float(line[2])
                vel_x = float(line[3])
            except ValueError:
                # skip headers or malformed lines
                continue

            # reorder to x_target, y_target, vel_x, vel_y and skip exact duplicates
            row_tuple = (x_target, y_target, vel_x, vel_y)
            if row_tuple not in seen:
                seen.add(row_tuple)
                rows.append([x_target, y_target, vel_x, vel_y])

    return rows

def compute_norm_params(rows):
    # find the min and max of each of the 4 columns for Min-Max scaling
    mins = [min(r[i] for r in rows) for i in range(4)]
    maxs = [max(r[i] for r in rows) for i in range(4)]
    return {"mins": mins, "maxs": maxs}


def normalize_rows(rows, norm_params):
    # scale every value into [0, 1] to match the Sigmoid activation range
    mins = norm_params["mins"]
    maxs = norm_params["maxs"]
    dataset = []
    for r in rows:
        norm_r = []
        for i in range(4):
            denom = maxs[i] - mins[i]
            # avoid division by zero if a column has no variance
            val = (r[i] - mins[i]) / denom if denom != 0 else 0.0
            norm_r.append(val)
        # pair normalized inputs x_target, y_target with normalized targets vel_x, vel_y
        dataset.append(([norm_r[0], norm_r[1]], [norm_r[2], norm_r[3]]))

    return dataset


def main():
    # fix random seed for reproducibility
    random.seed(42)
    print("1. Loading and cleaning dataset...")
    raw_rows = load_and_clean_csv("ce889_dataCollection.csv")
    total_rows = len(raw_rows)
    print(f"Unique valid rows loaded: {total_rows}")

    # shuffle before splitting so consecutive game frames are mixed
    # partition into 70% train, 15% validation, and 15% test
    random.shuffle(raw_rows)
    train_end = int(total_rows * 0.70)
    val_end = int(total_rows * 0.85)
    train_raw = raw_rows[:train_end]
    val_raw = raw_rows[train_end:val_end]
    test_raw = raw_rows[val_end:]

    # fit min-max scaling on training data only to prevent data leakage
    norm_params = compute_norm_params(train_raw)
    train_data = normalize_rows(train_raw, norm_params)
    val_data = normalize_rows(val_raw, norm_params)
    test_data = normalize_rows(test_raw, norm_params)
    print(f"Split -> Train: {len(train_data)} (70%) | Val: {len(val_data)} (15%) | Test: {len(test_data)} (15%)\n")

    # store tuning results and final learning curves for plotting
    results_log = {
        "hidden_sweep": [],
        "lr_sweep": [],
        "momentum_sweep": [],
        "best_model": {}
    }

    # Grid Search: Evaluate all combinations of hidden neurons, LR, and momentum
    print("=== Running Grid Search ===")
    hidden_options = [4, 8, 12, 16, 20]
    lr_options = [0.03, 0.05, 0.1]
    mom_options = [0.5, 0.9]
    all_grid = []
    best_h, best_lr, best_mom = None, None, None
    best_val = float("inf")
    for h in hidden_options:
        for lr in lr_options:
            for mom in mom_options:
                # reset seed so every configuration starts from comparable conditions
                random.seed(42)
                mlp = MLP(2, h, 2, learning_rate=lr, momentum=mom, lr_decay=0.005)
                tr, va, ep, _ = mlp.train(train_data, val_data, max_epochs=250, patience=15, verbose=False)
                print(f"H={h:2d}, LR={lr:<4}, Mom={mom} | Train: {tr:.5f} | Val: {va:.5f} | Best Ep: {ep}")
                all_grid.append({"hidden": h, "lr": lr, "momentum": mom, "train_rmse": tr, "val_rmse": va, "best_epoch": ep})

                # keep the combination with the lowest validation RMSE
                if va < best_val:
                    best_val = va
                    best_h, best_lr, best_mom = h, lr, mom

    print(f"\n-> Grid Search Winner: H={best_h}, LR={best_lr}, Mom={best_mom} (Val RMSE: {best_val:.5f})\n")

    # slice grid results around the winning config so plot_results.py can graph each hyperparameter
    results_log["hidden_sweep"] = [r for r in all_grid if r["lr"] == best_lr and r["momentum"] == best_mom]
    results_log["lr_sweep"] = [r for r in all_grid if r["hidden"] == best_h and r["momentum"] == best_mom]
    results_log["momentum_sweep"] = [r for r in all_grid if r["hidden"] == best_h and r["lr"] == best_lr]

    # Final Model Training: Retrain the winning config and record full epoch history for plotting learning curves
    print(f"=== Training Final Winning Model (H={best_h}, LR={best_lr}, Mom={best_mom}) ===")
    random.seed(42)
    final_mlp = MLP(2, best_h, 2, learning_rate=best_lr, momentum=best_mom, lr_decay=0.005)
    tr_rmse, val_rmse, best_ep, history = final_mlp.train(train_data, val_data, max_epochs=250, patience=15, verbose=True)

    # evaluate the final model on the untouched 15% test set
    test_rmse = final_mlp.compute_rmse(test_data)
    print(f"\nFINAL RESULTS -> Train RMSE: {tr_rmse:.5f} | Val RMSE: {val_rmse:.5f} | Test RMSE: {test_rmse:.5f}")

    # save weights and normalization parameters for NeuralNetHolder.py
    final_mlp.save_model("model_weights.json", norm_params)

    # save final metrics and learning curves for plotting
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