import json
import matplotlib.pyplot as plt

# load the hyperparameter tuning and training history saved by train.py
with open("experiment_results.json", "r") as f:
    data = json.load(f)

# use clean grid style for presentation figures
plt.style.use("seaborn-v0_8-whitegrid")

# FIGURE 1: Hidden Neurons Comparison
hs = [r["hidden"] for r in data["hidden_sweep"]]
tr = [r["train_rmse"] for r in data["hidden_sweep"]]
va = [r["val_rmse"] for r in data["hidden_sweep"]]
plt.figure(figsize=(7, 4.5))
plt.plot(hs, tr, marker="o", label="Training RMSE")
plt.plot(hs, va, marker="s", label="Validation RMSE")
plt.title("Hyperparameter Tuning: Number of Hidden Neurons (1 Hidden Layer)")
plt.xlabel("Hidden Neurons")
plt.ylabel("RMSE (Normalized)")
plt.xticks(hs)
plt.legend()
plt.tight_layout()
plt.savefig("fig1_hidden_neurons.png", dpi=300)
plt.close()

# FIGURE 2: Learning Rate Comparison 
# use strings on the x-axis so learning rates are spaced evenly
lrs = [str(r["lr"]) for r in data["lr_sweep"]]
tr = [r["train_rmse"] for r in data["lr_sweep"]]
va = [r["val_rmse"] for r in data["lr_sweep"]]
plt.figure(figsize=(7, 4.5))
plt.plot(lrs, tr, marker="o", label="Training RMSE")
plt.plot(lrs, va, marker="s", label="Validation RMSE")
plt.title("Hyperparameter Tuning: Initial Learning Rate")
plt.xlabel("Learning Rate")
plt.ylabel("RMSE (Normalized)")
plt.legend()
plt.tight_layout()
plt.savefig("fig2_learning_rate.png", dpi=300)
plt.close()

# FIGURE 3: Momentum Comparison
moms = [str(r["momentum"]) for r in data["momentum_sweep"]]
tr = [r["train_rmse"] for r in data["momentum_sweep"]]
va = [r["val_rmse"] for r in data["momentum_sweep"]]
plt.figure(figsize=(7, 4.5))
plt.plot(moms, tr, marker="o", label="Training RMSE")
plt.plot(moms, va, marker="s", label="Validation RMSE")
plt.title("Hyperparameter Tuning: Momentum Factor")
plt.xlabel("Momentum (alpha)")
plt.ylabel("RMSE (Normalized)")
plt.legend()
plt.tight_layout()
plt.savefig("fig3_momentum.png", dpi=300)
plt.close()

# FIGURE 4: Final Model Learning Curve & Early Stopping 
bm = data["best_model"]
epochs = list(range(1, len(bm["history"]["train_rmse"]) + 1))
plt.figure(figsize=(8, 4.8))
plt.plot(epochs, bm["history"]["train_rmse"], label="Training RMSE", linewidth=2)
plt.plot(epochs, bm["history"]["val_rmse"], label="Validation RMSE", linewidth=2)

# mark the best validation epoch and the epoch where early stopping triggered
plt.axvline(bm["best_epoch"], color="green", linestyle="--", label=f"Best Model (Epoch {bm['best_epoch']})")
plt.axvline(bm["stopped_epoch"], color="red", linestyle=":", label=f"Early Stopping (Epoch {bm['stopped_epoch']})")
plt.title(f"Winning MLP Learning Curve (H={bm['hidden']}, LR={bm['lr']}, Mom={bm['momentum']})\nFinal Test RMSE: {bm['test_rmse']:.5f}")
plt.xlabel("Epoch")
plt.ylabel("RMSE (Normalized)")
plt.legend()
plt.tight_layout()
plt.savefig("fig4_learning_curve.png", dpi=300)
plt.close()

print("Generated all 4 figures successfully!")