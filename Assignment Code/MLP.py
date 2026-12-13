import math
import random
import json


class MLP:
    """
    Pure-Python Feed-Forward Backpropagation Multi-Layer Perceptron.
    Architecture: 2 Inputs -> Hidden Layer (Sigmoid) -> 2 Outputs (Sigmoid)
    Innovations: Momentum, Learning Rate Decay, and Early Stopping.
    """

    def __init__(self, num_inputs, num_hidden, num_outputs, learning_rate=0.1, momentum=0.9, lr_decay=0.005):
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs

        self.initial_lr = learning_rate
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.lr_decay = lr_decay

        # Initialize weights randomly between -0.5 and 0.5
        self.w_ih = [
            [random.uniform(-0.5, 0.5) for _ in range(num_inputs)]
            for _ in range(num_hidden)
        ]
        self.b_h = [random.uniform(-0.5, 0.5) for _ in range(num_hidden)]

        self.w_ho = [
            [random.uniform(-0.5, 0.5) for _ in range(num_hidden)]
            for _ in range(num_outputs)
        ]
        self.b_o = [random.uniform(-0.5, 0.5) for _ in range(num_outputs)]

        # Previous weight/bias changes (for Momentum)
        self.prev_dw_ih = [[0.0 for _ in range(num_inputs)] for _ in range(num_hidden)]
        self.prev_db_h = [0.0 for _ in range(num_hidden)]
        self.prev_dw_ho = [[0.0 for _ in range(num_hidden)] for _ in range(num_outputs)]
        self.prev_db_o = [0.0 for _ in range(num_outputs)]

        # Store activations from the last forward pass for backpropagation
        self.last_inputs = []
        self.last_hidden = []
        self.last_outputs = []

    def sigmoid(self, x):
        # Clamp x to prevent math.exp overflow
        if x < -500:
            return 0.0
        if x > 500:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))

    def sigmoid_derivative(self, output):
        # Derivative of sigmoid(x) in terms of its output: y * (1 - y)
        return output * (1.0 - output)

    def forward(self, inputs):
        self.last_inputs = inputs

        # 1. Input -> Hidden layer
        hidden_outputs = []
        for j in range(self.num_hidden):
            total = self.b_h[j]
            for i in range(self.num_inputs):
                total += inputs[i] * self.w_ih[j][i]
            hidden_outputs.append(self.sigmoid(total))
        self.last_hidden = hidden_outputs

        # 2. Hidden -> Output layer
        final_outputs = []
        for k in range(self.num_outputs):
            total = self.b_o[k]
            for j in range(self.num_hidden):
                total += hidden_outputs[j] * self.w_ho[k][j]
            final_outputs.append(self.sigmoid(total))
        self.last_outputs = final_outputs

        return final_outputs

    def backward(self, targets):
        # 1. Output layer error and local gradients (deltas)
        output_deltas = []
        for k in range(self.num_outputs):
            error = targets[k] - self.last_outputs[k]
            delta = error * self.sigmoid_derivative(self.last_outputs[k])
            output_deltas.append(delta)

        # 2. Hidden layer local gradients (backpropagate output deltas)
        hidden_deltas = []
        for j in range(self.num_hidden):
            error_sum = 0.0
            for k in range(self.num_outputs):
                error_sum += output_deltas[k] * self.w_ho[k][j]
            delta = error_sum * self.sigmoid_derivative(self.last_hidden[j])
            hidden_deltas.append(delta)

        # 3. Update Hidden -> Output weights and biases (with Momentum)
        for k in range(self.num_outputs):
            for j in range(self.num_hidden):
                change = (self.learning_rate * output_deltas[k] * self.last_hidden[j]) + (self.momentum * self.prev_dw_ho[k][j])
                self.w_ho[k][j] += change
                self.prev_dw_ho[k][j] = change

            b_change = (self.learning_rate * output_deltas[k]) + (self.momentum * self.prev_db_o[k])
            self.b_o[k] += b_change
            self.prev_db_o[k] = b_change

        # 4. Update Input -> Hidden weights and biases (with Momentum)
        for j in range(self.num_hidden):
            for i in range(self.num_inputs):
                change = (self.learning_rate * hidden_deltas[j] * self.last_inputs[i]) + (self.momentum * self.prev_dw_ih[j][i])
                self.w_ih[j][i] += change
                self.prev_dw_ih[j][i] = change

            b_change = (self.learning_rate * hidden_deltas[j]) + (self.momentum * self.prev_db_h[j])
            self.b_h[j] += b_change
            self.prev_db_h[j] = b_change

    def compute_rmse(self, dataset):
        squared_error_sum = 0.0
        total_values = len(dataset) * self.num_outputs

        for inputs, targets in dataset:
            preds = self.forward(inputs)
            for k in range(self.num_outputs):
                diff = targets[k] - preds[k]
                squared_error_sum += diff * diff

        return math.sqrt(squared_error_sum / total_values)

    def copy_weights(self):
        return {
            "w_ih": [row[:] for row in self.w_ih],
            "b_h": self.b_h[:],
            "w_ho": [row[:] for row in self.w_ho],
            "b_o": self.b_o[:]
        }

    def load_weights_dict(self, weights):
        self.w_ih = [row[:] for row in weights["w_ih"]]
        self.b_h = weights["b_h"][:]
        self.w_ho = [row[:] for row in weights["w_ho"]]
        self.b_o = weights["b_o"][:]

    def train(self, train_data, val_data, max_epochs=250, patience=15, verbose=True):
        best_val_rmse = float("inf")
        best_weights = None
        best_epoch = 0
        epochs_without_improvement = 0

        train_history = []
        val_history = []

        for epoch in range(1, max_epochs + 1):
            random.shuffle(train_data)
            self.learning_rate = self.initial_lr / (1.0 + self.lr_decay * epoch)

            for inputs, targets in train_data:
                self.forward(inputs)
                self.backward(targets)

            train_rmse = self.compute_rmse(train_data)
            val_rmse = self.compute_rmse(val_data)
            train_history.append(train_rmse)
            val_history.append(val_rmse)

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_weights = self.copy_weights()
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if verbose and (epoch % 20 == 0 or epoch == 1):
                print(f"Epoch {epoch:3d} | LR: {self.learning_rate:.4f} | Train RMSE: {train_rmse:.5f} | Val RMSE: {val_rmse:.5f}")

            if epochs_without_improvement >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch})")
                break

        if best_weights is not None:
            self.load_weights_dict(best_weights)

        final_train_rmse = self.compute_rmse(train_data)
        history = {"train_rmse": train_history, "val_rmse": val_history}
        return final_train_rmse, best_val_rmse, best_epoch, history

    def save_model(self, filepath, norm_params):
        data = {
            "num_inputs": self.num_inputs,
            "num_hidden": self.num_hidden,
            "num_outputs": self.num_outputs,
            "weights": self.copy_weights(),
            "norm_params": norm_params
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_model(cls, filepath):
        with open(filepath, "r") as f:
            data = json.load(f)

        model = cls(data["num_inputs"], data["num_hidden"], data["num_outputs"])
        model.load_weights_dict(data["weights"])
        return model, data["norm_params"]