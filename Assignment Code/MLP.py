import random
import json

class MLP:

    def __init__(self, num_inputs, num_hidden, num_outputs, learning_rate=0.1, momentum=0.9, lr_decay=0.005):
        # store network layer sizes
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.num_outputs = num_outputs

        # store training hyperparameters
        self.initial_lr = learning_rate
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.lr_decay = lr_decay

        # initialize input to hidden weights and hidden biases randomly from -0.5 to 0.5
        self.w_ih = [[random.uniform(-0.5, 0.5) for _ in range(num_inputs)] for _ in range(num_hidden)]
        self.b_h = [random.uniform(-0.5, 0.5) for _ in range(num_hidden)]

        # initialize hidden to output weights and output biases randomly from -0.5 to 0.5
        self.w_ho = [[random.uniform(-0.5, 0.5) for _ in range(num_hidden)] for _ in range(num_outputs)]
        self.b_o = [random.uniform(-0.5, 0.5) for _ in range(num_outputs)]

        # store previous weight and bias updates to apply momentum
        self.prev_dw_ih = [[0.0 for _ in range(num_inputs)] for _ in range(num_hidden)]
        self.prev_db_h = [0.0 for _ in range(num_hidden)]
        self.prev_dw_ho = [[0.0 for _ in range(num_hidden)] for _ in range(num_outputs)]
        self.prev_db_o = [0.0 for _ in range(num_outputs)]

        # empty lists that store the numbers from the latest forward pass for backpropagation
        self.last_inputs = []
        self.last_hidden = []
        self.last_outputs = []

    def sigmoid(self, x):
        # clamp extreme values to prevent floating point overflow
        if x < -500:
            return 0.0
        if x > 500:
            return 1.0
        # standard sigmoid activation using Euler's number e~2.71828
        return 1.0 / (1.0 + 2.71828 ** (-x))

    def sigmoid_derivative(self, output):
        # derivative of sigmoid(x) written in terms of its output y * (1 - y)
        # tells backpropagation how much to change weights based on the error at this node by showing how steep the sigmoid curve is
        return output * (1.0 - output)

    def forward(self, inputs):
        # save inputs to use during backpropagation
        self.last_inputs = inputs

        # 1. Input layer -> Hidden layer
        hidden_outputs = []
        for j in range(self.num_hidden):
            total = self.b_h[j]
            for i in range(self.num_inputs):
                total += inputs[i] * self.w_ih[j][i]
            hidden_outputs.append(self.sigmoid(total))
        self.last_hidden = hidden_outputs

        # 2. Hidden layer -> Output layer
        final_outputs = []
        for k in range(self.num_outputs):
            total = self.b_o[k]
            for j in range(self.num_hidden):
                total += hidden_outputs[j] * self.w_ho[k][j]
            final_outputs.append(self.sigmoid(total))
        self.last_outputs = final_outputs

        return final_outputs

    def backward(self, targets):
        # 1. Compute output layer errors and local gradients which are deltas
        output_deltas = []
        for k in range(self.num_outputs):
            error = targets[k] - self.last_outputs[k]
            delta = error * self.sigmoid_derivative(self.last_outputs[k])
            output_deltas.append(delta)

        # 2. Backpropagate output deltas to compute hidden layer local gradients
        hidden_deltas = []
        for j in range(self.num_hidden):
            error_sum = 0.0
            for k in range(self.num_outputs):
                error_sum += output_deltas[k] * self.w_ho[k][j]
            delta = error_sum * self.sigmoid_derivative(self.last_hidden[j])
            hidden_deltas.append(delta)

        # 3. Update hidden to output weights and biases using gradient + momentum
        for k in range(self.num_outputs):
            for j in range(self.num_hidden):
                change = (self.learning_rate * output_deltas[k] * self.last_hidden[j]) + (self.momentum * self.prev_dw_ho[k][j])
                self.w_ho[k][j] += change
                self.prev_dw_ho[k][j] = change
            b_change = (self.learning_rate * output_deltas[k]) + (self.momentum * self.prev_db_o[k])
            self.b_o[k] += b_change
            self.prev_db_o[k] = b_change

        # 4. Update input to hidden weights and biases using gradient + momentum
        for j in range(self.num_hidden):
            for i in range(self.num_inputs):
                change = (self.learning_rate * hidden_deltas[j] * self.last_inputs[i]) + (self.momentum * self.prev_dw_ih[j][i])
                self.w_ih[j][i] += change
                self.prev_dw_ih[j][i] = change
            b_change = (self.learning_rate * hidden_deltas[j]) + (self.momentum * self.prev_db_h[j])
            self.b_h[j] += b_change
            self.prev_db_h[j] = b_change

    def compute_rmse(self, dataset):
        # calculates root mean squared error across all samples and outputs
        squared_error_sum = 0.0
        total_values = len(dataset) * self.num_outputs
        for inputs, targets in dataset:
            preds = self.forward(inputs)
            for k in range(self.num_outputs):
                diff = targets[k] - preds[k]
                squared_error_sum += diff * diff

        return (squared_error_sum / total_values) ** 0.5

    def copy_weights(self):
        # return a deep copy of all current weights and biases so future epochs don't overwrite the best weights found so far
        return {
            "w_ih": [row[:] for row in self.w_ih],
            "b_h": self.b_h[:],
            "w_ho": [row[:] for row in self.w_ho],
            "b_o": self.b_o[:]
        }

    def load_weights_dict(self, weights):
        # Restore weights and biases from saved dictionary
        self.w_ih = [row[:] for row in weights["w_ih"]]
        self.b_h = weights["b_h"][:]
        self.w_ho = [row[:] for row in weights["w_ho"]]
        self.b_o = weights["b_o"][:]

    def train(self, train_data, val_data, max_epochs=250, patience=15, verbose=True):
        # track best validation performance for early stopping and best weight restoration
        best_val_rmse = float("inf")
        best_weights = None
        best_epoch = 0
        epochs_without_improvement = 0

        # record RMSE per epoch for plotting the learning curve
        train_history = []
        val_history = []
        for epoch in range(1, max_epochs + 1):
            # shuffle training samples each epoch to prevent order bias
            random.shuffle(train_data)

            # apply time-based learning rate decay
            self.learning_rate = self.initial_lr / (1.0 + self.lr_decay * epoch)

            # run online (per-sample) forward and backward passes
            for inputs, targets in train_data:
                self.forward(inputs)
                self.backward(targets)

            # evaluate RMSE on both training and validation splits
            train_rmse = self.compute_rmse(train_data)
            val_rmse = self.compute_rmse(val_data)
            train_history.append(train_rmse)
            val_history.append(val_rmse)

            # save weights whenever validation RMSE improves
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_weights = self.copy_weights()
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            # print progress every 20 epochs
            if verbose and (epoch % 20 == 0 or epoch == 1):
                print(f"Epoch {epoch:3d} | LR: {self.learning_rate:.4f} | Train RMSE: {train_rmse:.5f} | Val RMSE: {val_rmse:.5f}")

            # stop training early if validation RMSE fails to improve for patience epochs
            if epochs_without_improvement >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch})")
                break

        # restore the best weights seen during training
        if best_weights is not None:
            self.load_weights_dict(best_weights)

        final_train_rmse = self.compute_rmse(train_data)
        history = {"train_rmse": train_history, "val_rmse": val_history}
        return final_train_rmse, best_val_rmse, best_epoch, history

    def save_model(self, filepath, norm_params):
        # save architecture, weights, and normalization min/max values to JSON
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
        # rebuild a trained MLP and its normalization parameters from JSON
        with open(filepath, "r") as f:
            data = json.load(f)
        model = cls(data["num_inputs"], data["num_hidden"], data["num_outputs"])
        model.load_weights_dict(data["weights"])
        return model, data["norm_params"]