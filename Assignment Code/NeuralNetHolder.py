from MLP import MLP


class NeuralNetHolder:

    def __init__(self):
        super().__init__()
        self.model, self.norm_params = MLP.load_model("model_weights.json")
        self.prev_pred = None
        self.smooth_alpha = 0.3  # Lower = smoother (0.2 to 0.4 works best)

    def normalize(self, value, idx):
        min_v = self.norm_params["mins"][idx]
        max_v = self.norm_params["maxs"][idx]
        denom = max_v - min_v
        if denom == 0:
            return 0.0
        return (value - min_v) / denom

    def denormalize(self, value, idx):
        min_v = self.norm_params["mins"][idx]
        max_v = self.norm_params["maxs"][idx]
        return value * (max_v - min_v) + min_v

    def predict(self, input_row):
        parts = input_row.split(",")
        x_target = float(parts[0])
        y_target = float(parts[1])

        norm_x = self.normalize(x_target, 0)
        norm_y = self.normalize(y_target, 1)

        pred_norm = self.model.forward([norm_x, norm_y])

        pred_vel_x = self.denormalize(pred_norm[0], 2)
        pred_vel_y = self.denormalize(pred_norm[1], 3)

        # Smooth predictions to stop frame-by-frame jitter
        if self.prev_pred is None:
            smoothed = [pred_vel_x, pred_vel_y]
        else:
            sx = self.smooth_alpha * pred_vel_x + (1 - self.smooth_alpha) * self.prev_pred[0]
            sy = self.smooth_alpha * pred_vel_y + (1 - self.smooth_alpha) * self.prev_pred[1]
            smoothed = [sx, sy]

        self.prev_pred = smoothed
        return smoothed