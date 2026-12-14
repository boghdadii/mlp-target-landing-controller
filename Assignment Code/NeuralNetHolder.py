from MLP import MLP


class NeuralNetHolder:

    def __init__(self):
        super().__init__()
        # load the trained MLP weights and the min/max values from training
        self.model, self.norm_params = MLP.load_model("model_weights.json")

        # keep track of the previous frame's prediction and target for smoothing
        self.prev_pred = None
        self.prev_target = None

        # smoothing factor for Exponential Moving Average (lower = smoother)
        self.smooth_alpha = 0.25

    def normalize(self, value, idx):
        # scale a raw value into [0, 1] using the training set's min and max
        min_v = self.norm_params["mins"][idx]
        max_v = self.norm_params["maxs"][idx]
        denom = max_v - min_v
        if denom == 0:
            return 0.0
        return (value - min_v) / denom

    def denormalize(self, value, idx):
        # convert a [0, 1] network output back into real game velocity units
        min_v = self.norm_params["mins"][idx]
        max_v = self.norm_params["maxs"][idx]
        return value * (max_v - min_v) + min_v

    def predict(self, input_row):
        # parse the x_target,y_target string passed in by GameLoop.py
        parts = input_row.split(",")
        x_target = float(parts[0])
        y_target = float(parts[1])

        # reset smoothing if a new round started (target position changes suddenly)
        if self.prev_target is not None:
            if abs(x_target - self.prev_target[0]) > 50 or abs(y_target - self.prev_target[1]) > 50:
                self.prev_pred = None
        self.prev_target = (x_target, y_target)

        # normalize inputs to [0, 1] before feeding them into the MLP
        norm_x = self.normalize(x_target, 0)
        norm_y = self.normalize(y_target, 1)

        # run feed-forward pass to get normalized [vel_x, vel_y]
        pred_norm = self.model.forward([norm_x, norm_y])

        # denormalize outputs back to actual game velocities
        pred_vel_x = self.denormalize(pred_norm[0], 2)
        pred_vel_y = self.denormalize(pred_norm[1], 3)

        # apply EMA smoothing to reduce frame by frame thruster jitter
        if self.prev_pred is None:
            smoothed = [pred_vel_x, pred_vel_y]
        else:
            sx = self.smooth_alpha * pred_vel_x + (1 - self.smooth_alpha) * self.prev_pred[0]
            sy = self.smooth_alpha * pred_vel_y + (1 - self.smooth_alpha) * self.prev_pred[1]
            smoothed = [sx, sy]

        # damp horizontal velocity right above the pad to keep the lander upright
        if abs(x_target) < 20 and y_target < 60:
            smoothed[0] *= 0.3

        # save current prediction for the next frame and return [x_vel, y_vel]
        self.prev_pred = smoothed
        return smoothed