import numpy as np

def record_metric(metric_name, result, metric_file):
    metric_file.write(f"{metric_name}:")
    for i in result:
        metric_file.write(f"\t {i}")
    metric_file.write(f"\n")


def _flatten_batch(x):
    """将输入 (B, N, L) 展平成 (B*N, L)，若为 (N, L) 则保持原状"""
    if x.ndim == 3:
        B, N, L = x.shape
        return x.reshape(B * N, L)
    return x

class MSE:
    def __init__(self, length):
        self.length = length
        self.records = []

    def compute(self, true_values, predicted_values):
        true_values = _flatten_batch(true_values)
        predicted_values = _flatten_batch(predicted_values)
        diff_sq = (predicted_values - true_values) ** 2
        mse_now = np.mean(diff_sq, axis=0)
        self.records.append(mse_now)

    def display(self, metric_file):
        if len(self.records) == 0:
            mean = np.zeros(self.length)
            std = np.zeros(self.length)
        else:
            arr = np.asarray(self.records)
            mean = np.mean(arr, axis=0)
            std = np.std(arr, axis=0)
        # 格式化为字符串 mean±std
        result = [f"{m:.4e}±{s:.4e}" for m, s in zip(mean, std)]
        record_metric(metric_name="MSE", result=result, metric_file=metric_file)


class RMSE:
    def __init__(self, length):
        self.length = length
        self.records = []

    def compute(self, true_values, predicted_values):
        true_values = _flatten_batch(true_values)
        predicted_values = _flatten_batch(predicted_values)
        diff_sq = (predicted_values - true_values) ** 2
        rmse_now = np.sqrt(np.mean(diff_sq, axis=0))
        self.records.append(rmse_now)

    def display(self, metric_file):
        if len(self.records) == 0:
            mean = np.zeros(self.length)
            std = np.zeros(self.length)
        else:
            arr = np.asarray(self.records)
            mean = np.mean(arr, axis=0)
            std = np.std(arr, axis=0)
        result = [f"{m:.4e}±{s:.4e}" for m, s in zip(mean, std)]
        record_metric(metric_name="RMSE", result=result, metric_file=metric_file)


class NRMSE:
    def __init__(self, length, eps=1e-8):
        self.length = length
        self.eps = eps
        self.records = []

    def compute(self, true_values, predicted_values):
        true_values = _flatten_batch(true_values)
        predicted_values = _flatten_batch(predicted_values)

        diff_sq = (predicted_values - true_values) ** 2
        rmse_now = np.sqrt(np.mean(diff_sq, axis=0))

        cur_max = np.max(true_values, axis=0)
        cur_min = np.min(true_values, axis=0)
        ranges = cur_max - cur_min

        nrmse_now = rmse_now / (ranges + self.eps)
        self.records.append(nrmse_now)

    def display(self, metric_file):
        if len(self.records) == 0:
            mean = np.zeros(self.length)
            std = np.zeros(self.length)
        else:
            arr = np.asarray(self.records)
            mean = np.mean(arr, axis=0)
            std = np.std(arr, axis=0)
        result = [f"{m:.4e}±{s:.4e}" for m, s in zip(mean, std)]
        record_metric(metric_name="NRMSE", result=result, metric_file=metric_file)


class VRMSE:
    def __init__(self, length, eps=1e-8):
        self.length = length
        self.eps = eps
        self.records = []

    def compute(self, true_values, predicted_values):
        true_values = _flatten_batch(true_values)
        predicted_values = _flatten_batch(predicted_values)

        diff_sq = (predicted_values - true_values) ** 2
        rmse_now = np.sqrt(np.mean(diff_sq, axis=0))

        std_now = np.std(true_values)

        vrmse_now = rmse_now / (std_now + self.eps)
        self.records.append(vrmse_now)

    def display(self, metric_file):
        if len(self.records) == 0:
            mean = np.zeros(self.length)
            std = np.zeros(self.length)
        else:
            arr = np.asarray(self.records)
            mean = np.mean(arr, axis=0)
            std = np.std(arr, axis=0)
        result = [f"{m:.4e}±{s:.4e}" for m, s in zip(mean, std)]
        record_metric(metric_name="VRMSE", result=result, metric_file=metric_file)


class ME:
    def __init__(self, length):
        self.length = length
        self.records = []

    def compute(self, true_values, predicted_values):
        true_values = _flatten_batch(true_values)
        predicted_values = _flatten_batch(predicted_values)

        diff = np.abs(true_values - predicted_values)
        me_now = np.max(diff, axis=0)
        self.records.append(me_now)

    def display(self, metric_file):
        if len(self.records) == 0:
            mean = np.zeros(self.length)
            std = np.zeros(self.length)
        else:
            arr = np.asarray(self.records)
            mean = np.mean(arr, axis=0)
            std = np.std(arr, axis=0)
        result = [f"{m:.4e}±{s:.4e}" for m, s in zip(mean, std)]
        record_metric(metric_name="ME", result=result, metric_file=metric_file)

