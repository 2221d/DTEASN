import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import time
from sklearn.neighbors import NearestNeighbors  # 用于加速邻域搜索
from sklearn.metrics import precision_score, recall_score, f1_score  # Metrics for evaluation
import concurrent.futures
import csv
# Custom event dataset to handle AEDAT files
def read_aedat_file(file_path, augment=False):
    events = []
    if not os.path.isfile(file_path):
        print(f"File not found: {file_path}")
        return events

    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 4:
                try:
                    timestamp = float(parts[0]) / 1e6  # Convert to seconds (optional)
                    x = int(parts[1])
                    y = int(parts[2])
                    polarity = int(parts[3])
                    if polarity not in [0, 1]:
                        continue
                    events.append((timestamp, x, y, polarity))  # Append the event as a tuple
                except ValueError:
                    continue

    # Apply data augmentation if specified
    if augment:
        events = augment_event_data(events)

    return events

class EventDataset(Dataset):
    def __init__(self, file_list, augment=False, log_file='unrecognized_files.txt'):
        self.samples = []
        self.labels = []
        self.log_file = log_file
        self.file_paths = []  # To store the file paths
        self.augment = augment  # Add augment flag

        for fp, lab in file_list:
            evs = read_aedat_file(fp, augment=self.augment)
            if not evs:
                # Log files that could not be recognized
                with open(self.log_file, 'a') as log:
                    log.write(f"Unrecognized file: {fp}\n")
            self.samples.append(evs)  # Store raw event data
            self.labels.append(lab)
            self.file_paths.append(fp)  # Store the file path for each sample

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        # Return raw events without tensor conversion, now also return file path
        return self.samples[i], self.labels[i], self.file_paths[i]  # Include file path


# Custom data augmentation to enhance event data
def augment_event_data(events, max_translation=5, max_rotation=30, drop_probability=0.1):
    """
    Randomly translate and rotate the event stream, and apply random event drop.
    """
    translation = np.random.randint(-max_translation, max_translation + 1, size=2)
    rotation_angle = np.random.uniform(-max_rotation, max_rotation)  # In degrees

    new_events = []
    for event in events:
        timestamp, x, y, polarity = event

        # Randomly drop events based on drop_probability
        if np.random.rand() < drop_probability:
            continue

        # Apply translation
        x += translation[0]
        y += translation[1]

        # Apply rotation (around origin)
        angle_rad = np.deg2rad(rotation_angle)
        x_new = int(x * np.cos(angle_rad) - y * np.sin(angle_rad))
        y_new = int(x * np.sin(angle_rad) + y * np.cos(angle_rad))

        # Ensure the events stay within reasonable bounds (e.g., within the grid size)
        new_events.append((timestamp, x_new, y_new, polarity))

    return new_events


# Optimized Attention Mechanism using KD-Tree for faster nearest neighbor search
def optimized_event_attention(events, time_window=0.02, distance_threshold=10.0, max_neighbors=10):
    """
    Compute attention-weighted events without logging intermediate progress.
    """
    # Convert events into numpy arrays
    events_np = np.array(events)
    timestamps = events_np[:, 0]
    x_coords = events_np[:, 1]
    y_coords = events_np[:, 2]

    # Build nearest neighbors model
    nbrs = NearestNeighbors(
        n_neighbors=max_neighbors,
        algorithm='ball_tree',
        radius=distance_threshold
    )
    nbrs.fit(np.column_stack((x_coords, y_coords)))

    weighted_events = []
    for event in events:
        timestamp1, x1, y1, polarity1 = event
        weight = 1.0

        # Find spatial neighbors
        distances, indices = nbrs.kneighbors([[x1, y1]])
        # Filter by time window
        valid = [
            idx for idx in indices[0]
            if abs(timestamps[idx] - timestamp1) <= time_window
        ]
        # Accumulate attention weight
        for idx in valid:
            spatial_dist = distances[0][np.where(indices[0] == idx)[0][0]]
            time_diff = abs(timestamp1 - timestamps[idx])
            weight += np.exp(-spatial_dist) * np.exp(-time_diff)

        weighted_events.append((timestamp1, x1, y1, polarity1, weight))

    return weighted_events


def collate_fn(batch):
    events, labels, file_paths = zip(*batch)  # Unpack file paths as well

    # Pad the event sequences to the same length using zero-padding
    max_len = max(len(seq) for seq in events)  # Find the longest sequence length
    padded_events = []
    for seq in events:
        padded_seq = seq + [(0, 0, 0, 0)] * (max_len - len(seq))  # Pad with zeros
        padded_events.append(padded_seq)

    return padded_events, labels, file_paths  # Return file paths along with data


class LIFNeuron:
    def __init__(self, tau=20.0, v_rest=0.0, v_th=1.0, v_reset=0.0, dt=1.0):
        self.tau = tau  # Membrane time constant
        self.v_rest = v_rest  # Resting potential
        self.v_th = v_th  # Threshold potential
        self.v_reset = v_reset  # Reset potential
        self.dt = dt  # Time step

        self.v = self.v_rest  # Initial membrane potential

    def forward(self, events, attention_weights=None):
        """
        Process the events through the LIF neuron model.
        events: List of events (timestamp, x, y, polarity)
        attention_weights: List of weights based on event importance (optional)
        Returns the spike output of the neuron
        """
        spikes = []
        for i, event in enumerate(events):
            timestamp, x, y, polarity = event[:4]
            weight = attention_weights[i] if attention_weights else 1.0  # Apply attention weight if provided

            # Update the membrane potential based on polarity of the event
            if polarity == 1:  # Polarity 1 means increase membrane potential
                self.v += weight  # Apply attention weight to the membrane potential update
            else:  # Polarity 0 means decrease membrane potential
                self.v -= weight

            # Check if the membrane potential exceeds the threshold
            if self.v >= self.v_th:
                spikes.append(1)  # Spike emitted
                self.v = self.v_reset  # Reset the membrane potential
            else:
                spikes.append(0)  # No spike
        return spikes


class SNN(torch.nn.Module):
    def __init__(self, num_neurons=200, num_classes=3, learning_rate=0.00005):
        super(SNN, self).__init__()
        self.num_neurons   = num_neurons
        self.num_classes   = num_classes
        self.learning_rate = learning_rate

        # —— 只保留突触权重 —— #
        self.weights = np.full(self.num_neurons, 0.1, dtype=np.float32)

        # —— LIF 神经元 —— #
        self.lif = LIFNeuron()

        # —— 读出层权重 —— #
        self.readout = np.random.normal(0, 0.01, size=(num_neurons, num_classes)).astype(np.float32)

    def spatial_weight(self, x1, y1, x2, y2, tau_s=5.0):
        return np.exp(-np.hypot(x1 - x2, y1 - y2) / tau_s)

    def temporal_weight(self, t1, t2, tau_t=0.02):
        return np.exp(-abs(t1 - t2) / tau_t)

    def train_step(self, event_stream, target_label, sample_pairs=20000):

        weighted = optimized_event_attention(event_stream)
        spikes = np.zeros(self.num_neurons, dtype=int)

        for ts, x, y, p, attn_w in weighted:
            idx = (x + y) % self.num_neurons
            dv = self.weights[idx] * (1 if p == 1 else -1) * attn_w
            self.lif.v = (
                self.lif.v_rest
                + (self.lif.v - self.lif.v_rest) * np.exp(-self.lif.dt / self.lif.tau)
                + dv
            )
            if self.lif.v >= self.lif.v_th:
                spikes[idx] = 1
                self.lif.v = self.lif.v_reset
                # —— 用 optimized_event_attention 中的 attn_w 更新突触权重 —— #
                self.weights[idx] += attn_w
                self.weights[idx] = np.clip(self.weights[idx], 0.0, 1.0)

        # —— 2) Readout 层预测并计算自创损失 —— #
        scores = spikes @ self.readout               # (num_classes,)
        pred   = int(np.argmax(scores))              # ∈ {0,1,2}

        # 子采样计算时空权重，避免 O(N^2)
        N = len(event_stream)
        M = min(sample_pairs, N * (N - 1) // 2)
        if M > 0:
            ev_arr = np.array(event_stream)
            i_idx = np.random.randint(0, N, size=M)
            j_idx = np.random.randint(0, N, size=M)
            t1, t2 = ev_arr[i_idx, 0], ev_arr[j_idx, 0]
            x1, y1 = ev_arr[i_idx, 1], ev_arr[i_idx, 2]
            x2, y2 = ev_arr[j_idx, 1], ev_arr[j_idx, 2]
            tw = np.exp(-np.abs(t1 - t2) / 0.02)
            sw = np.exp(-np.hypot(x1 - x2, y1 - y2) / 5.0)
        else:
            tw = sw = np.array([1.0], dtype=np.float32)

        loss_neuron = np.zeros(self.num_neurons, dtype=np.float32)
        if pred != target_label:
            loss_neuron[pred]         = np.sum(tw * sw * (spikes[pred]         - 1) ** 2)
            loss_neuron[target_label] = np.sum(tw * sw * (spikes[target_label] - 0) ** 2)
        total_loss = np.sum(loss_neuron) / (len(tw) + 1e-9)

        # —— 3) 感知机式更新 readout 层权重 —— #
        # 增强真类通路，抑制误类通路
        self.readout[:, target_label] += self.learning_rate * spikes
        self.readout[:, pred]         -= self.learning_rate * spikes

        return pred, total_loss

    def predict(self, event_stream):
        """
        仅做推断，不更新任何权重，返回 predicted_label ∈ {0,1,2}
        """
        weighted = optimized_event_attention(event_stream)
        spikes = np.zeros(self.num_neurons, dtype=int)
        for ts, x, y, p, attn_w in weighted:
            idx = (x + y) % self.num_neurons
            dv = self.weights[idx] * (1 if p == 1 else -1) * attn_w
            self.lif.v = (
                self.lif.v_rest
                + (self.lif.v - self.lif.v_rest) * np.exp(-self.lif.dt / self.lif.tau)
                + dv
            )
            if self.lif.v >= self.lif.v_th:
                spikes[idx] = 1
                self.lif.v = self.lif.v_reset

        scores = spikes @ self.readout
        return int(np.argmax(scores))


def collect_file_list(track_root, split):
    lst = []
    for cls in ("0", "1", "2"):  # Assume 3 classes
        d = os.path.join(track_root, split, cls)
        for f in os.listdir(d):
            if f.endswith(".aedat"):
                lst.append((os.path.join(d, f), int(cls)))  # Store filepath and class label
    return lst


def train_snn(track_root, out_dir, device, epochs, batch_size, lr, log_file='unrecognized_files.txt'):
    # 1. 列出 train 和 test 数据
    train_list = collect_file_list(track_root, "train")
    test_list  = collect_file_list(track_root, "test")
    log_path = os.path.join(out_dir, "train_log.csv")
    # 写入表头（如果文件不存在）
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "train_acc", "train_precision", "train_recall", "train_f1", "train_loss",
                "test_acc",  "test_precision",  "test_recall",  "test_f1",  "test_loss",
                # —— 新增 7 列 —— #
                "param_mem_kb",
                "avg_latency_ms", "throughput_sps",
                "total_spikes", "energy_uJ", "AEP", "spike_eff",
                "best_acc"
            ])

    best_accuracy = 0.0
    prev_train = prev_test = None

    # —— 在循环外预计算模型参数大小 —— #
    model = SNN(num_neurons=500, num_classes=3, learning_rate=lr)
    param_mem_kb = (model.weights.nbytes + model.readout.nbytes) / 1024.0

    # 2. 构造 DataLoader，启用数据增强
    train_loader = DataLoader(
        EventDataset(train_list, augment=True, log_file=log_file),  # Use augment=True here
        batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=4
    )
    test_loader = DataLoader(
        EventDataset(test_list, augment=False, log_file=log_file),  # Disable augmentation for test
        batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=4
    )
    # 3. 初始化模型
    model = SNN(num_neurons=500, num_classes=3, learning_rate=lr)
    model.to(device)
    print(f"Model moved to device: {device}")

    for ep in range(1, epochs + 1):
        # 打印上一轮的概览
        if prev_train is not None:
            print(f"[Summary] Last Epoch {ep-1}: Train Acc {prev_train:.2f}% | Test Acc {prev_test:.2f}% | Best {best_accuracy:.2f}%")

        print(f"\n=== Starting Epoch {ep}/{epochs} ===")

        # ——— 训练阶段 ———
        model.train()
        correct_train = total_train = 0
        y_true_train = []
        y_pred_train = []
        unrecognized_files = []
        incorrect_train_samples = []
        train_losses = []
        for inputs, targets, file_paths in train_loader:
            for event_stream, target, fp in zip(inputs, targets, file_paths):
                if len(event_stream) == 0:
                    unrecognized_files.append(fp)
                    continue

                pred, loss = model.train_step(event_stream, int(target))
                train_losses.append(loss)         # ← 记录 loss

                correct_train += (pred == int(target))
                total_train   += 1
                y_true_train.append(int(target))
                y_pred_train.append(pred)

                if pred != int(target):
                    incorrect_train_samples.append((fp, pred, int(target)))

        # 训练指标
        train_acc       = correct_train / total_train * 100
        train_precision = precision_score(y_true_train, y_pred_train, average='weighted', zero_division=0)
        train_recall    = recall_score(   y_true_train, y_pred_train, average='weighted', zero_division=0)
        train_f1        = f1_score(       y_true_train, y_pred_train, average='weighted', zero_division=0)
        train_loss = float(np.mean(train_losses)) if train_losses else 0.0  # ← 平均 loss

        print(f"Epoch {ep}/{epochs} - Train Acc: {train_acc:.2f}%")
        print(f"              Precision: {train_precision:.2f}, Recall: {train_recall:.2f}, F1: {train_f1:.2f}")

        if unrecognized_files:
            print(f"Unrecognized files during Epoch {ep}:")
            for fp in unrecognized_files:
                print(f"  {fp}")

        if incorrect_train_samples:
            print(f"Incorrect samples during Epoch {ep} (Train):")
            for fp, p, t in incorrect_train_samples:
                print(f"  Sample: {fp}, Predicted: {p}, Target: {t}")

        # ——— 测试阶段 ———
        model.eval()
        correct_test = total_test = 0
        y_true_test = []
        y_pred_test = []
        incorrect_test_samples = []
        test_losses = []

        # —— 用于计算延迟 & 脉冲总数 —— #
        total_spikes = 0
        total_inference_time = 0.0

        with torch.no_grad():
            for inputs, targets, file_paths in test_loader:
                for event_stream, target, fp in zip(inputs, targets, file_paths):
                    if len(event_stream) == 0:
                        with open(log_file, 'a') as log:
                            log.write(f"Unrecognized file in testing: {fp}\n")
                        continue

                    # —— 推理 & 延迟测量 —— #
                    t0 = time.time()
                    pred = model.predict(event_stream)
                    latency = time.time() - t0
                    total_inference_time += latency

                    # —— 统计脉冲数 —— #
                    weighted = optimized_event_attention(event_stream)
                    spikes = np.zeros(model.num_neurons, dtype=int)
                    for ts, x, y, p, attn_w in weighted:
                        idx = (x + y) % model.num_neurons
                        dv = model.weights[idx] * (1 if p==1 else -1) * attn_w
                        model.lif.v = (
                            model.lif.v_rest
                            + (model.lif.v - model.lif.v_rest) * np.exp(-model.lif.dt/model.lif.tau)
                            + dv
                        )
                        if model.lif.v >= model.lif.v_th:
                            spikes[idx] = 1
                            model.lif.v = model.lif.v_reset
                    total_spikes += spikes.sum()

                    # —— 按原逻辑计算 test loss —— #
                    _, loss = model.train_step(event_stream, int(target))
                    test_losses.append(loss)

                    correct_test += (pred == int(target))
                    total_test   += 1
                    y_true_test.append(int(target))
                    y_pred_test.append(pred)

                    if pred != int(target):
                        incorrect_test_samples.append((fp, pred, int(target)))

        # 测试指标
        test_acc       = correct_test / total_test * 100
        test_precision = precision_score(y_true_test, y_pred_test, average='weighted', zero_division=0)
        test_recall    = recall_score(   y_true_test, y_pred_test, average='weighted', zero_division=0)
        test_f1        = f1_score(       y_true_test, y_pred_test, average='weighted', zero_division=0)
        test_loss = float(np.mean(test_losses)) if test_losses else 0.0

        # —— 新增效率指标 —— #
        avg_latency_ms = total_inference_time / total_test * 1000.0
        throughput_sps = total_test / total_inference_time if total_inference_time>0 else 0.0
        energy_uJ      = total_spikes * 1e-6         # 脉冲总数×1 pJ → μJ
        AEP            = test_acc / energy_uJ if energy_uJ>0 else 0.0
        spike_eff      = test_acc / total_spikes if total_spikes>0 else 0.0

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                ep,
                f"{train_acc:.4f}", f"{train_precision:.4f}", f"{train_recall:.4f}", f"{train_f1:.4f}",
                f"{train_loss:.6f}",
                f"{test_acc:.4f}", f"{test_precision:.4f}", f"{test_recall:.4f}", f"{test_f1:.4f}", f"{test_loss:.6f}",
                # —— 写入新增指标 —— #
                f"{param_mem_kb:.2f}",
                f"{avg_latency_ms:.2f}", f"{throughput_sps:.2f}",
                int(total_spikes), f"{energy_uJ:.6f}", f"{AEP:.4f}", f"{spike_eff:.6f}",
                f"{best_accuracy:.4f}"
            ])

        print(f"Epoch {ep}/{epochs} - Test  Acc: {test_acc:.2f}%")
        print(f"              Precision: {test_precision:.2f}, Recall: {test_recall:.2f}, F1: {test_f1:.2f}")

        if incorrect_test_samples:
            print(f"Incorrect samples during Epoch {ep} (Test):")
            for fp, p, t in incorrect_test_samples:
                print(f"  Sample: {fp}, Predicted: {p}, Target: {t}")

        # 更新并保存最佳模型
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            np.save(os.path.join(out_dir, "best_weights.npy"), model.weights.copy())
            print(f"New best test accuracy: {best_accuracy:.2f}% (weights saved)")

        # 记录本轮结果，用于下轮 summary
        prev_train, prev_test = train_acc, test_acc

    print("Training complete.")
