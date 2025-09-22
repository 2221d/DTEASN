import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import time
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import precision_score, recall_score, f1_score
import concurrent.futures
import csv
import argparse
import struct


CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def read_aedat_file(file_path, max_events=15000):

    events = []
    try:
        with open(file_path, 'rb') as f:
            # Skip header
            header_ended = False
            line_count = 0

            while not header_ended and line_count < 100:
                try:
                    line = f.readline()
                    line_count += 1
                    if line.startswith(b'#!END-HEADER') or line.startswith(b'#End Of ASCII Header'):
                        header_ended = True
                        break
                    if len(line) == 0:
                        break
                except:
                    break

            event_count = 0
            while event_count < max_events:
                try:
                    data = f.read(8)
                    if len(data) < 8:
                        break

                    try:
                        addr, ts = struct.unpack('<II', data)
                    except:
                        try:
                            addr, ts = struct.unpack('>II', data)
                        except:
                            continue

                    x = (addr >> 1) & 0x7F
                    y = (addr >> 8) & 0x7F
                    pol = addr & 0x1

                    # 严格的边界检查
                    if 0 <= x < 128 and 0 <= y < 128 and pol in [0, 1]:
                        # 添加时间戳合理性检查
                        if ts > 0 and (len(events) == 0 or ts >= events[-1][0]):
                            events.append((ts, x, y, pol))
                            event_count += 1

                except Exception:
                    continue

    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return []

    return sorted(events)


class EventDataset(Dataset):
    def __init__(self, file_list, augment=False, log_file='unrecognized_files.txt'):
        self.samples = []
        self.labels = []
        self.log_file = log_file
        self.file_paths = []
        self.augment = augment

        print(f"Initializing EventDataset with {len(file_list)} files...")

        processed_count = 0
        for i, (fp, lab) in enumerate(file_list):
            if i % 100 == 0:
                print(f"Processing file {i + 1}/{len(file_list)}: {os.path.basename(fp)}")

            try:

                evs = read_aedat_file(fp)


                if self.augment and evs:
                    evs = augment_event_data(evs)

                if not evs:

                    with open(self.log_file, 'a') as log:
                        log.write(f"Unrecognized file: {fp}\n")

                self.samples.append(evs)
                self.labels.append(lab)
                self.file_paths.append(fp)
                processed_count += 1

            except Exception as e:
                print(f"Error processing file {fp}: {e}")

                self.samples.append([])
                self.labels.append(lab)
                self.file_paths.append(fp)

        print(f"EventDataset initialized: {processed_count} files processed successfully")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i], self.labels[i], self.file_paths[i]


def augment_event_data(events, max_translation=5, max_rotation=30, drop_probability=0.1):

    if not events:
        return events

    translation = np.random.randint(-max_translation, max_translation + 1, size=2)
    rotation_angle = np.random.uniform(-max_rotation, max_rotation)

    new_events = []
    for event in events:
        timestamp, x, y, polarity = event


        if np.random.rand() < drop_probability:
            continue


        x += translation[0]
        y += translation[1]


        angle_rad = np.deg2rad(rotation_angle)
        x_new = int(x * np.cos(angle_rad) - y * np.sin(angle_rad))
        y_new = int(x * np.sin(angle_rad) + y * np.cos(angle_rad))


        if 0 <= x_new < 128 and 0 <= y_new < 128:
            new_events.append((timestamp, x_new, y_new, polarity))

    return new_events


def optimized_event_attention(events, time_window=0.02, distance_threshold=10.0, max_neighbors=10):

    if not events:
        return []

    events_np = np.array(events)
    timestamps = events_np[:, 0]
    x_coords = events_np[:, 1]
    y_coords = events_np[:, 2]


    nbrs = NearestNeighbors(
        n_neighbors=min(max_neighbors, len(events)),
        algorithm='ball_tree',
        radius=distance_threshold
    )
    nbrs.fit(np.column_stack((x_coords, y_coords)))

    weighted_events = []
    for event in events:
        timestamp1, x1, y1, polarity1 = event
        weight = 1.0


        distances, indices = nbrs.kneighbors([[x1, y1]])

        valid = [
            idx for idx in indices[0]
            if abs(timestamps[idx] - timestamp1) <= time_window
        ]

        for idx in valid:
            spatial_dist = distances[0][np.where(indices[0] == idx)[0][0]]
            time_diff = abs(timestamp1 - timestamps[idx])
            weight += np.exp(-spatial_dist) * np.exp(-time_diff)

        weighted_events.append((timestamp1, x1, y1, polarity1, weight))

    return weighted_events


def collate_fn(batch):

    events, labels, file_paths = zip(*batch)

    max_len = max((len(seq) for seq in events if seq), default=0)
    if max_len == 0:
        return [], [], []

    padded_events = []
    for seq in events:
        if seq:
            padded_seq = seq + [(0, 0, 0, 0)] * (max_len - len(seq))
        else:
            padded_seq = [(0, 0, 0, 0)] * max_len
        padded_events.append(padded_seq)

    return padded_events, labels, file_paths


class LIFNeuron:


    def __init__(self, tau=20.0, v_rest=0.0, v_th=1.0, v_reset=0.0, dt=1.0):
        self.tau = tau
        self.v_rest = v_rest
        self.v_th = v_th
        self.v_reset = v_reset
        self.dt = dt
        self.v = self.v_rest

    def forward(self, events, attention_weights=None):

        spikes = []
        for i, event in enumerate(events):
            timestamp, x, y, polarity = event[:4]
            weight = attention_weights[i] if attention_weights else 1.0

            if polarity == 1:
                self.v += weight
            else:
                self.v -= weight

            if self.v >= self.v_th:
                spikes.append(1)
                self.v = self.v_reset
            else:
                spikes.append(0)
        return spikes


class SNN(torch.nn.Module):


    def __init__(self, num_neurons=200, num_classes=10, learning_rate=0.00005):
        super(SNN, self).__init__()
        self.num_neurons = num_neurons
        self.num_classes = num_classes
        self.learning_rate = learning_rate


        self.weights = np.full(self.num_neurons, 0.1, dtype=np.float32)


        self.lif = LIFNeuron()


        self.readout = np.random.normal(0, 0.01, size=(num_neurons, num_classes)).astype(np.float32)

    def spatial_weight(self, x1, y1, x2, y2, tau_s=5.0):
        return np.exp(-np.hypot(x1 - x2, y1 - y2) / tau_s)

    def temporal_weight(self, t1, t2, tau_t=0.02):
        return np.exp(-abs(t1 - t2) / tau_t)

    def train_step(self, event_stream, target_label, sample_pairs=20000):

        if not event_stream:
            return 0, 0.0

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

                self.weights[idx] += attn_w
                self.weights[idx] = np.clip(self.weights[idx], 0.0, 1.0)


        scores = spikes @ self.readout
        pred = int(np.argmax(scores))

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
            loss_neuron[pred] = np.sum(tw * sw * (spikes[pred] - 1) ** 2)
            loss_neuron[target_label] = np.sum(tw * sw * (spikes[target_label] - 0) ** 2)
        total_loss = np.sum(loss_neuron) / (len(tw) + 1e-9)


        self.readout[:, target_label] += self.learning_rate * spikes
        self.readout[:, pred] -= self.learning_rate * spikes

        return pred, total_loss

    def predict(self, event_stream):

        if not event_stream:
            return 0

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


def collect_file_list(dataset_root, split):

    file_list = []
    split_dir = os.path.join(dataset_root, split)

    if not os.path.exists(split_dir):
        print(f"Warning: Split directory not found: {split_dir}")
        return file_list

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"Warning: Class directory not found: {class_dir}")
            continue

        class_idx = CLASS_TO_IDX[class_name]

        for filename in os.listdir(class_dir):
            if filename.lower().endswith('.aedat'):
                file_path = os.path.join(class_dir, filename)
                file_list.append((file_path, class_idx))

    print(f"Found {len(file_list)} files in {split} split")
    return file_list


def ensure_dir_exists(dir_path):

    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def train_snn(dataset_root, out_dir, device, epochs, batch_size, lr, log_file='unrecognized_files.txt'):

    print(f"Using dataset from: {dataset_root}")
    print(f"Output directory: {out_dir}")


    print("Collecting file lists...")
    train_list = collect_file_list(dataset_root, "train")
    test_list = collect_file_list(dataset_root, "test")

    if not train_list:
        print("Error: No training files found!")
        return
    if not test_list:
        print("Error: No test files found!")
        return

    print("Limiting dataset size for testing...")
    train_list = train_list[:1000]
    test_list = test_list[:300]
    print(f"Using {len(train_list)} training files and {len(test_list)} test files for quick testing")

    log_path = os.path.join(out_dir, "train_log.csv")

    # 写入CSV表头
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "train_acc", "train_precision", "train_recall", "train_f1", "train_loss",
                "test_acc", "test_precision", "test_recall", "test_f1", "test_loss",
                "param_mem_kb",
                "avg_latency_ms", "throughput_sps",
                "total_spikes", "energy_uJ", "AEP", "spike_eff",
                "best_acc"
            ])

    best_accuracy = 0.0
    prev_train = prev_test = None

    print("Initializing SNN model...")
    model = SNN(num_neurons=500, num_classes=10, learning_rate=lr)  # CIFAR10有10个类别
    param_mem_kb = (model.weights.nbytes + model.readout.nbytes) / 1024.0


    print("Creating datasets...")
    train_dataset = EventDataset(train_list, augment=True, log_file=log_file)
    test_dataset = EventDataset(test_list, augment=False, log_file=log_file)

    print("Creating data loaders...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )

    print(f"Model initialized with {model.num_neurons} neurons, {model.num_classes} classes")
    print(f"Training samples: {len(train_list)}, Test samples: {len(test_list)}")
    print("Starting training...")

    for ep in range(1, epochs + 1):

        if prev_train is not None:
            print(
                f"[Summary] Last Epoch {ep - 1}: Train Acc {prev_train:.2f}% | Test Acc {prev_test:.2f}% | Best {best_accuracy:.2f}%")

        print(f"\n=== Starting Epoch {ep}/{epochs} ===")


        print("Training phase...")
        correct_train = total_train = 0
        y_true_train = []
        y_pred_train = []
        unrecognized_files = []
        incorrect_train_samples = []
        train_losses = []

        batch_count = 0
        for inputs, targets, file_paths in train_loader:
            batch_count += 1
            if batch_count % 10 == 0:
                print(f"Processing training batch {batch_count}")

            if not inputs:
                continue

            for event_stream, target, fp in zip(inputs, targets, file_paths):
                if len(event_stream) == 0:
                    unrecognized_files.append(fp)
                    continue

                pred, loss = model.train_step(event_stream, int(target))
                train_losses.append(loss)

                correct_train += (pred == int(target))
                total_train += 1
                y_true_train.append(int(target))
                y_pred_train.append(pred)

                if pred != int(target):
                    incorrect_train_samples.append((fp, pred, int(target)))


        train_acc = correct_train / total_train * 100 if total_train > 0 else 0
        train_precision = precision_score(y_true_train, y_pred_train, average='weighted',
                                          zero_division=0) if y_true_train else 0
        train_recall = recall_score(y_true_train, y_pred_train, average='weighted',
                                    zero_division=0) if y_true_train else 0
        train_f1 = f1_score(y_true_train, y_pred_train, average='weighted', zero_division=0) if y_true_train else 0
        train_loss = float(np.mean(train_losses)) if train_losses else 0.0

        print(f"Epoch {ep}/{epochs} - Train Acc: {train_acc:.2f}%")
        print(f"              Precision: {train_precision:.2f}, Recall: {train_recall:.2f}, F1: {train_f1:.2f}")

        print("Testing phase...")
        correct_test = total_test = 0
        y_true_test = []
        y_pred_test = []
        incorrect_test_samples = []
        test_losses = []


        total_spikes = 0
        total_inference_time = 0.0

        batch_count = 0
        for inputs, targets, file_paths in test_loader:
            batch_count += 1
            if batch_count % 10 == 0:
                print(f"Processing test batch {batch_count}")

            if not inputs:
                continue

            for event_stream, target, fp in zip(inputs, targets, file_paths):
                if len(event_stream) == 0:
                    with open(log_file, 'a') as log:
                        log.write(f"Unrecognized file in testing: {fp}\n")
                    continue


                t0 = time.time()
                pred = model.predict(event_stream)
                latency = time.time() - t0
                total_inference_time += latency

                weighted = optimized_event_attention(event_stream)
                spikes = np.zeros(model.num_neurons, dtype=int)
                for ts, x, y, p, attn_w in weighted:
                    idx = (x + y) % model.num_neurons
                    dv = model.weights[idx] * (1 if p == 1 else -1) * attn_w
                    model.lif.v = (
                            model.lif.v_rest
                            + (model.lif.v - model.lif.v_rest) * np.exp(-model.lif.dt / model.lif.tau)
                            + dv
                    )
                    if model.lif.v >= model.lif.v_th:
                        spikes[idx] = 1
                        model.lif.v = model.lif.v_reset
                total_spikes += spikes.sum()


                _, loss = model.train_step(event_stream, int(target))
                test_losses.append(loss)

                correct_test += (pred == int(target))
                total_test += 1
                y_true_test.append(int(target))
                y_pred_test.append(pred)

                if pred != int(target):
                    incorrect_test_samples.append((fp, pred, int(target)))


        test_acc = correct_test / total_test * 100 if total_test > 0 else 0
        test_precision = precision_score(y_true_test, y_pred_test, average='weighted',
                                         zero_division=0) if y_true_test else 0
        test_recall = recall_score(y_true_test, y_pred_test, average='weighted', zero_division=0) if y_true_test else 0
        test_f1 = f1_score(y_true_test, y_pred_test, average='weighted', zero_division=0) if y_true_test else 0
        test_loss = float(np.mean(test_losses)) if test_losses else 0.0


        avg_latency_ms = total_inference_time / total_test * 1000.0 if total_test > 0 else 0
        throughput_sps = total_test / total_inference_time if total_inference_time > 0 else 0.0
        energy_uJ = total_spikes * 1e-6
        AEP = test_acc / energy_uJ if energy_uJ > 0 else 0.0
        spike_eff = test_acc / total_spikes if total_spikes > 0 else 0.0


        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                ep,
                f"{train_acc:.4f}", f"{train_precision:.4f}", f"{train_recall:.4f}", f"{train_f1:.4f}",
                f"{train_loss:.6f}",
                f"{test_acc:.4f}", f"{test_precision:.4f}", f"{test_recall:.4f}", f"{test_f1:.4f}", f"{test_loss:.6f}",
                f"{param_mem_kb:.2f}",
                f"{avg_latency_ms:.2f}", f"{throughput_sps:.2f}",
                int(total_spikes), f"{energy_uJ:.6f}", f"{AEP:.4f}", f"{spike_eff:.6f}",
                f"{best_accuracy:.4f}"
            ])

        print(f"Epoch {ep}/{epochs} - Test  Acc: {test_acc:.2f}%")
        print(f"              Precision: {test_precision:.2f}, Recall: {test_recall:.2f}, F1: {test_f1:.2f}")


        if test_acc > best_accuracy:
            best_accuracy = test_acc
            np.save(os.path.join(out_dir, "best_weights.npy"), model.weights.copy())
            print(f"New best test accuracy: {best_accuracy:.2f}% (weights saved)")

        prev_train, prev_test = train_acc, test_acc

    print("Training complete.")


def main():

    parser = argparse.ArgumentParser(description='CIFAR10-DVS SNN Training')
    parser.add_argument('--dataset-root', type=str, default=r'',
                        help='CIFAR10-DVS dataset root directory')
    parser.add_argument('--out-dir', type=str, default=r'',
                        help='output directory')
    parser.add_argument('--device', type=str, default='cuda', help='device (cuda or cpu)')
    parser.add_argument('--epochs', type=int, default=400, help='number of epochs')
    parser.add_argument('--batch', type=int, default=128, help='batch size')
    parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')

    args = parser.parse_args()


    ensure_dir_exists(args.out_dir)


    if not os.path.exists(args.dataset_root):
        print(f"Error: Dataset root directory not found: {args.dataset_root}")
        print("Please make sure the CIFAR10-DVS dataset is located at the specified path.")
        return

    print("=== CIFAR10-DVS SNN Training ===")
    print(f"Dataset root: {args.dataset_root}")
    print(f"Output directory: {args.out_dir}")
    print(f"Device: {args.device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch}")
    print(f"Learning rate: {args.lr}")

    # 开始训练
    train_snn(
        dataset_root=args.dataset_root,
        out_dir=args.out_dir,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr
    )


if __name__ == "__main__":
    main()
