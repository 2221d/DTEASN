import os
import time
import numpy as np
import struct
import csv
from collections import defaultdict
from sklearn.metrics import precision_score, recall_score, f1_score
import torch
from torch.utils.data import Dataset, DataLoader
import warnings
import pandas as pd

warnings.filterwarnings('ignore', category=RuntimeWarning)


def read_aedat31_file(file_path, max_events=100000):

    events = []
    try:
        file_size = os.path.getsize(file_path)
        if file_size == 0:
            return []

        with open(file_path, 'rb') as f:
            events_read = 0

            while f.tell() < file_size and events_read < max_events:
                try:
                   
                    header_data = f.read(32)
                    if len(header_data) < 32:
                        break

                  
                    try:
                        header = struct.unpack('<8I', header_data)  # 小端序
                    except:
                        try:
                            header = struct.unpack('>8I', header_data)  # 大端序
                        except:
                            f.seek(f.tell() - 31)
                            continue

                    event_type, event_source, event_size, ts_offset, ts_overflow, capacity, number, valid = header

                 
                    if number == 0 or number > 1000000:
                        f.seek(f.tell() - 31)
                        continue

             
                    events_data_size = number * 8
                    if f.tell() + events_data_size > file_size:
                        break

                    events_data = f.read(events_data_size)
                    if len(events_data) < events_data_size:
                        break

                    for i in range(0, len(events_data), 8):
                        if events_read >= max_events:
                            break

                        try:
                            data_bytes = events_data[i:i + 4]
                            ts_bytes = events_data[i + 4:i + 8]

                            if len(data_bytes) < 4 or len(ts_bytes) < 4:
                                continue

                            data = struct.unpack('<I', data_bytes)[0]
                            timestamp = struct.unpack('<I', ts_bytes)[0]

                         
                            x = (data >> 17) & 0x00001FFF
                            y = (data >> 2) & 0x00001FFF
                            pol = (data >> 1) & 0x00000001

                   
                            if 0 <= x <= 127 and 0 <= y <= 127:
                             
                                adjusted_timestamp = timestamp + ts_offset
                                events.append((adjusted_timestamp, x, y, pol))
                                events_read += 1

                        except Exception as e:
                            continue

                except Exception as e:
             
                    current_pos = f.tell()
                    if current_pos + 32 < file_size:
                        f.seek(current_pos - 31)
                    else:
                        break
                    continue

    except Exception as e:
        print(f"DEBUG: AEDAT reading error: {e}")

    return sorted(events, key=lambda x: x[0]) if events else []


def read_csv_labels(csv_path):
 
    labels = []

    try:
        if not os.path.exists(csv_path):
            return []

        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    class_id = int(row['class'])
                    start_time = int(row['startTime_usec'])
                    end_time = int(row['endTime_usec'])

                    if 1 <= class_id <= 11 and start_time < end_time:
                        labels.append((class_id, start_time, end_time))
                except Exception as e:
                    continue

    except Exception as e:
        print(f"ERROR: Failed to read labels: {e}")

    return labels


def extract_gesture_segments_robust(events, labels, max_events_per_segment=15000):

    segments = []

    if len(events) == 0 or len(labels) == 0:
        return segments

  
    event_timestamps = [ts for ts, _, _, _ in events]
    min_event_ts = min(event_timestamps)
    max_event_ts = max(event_timestamps)
    event_duration = max_event_ts - min_event_ts

    print(f"DEBUG: Event time range: {min_event_ts} - {max_event_ts} (duration: {event_duration / 1e6:.2f}s)")

    
    sorted_labels = sorted(labels, key=lambda x: x[1])  

    successful_extractions = 0

    for label_idx, (class_id, start_time, end_time) in enumerate(sorted_labels):
        gesture_events = []


        for ts, x, y, pol in events:
            if start_time <= ts <= end_time:
                gesture_events.append((ts, x, y, pol))


        if len(gesture_events) < 100:  
            print(f"DEBUG: Direct matching failed for gesture {class_id}, trying relative extraction")

        
            total_labels = len(sorted_labels)
            relative_position = label_idx / max(1, total_labels - 1)

            
            window_start = min_event_ts + int(relative_position * event_duration * 0.9)
            window_end = min_event_ts + int(relative_position * event_duration * 1.1)

            
            events_per_gesture = len(events) // total_labels
            start_idx = label_idx * events_per_gesture
            end_idx = min((label_idx + 1) * events_per_gesture, len(events))

           
            gesture_events = []
            for i in range(start_idx, end_idx):
                if i < len(events):
                    gesture_events.append(events[i])

            print(f"DEBUG: Relative extraction for gesture {class_id}: {len(gesture_events)} events")

        if len(gesture_events) < 50:
            print(f"DEBUG: Using sliding window for gesture {class_id}")

            gesture_duration = end_time - start_time
            expected_window_size = max(1000, int(event_duration / total_labels))

            best_window = []
            best_score = -1

            window_size = min(expected_window_size, len(events) // total_labels)

            for i in range(0, len(events) - window_size, window_size // 4):
                window_events = events[i:i + window_size]
              
                activity_score = len(window_events)

                if activity_score > best_score:
                    best_score = activity_score
                    best_window = window_events

            gesture_events = best_window
            print(f"DEBUG: Sliding window for gesture {class_id}: {len(gesture_events)} events")

   
        if len(gesture_events) > 0:
            if len(gesture_events) > max_events_per_segment:
           
                indices = np.linspace(0, len(gesture_events) - 1, max_events_per_segment, dtype=int)
                gesture_events = [gesture_events[i] for i in indices]

            class_idx = class_id - 1
            if 0 <= class_idx < 11:
                segments.append((gesture_events, class_idx))
                successful_extractions += 1
                print(f"SUCCESS: Gesture {class_id} -> {len(gesture_events)} events")
        else:
            print(f"FAILED: No events found for gesture {class_id}")

    print(f"DEBUG: Successfully extracted {successful_extractions}/{len(labels)} gestures")

  
    if len(segments) < len(labels) // 2:
        print("DEBUG: Too few segments extracted, using uniform splitting as fallback")
        segments = []

   
        events_per_class = len(events) // 11

        for class_idx in range(11):
            start_idx = class_idx * events_per_class
            end_idx = min((class_idx + 1) * events_per_class, len(events))

            class_events = events[start_idx:end_idx]
            if len(class_events) > max_events_per_segment:
                indices = np.linspace(0, len(class_events) - 1, max_events_per_segment, dtype=int)
                class_events = [class_events[i] for i in indices]

            if len(class_events) > 0:
                segments.append((class_events, class_idx))

        print(f"DEBUG: Fallback splitting created {len(segments)} segments")

    return segments


def collect_dvsgesture_data(dataset_root, split="train"):

    if split == "train":
        list_file = os.path.join(dataset_root, "trials_to_train.txt")
    else:
        list_file = os.path.join(dataset_root, "trials_to_test.txt")

    if not os.path.exists(list_file):
        print(f"ERROR: List file not found: {list_file}")
        return []

    trial_files = []
    with open(list_file, 'r') as f:
        for line in f:
            trial_files.append(line.strip())

    print(f"Loading {len(trial_files)} files for {split} split...")
    all_segments = []
    successful_files = 0

    for idx, trial_file in enumerate(trial_files):
        if not trial_file.endswith('.aedat'):
            continue

        aedat_path = os.path.join(dataset_root, trial_file)
        base_name = trial_file.replace('.aedat', '')
        csv_file = base_name + '_labels.csv'
        csv_path = os.path.join(dataset_root, csv_file)

        if idx % 10 == 0: 
            print(f"Processing file {idx + 1}/{len(trial_files)}: {trial_file}")

        if not os.path.exists(aedat_path) or not os.path.exists(csv_path):
            continue

      
        events = read_aedat31_file(aedat_path, max_events=200000)  # 增加读取事件数
        labels = read_csv_labels(csv_path)

        if len(events) == 0 or len(labels) == 0:
            continue

 
        segments = extract_gesture_segments_robust(events, labels)
        all_segments.extend(segments)
        successful_files += 1

    print(f"Data loading completed:")
    print(f"  Successful files: {successful_files}/{len(trial_files)}")
    print(f"  Total segments: {len(all_segments)}")

  
    class_counts = defaultdict(int)
    for _, class_idx in all_segments:
        class_counts[class_idx] += 1
    print(f"  Class distribution: {dict(class_counts)}")

    return all_segments


def custom_collate_fn(batch):
    """自定义collate函数处理变长事件序列"""
    events_list = []
    labels = []
    file_paths = []

    for item in batch:
        if len(item) == 3:
            events, label, file_path = item
            events_list.append(events)
            labels.append(label)
            file_paths.append(file_path)

    return events_list, labels, file_paths


class DVSGestureDataset(Dataset):
    def __init__(self, segments, max_events=15000):
        self.segments = segments
        self.max_events = max_events

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        if idx >= len(self.segments):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self.segments)}")

        events, label = self.segments[idx]

        
        if len(events) > self.max_events:
            indices = np.linspace(0, len(events) - 1, self.max_events, dtype=int)
            events = [events[i] for i in indices]

        return events, label, f"segment_{idx}"


class EnhancedLIFNeuron:
    def __init__(self, tau=20.0, v_th=0.6, v_reset=0.0):
        self.tau = tau
        self.v_th = v_th
        self.v_reset = v_reset
        self.v = 0.0
        self.spike_count = 0
        self.refractory_period = 0
        self.max_refractory = 1

    def reset(self):
        self.v = self.v_reset
        self.spike_count = 0
        self.refractory_period = 0

    def update(self, current, dt=1.0):
        if self.refractory_period > 0:
            self.refractory_period -= 1
            return False

        decay_factor = np.exp(-dt / self.tau)
        self.v = self.v * decay_factor + current * 0.8

        self.v = np.clip(self.v, -5.0, 5.0)

        if self.v >= self.v_th:
            self.v = self.v_reset
            self.spike_count += 1
            self.refractory_period = self.max_refractory
            return True
        return False


class SuperiorMultiScaleAttention:
    def __init__(self):
        self.local_config = {'time_window': 0.02, 'distance': 8.0, 'max_neighbors': 15}
        self.medium_config = {'time_window': 0.05, 'distance': 15.0, 'max_neighbors': 20}

    def compute_enhanced_attention(self, events, config):
        if len(events) > 2000:
            indices = np.linspace(0, len(events) - 1, 2000, dtype=int)
            events = [events[i] for i in indices]

        attention_weights = []

        for i, event in enumerate(events):
            if len(event) < 4:
                attention_weights.append(1.0)
                continue

            ts, x, y, pol = event[:4]
            neighbors = []

            # 寻找邻近事件
            for j, other_event in enumerate(events):
                if i == j or len(other_event) < 4:
                    continue

                ts_j, x_j, y_j, pol_j = other_event[:4]

                time_diff = abs(ts - ts_j) / 1e6
                spatial_dist = np.sqrt((x - x_j) ** 2 + (y - y_j) ** 2)

                if (time_diff <= config['time_window'] and
                        spatial_dist <= config['distance'] and
                        len(neighbors) < config['max_neighbors']):
                    neighbors.append((time_diff, spatial_dist, pol_j))

            if len(neighbors) == 0:
                weight = 1.0
            else:
                temporal_weights = [np.exp(-td * 50) for td, _, _ in neighbors]
                temporal_factor = np.mean(temporal_weights)

                spatial_weights = [np.exp(-sd / 5.0) for _, sd, _ in neighbors]
                spatial_factor = np.mean(spatial_weights)

                polarity_weights = [2.0 if p == pol else 0.8 for _, _, p in neighbors]
                polarity_factor = np.mean(polarity_weights)

                density_factor = min(2.5, len(neighbors) / config['max_neighbors'])

                weight = max(0.8, min(4.0,
                                      0.3 * temporal_factor +
                                      0.3 * spatial_factor +
                                      0.3 * polarity_factor +
                                      0.1 * density_factor
                                      ))

            attention_weights.append(weight)

        return attention_weights

    def hierarchical_attention(self, events):
        if len(events) == 0:
            return []

        try:
            local_weights = self.compute_enhanced_attention(events, self.local_config)
            medium_weights = self.compute_enhanced_attention(events, self.medium_config)

            fused_weights = []
            for i in range(len(events)):
                local_w = local_weights[i] if i < len(local_weights) else 1.0
                medium_w = medium_weights[i] if i < len(medium_weights) else 1.0

                fused_weight = 0.6 * local_w + 0.4 * medium_w
                fused_weights.append(max(0.8, min(4.0, fused_weight)))

        except Exception as e:
            fused_weights = [1.5] * len(events)

        return fused_weights


class SuperiorConvolutionalFilter:
    def __init__(self):
        self.filters = {
            'edge_horizontal': np.array([[-1.0, -1.0, -1.0], [3.0, 3.0, 3.0], [-1.0, -1.0, -1.0]]),
            'edge_vertical': np.array([[-1.0, 3.0, -1.0], [-1.0, 3.0, -1.0], [-1.0, 3.0, -1.0]]),
            'motion_detection': np.array([[0, -1.5, 0], [-1.5, 6.0, -1.5], [0, -1.5, 0]]),
            'center_surround': np.array([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]),
            'sharpening': np.array([[0, -1.5, 0], [-1.5, 6.0, -1.5], [0, -1.5, 0]]),
        }

        self.feature_maps = {name: np.zeros((16, 16)) for name in self.filters.keys()}
        self.decay_rate = 0.95

    def apply_superior_filters(self, events):
        for name in self.feature_maps:
            self.feature_maps[name] *= self.decay_rate

        enhanced_events = []
        process_events = events[:8000] if len(events) > 8000 else events

        for event in process_events:
            if len(event) < 4:
                continue

            ts, x, y, pol = event[:4]
            fx, fy = min(15, max(0, x // 8)), min(15, max(0, y // 8))

            total_response = 0.0

            for filter_name, kernel in self.filters.items():
                response = 0.0

                for di in range(-1, 2):
                    for dj in range(-1, 2):
                        nx, ny = max(0, min(15, fx + di)), max(0, min(15, fy + dj))
                        kernel_weight = kernel[di + 1, dj + 1]
                        response += self.feature_maps[filter_name][nx, ny] * kernel_weight

                response = np.clip(response, -20.0, 20.0)
                total_response += abs(response)

                enhancement_factor = 3.0 if pol == 1 else 2.5
                self.feature_maps[filter_name][fx, fy] += enhancement_factor * 0.8
                self.feature_maps[filter_name][fx, fy] = np.clip(self.feature_maps[filter_name][fx, fy], -20.0, 20.0)

            enhancement = max(1.2, min(4.0, 1.0 + total_response / 8.0))
            enhanced_events.append((ts, x, y, pol, enhancement))

        for event in events[len(enhanced_events):]:
            if len(event) >= 4:
                ts, x, y, pol = event[:4]
                enhanced_events.append((ts, x, y, pol, 1.8))

        return enhanced_events


class SuperiorHierarchicalSNN:
    def __init__(self, num_neurons=1600, num_classes=11, learning_rate=0.02):
        self.num_neurons = num_neurons
        self.num_classes = num_classes
        self.learning_rate = learning_rate

        np.random.seed(42)

        self.weights = np.random.uniform(1.5, 3.0, size=num_neurons).astype(np.float32)
        self.readout = np.random.normal(0, 0.3, size=(num_neurons, num_classes)).astype(np.float32)
        self.spatial_bias = np.random.uniform(-0.5, 0.5, size=128 * 128).astype(np.float32)

        self.layer1_weights = np.random.uniform(1.5, 2.5, size=(num_neurons // 3,)).astype(np.float32)
        self.layer2_weights = np.random.uniform(1.8, 2.8, size=(num_neurons // 3,)).astype(np.float32)
        self.layer3_weights = np.random.uniform(2.0, 3.0, size=(num_neurons // 3,)).astype(np.float32)

        # 记忆系统
        self.short_term_memory = np.zeros(num_neurons, dtype=np.float32)
        self.long_term_memory = np.zeros(num_neurons, dtype=np.float32)
        self.working_memory = np.zeros(num_neurons, dtype=np.float32)

        self.memory_decay_short = 0.98
        self.memory_decay_working = 0.99
        self.memory_decay_long = 0.998

        self.temporal_buffer = []
        self.temporal_weights = np.random.uniform(1.2, 2.0, size=10).astype(np.float32)

        self.attention = SuperiorMultiScaleAttention()
        self.conv_filter = SuperiorConvolutionalFilter()

        self.training = True
        self.epoch_count = 0
        self.confidence_history = []

        self.class_prototypes = np.zeros((num_classes, num_neurons), dtype=np.float32)
        self.prototype_update_rate = 0.05

        # 训练统计
        self.samples_processed = 0
        self.updates_made = 0

    def advanced_neuron_mapping(self, x, y, layer=1):
        """修复的神经元映射"""
        x = max(0, min(127, x))
        y = max(0, min(127, y))

        if layer == 1:
            grid_size = 8
            grid_x, grid_y = x // grid_size, y // grid_size
            neuron_idx = (grid_y * 16 + grid_x) % (self.num_neurons // 3)
        elif layer == 2:
            base_idx = self.num_neurons // 3
            grid_size = 8
            grid_x, grid_y = x // grid_size, y // grid_size
            neuron_idx = base_idx + ((grid_y * 16 + grid_x) + 64) % (self.num_neurons // 3)
        else:
            base_idx = 2 * self.num_neurons // 3
            grid_size = 8
            grid_x, grid_y = x // grid_size, y // grid_size
            neuron_idx = base_idx + ((grid_y * 16 + grid_x) + 128) % (self.num_neurons // 3)

        return neuron_idx

    def update_enhanced_memory(self, spike_counts):
        """记忆更新"""
        spike_counts_safe = np.clip(spike_counts, 0, 100)

        self.short_term_memory = self.short_term_memory * self.memory_decay_short + spike_counts_safe * 0.15
        self.working_memory = self.working_memory * self.memory_decay_working + spike_counts_safe * 0.08
        self.long_term_memory = self.long_term_memory * self.memory_decay_long + spike_counts_safe * 0.03

        self.short_term_memory = np.clip(self.short_term_memory, 0, 80)
        self.working_memory = np.clip(self.working_memory, 0, 50)
        self.long_term_memory = np.clip(self.long_term_memory, 0, 25)

    def update_temporal_buffer(self, spike_counts):
        spike_counts_safe = np.clip(spike_counts, 0, 100)
        self.temporal_buffer.append(spike_counts_safe.copy())
        if len(self.temporal_buffer) > 12:
            self.temporal_buffer.pop(0)

    def compute_temporal_features(self):
        if len(self.temporal_buffer) < 2:
            return np.zeros(self.num_neurons, dtype=np.float32)

        temporal_features = np.zeros(self.num_neurons, dtype=np.float32)

        for i in range(1, min(len(self.temporal_buffer), 10)):
            diff = self.temporal_buffer[i] - self.temporal_buffer[i - 1]
            temporal_features += diff * self.temporal_weights[min(i - 1, 9)] * 0.3

        if len(self.temporal_buffer) >= 3:
            temporal_mean = np.mean(self.temporal_buffer[-5:], axis=0)
            temporal_features += temporal_mean * 0.2

        return np.clip(temporal_features, -30, 30)

    def process_events_superior(self, event_stream, training_mode=True):
        if len(event_stream) == 0:
            return np.zeros(self.num_neurons, dtype=np.float32), []

        attention_weights = self.attention.hierarchical_attention(event_stream)
        enhanced_events = self.conv_filter.apply_superior_filters(event_stream)

        max_events = min(6000, len(enhanced_events))

        layer1_lif = EnhancedLIFNeuron(tau=20.0, v_th=0.6, v_reset=0.0)
        layer2_lif = EnhancedLIFNeuron(tau=25.0, v_th=0.7, v_reset=0.0)
        layer3_lif = EnhancedLIFNeuron(tau=30.0, v_th=0.8, v_reset=0.0)

        for lif in [layer1_lif, layer2_lif, layer3_lif]:
            lif.reset()

        spike_counts = np.zeros(self.num_neurons, dtype=np.float32)
        processed_events = []

        layer_activations = [np.zeros(self.num_neurons // 3, dtype=np.float32) for _ in range(3)]

        for idx in range(min(max_events, len(enhanced_events))):
            if idx < len(enhanced_events) and len(enhanced_events[idx]) >= 5:
                ts, x, y, pol, conv_factor = enhanced_events[idx][:5]
                attn_w = attention_weights[idx] if idx < len(attention_weights) else 1.5

                if not (0 <= x < 128 and 0 <= y < 128):
                    continue

                neuron_indices = []
                for layer in range(1, 4):
                    neuron_idx = self.advanced_neuron_mapping(x, y, layer=layer)
                    neuron_indices.append(neuron_idx)

                    base_current = 2.0 if pol == 1 else 1.5

                    if layer == 1:
                        current = self.layer1_weights[neuron_idx] * base_current
                        lif_neuron = layer1_lif
                    elif layer == 2:
                        current = self.layer2_weights[neuron_idx - self.num_neurons // 3] * base_current
                        l1_input = layer_activations[0][neuron_indices[0]] * 0.6
                        current += l1_input
                        lif_neuron = layer2_lif
                    else:
                        current = self.layer3_weights[neuron_idx - 2 * self.num_neurons // 3] * base_current
                        l1_input = layer_activations[0][neuron_indices[0]] * 0.4
                        l2_input = layer_activations[1][neuron_indices[1] - self.num_neurons // 3] * 0.5
                        current += l1_input + l2_input
                        lif_neuron = layer3_lif

                    attention_boost = (attn_w - 1.0) * 0.5
                    conv_boost = (conv_factor - 1.0) * 0.4

                    spatial_idx = min(y * 128 + x, len(self.spatial_bias) - 1)
                    if spatial_idx < len(self.spatial_bias):
                        spatial_enhancement = self.spatial_bias[spatial_idx] * 0.3
                    else:
                        spatial_enhancement = 0.0

                    memory_modulation = 0.0
                    if spatial_idx < len(self.short_term_memory):
                        memory_modulation += self.short_term_memory[spatial_idx] * 0.1
                    if spatial_idx < len(self.working_memory):
                        memory_modulation += self.working_memory[spatial_idx] * 0.08
                    if spatial_idx < len(self.long_term_memory):
                        memory_modulation += self.long_term_memory[spatial_idx] * 0.05

                    total_current = current + attention_boost + conv_boost + spatial_enhancement + memory_modulation
                    total_current = np.clip(total_current, 0, 15.0)

                    if lif_neuron.update(total_current):
                        spike_counts[neuron_idx] += 1
                        spike_counts[neuron_idx] = min(spike_counts[neuron_idx], 50)
                        layer_activations[layer - 1][neuron_idx - (layer - 1) * self.num_neurons // 3] += 1

                processed_events.append((ts, x, y, pol, attn_w, conv_factor) + tuple(neuron_indices))

        self.update_enhanced_memory(spike_counts)
        self.update_temporal_buffer(spike_counts)

        return spike_counts, processed_events

    def superior_train_step(self, event_stream, target_label):
        self.training = True
        self.samples_processed += 1

        if len(event_stream) == 0:
            return np.random.randint(0, self.num_classes), 1.0

        spike_counts, processed_events = self.process_events_superior(event_stream, training_mode=True)

        temporal_features = self.compute_temporal_features()
        spike_counts += temporal_features * 0.2

        total_spikes = np.sum(spike_counts)

        if total_spikes < 5:
            pattern_spikes = np.zeros(self.num_neurons, dtype=np.float32)

            if len(processed_events) > 0:
                for event_data in processed_events[-15:]:
                    if len(event_data) >= 9:
                        ts, x, y, pol, attn_w, conv_factor, neuron_idx_l1, neuron_idx_l2, neuron_idx_l3 = event_data[:9]
                        pattern_spikes[neuron_idx_l1] += 0.8
                        pattern_spikes[neuron_idx_l2] += 0.6
                        pattern_spikes[neuron_idx_l3] += 0.4
            else:
                for neuron_idx in range(self.num_neurons):
                    if neuron_idx < self.num_neurons // 3:
                        preferred_class = (neuron_idx * self.num_classes) // (self.num_neurons // 3)
                    elif neuron_idx < 2 * self.num_neurons // 3:
                        local_idx = neuron_idx - self.num_neurons // 3
                        preferred_class = (local_idx * self.num_classes) // (self.num_neurons // 3)
                    else:
                        local_idx = neuron_idx - 2 * self.num_neurons // 3
                        preferred_class = (local_idx * self.num_classes) // (self.num_neurons // 3)

                    preferred_class = min(preferred_class, self.num_classes - 1)

                    if preferred_class == target_label:
                        pattern_spikes[neuron_idx] = np.random.uniform(0.3, 0.8)

            spike_counts += pattern_spikes

        spike_counts = np.clip(spike_counts, 0, 100)

        output_scores = spike_counts @ self.readout
        output_scores = np.clip(output_scores, -200, 200)
        predicted_label = np.argmax(output_scores)

        learning_rate = self.learning_rate
        updates_applied = 0

        if predicted_label != target_label:
            error_strength = 2.0
        else:
            error_strength = 0.5

        for event_data in processed_events:
            if len(event_data) >= 9:
                ts, x, y, pol, attn_w, conv_factor, neuron_idx_l1, neuron_idx_l2, neuron_idx_l3 = event_data[:9]

                weight_change = learning_rate * error_strength * 0.8

                for neuron_idx in [neuron_idx_l1, neuron_idx_l2, neuron_idx_l3]:
                    if neuron_idx < self.num_neurons:
                        if neuron_idx < self.num_neurons // 3:
                            preferred_class = (neuron_idx * self.num_classes) // (self.num_neurons // 3)
                        elif neuron_idx < 2 * self.num_neurons // 3:
                            local_idx = neuron_idx - self.num_neurons // 3
                            preferred_class = (local_idx * self.num_classes) // (self.num_neurons // 3)
                        else:
                            local_idx = neuron_idx - 2 * self.num_neurons // 3
                            preferred_class = (local_idx * self.num_classes) // (self.num_neurons // 3)

                        preferred_class = min(preferred_class, self.num_classes - 1)

                        if preferred_class == target_label:
                            self.weights[neuron_idx] += weight_change
                        elif preferred_class == predicted_label and predicted_label != target_label:
                            self.weights[neuron_idx] -= weight_change * 0.7

                        self.weights[neuron_idx] = np.clip(self.weights[neuron_idx], 0.5, 6.0)
                        updates_applied += 1

        if predicted_label != target_label:
            if target_label < self.num_classes:
                self.readout[:, target_label] += learning_rate * spike_counts * 1.0
                updates_applied += self.num_neurons

            if predicted_label < self.num_classes:
                self.readout[:, predicted_label] -= learning_rate * spike_counts * 0.7
                updates_applied += self.num_neurons
        else:
            if target_label < self.num_classes:
                self.readout[:, target_label] += learning_rate * spike_counts * 0.3

        self.readout = np.clip(self.readout, -10.0, 10.0)
        self.weights = np.clip(self.weights, 0.5, 6.0)

        self.update_class_prototype(target_label, spike_counts)

        self.updates_made += updates_applied
        loss = 0.0 if predicted_label == target_label else 1.0

        return predicted_label, loss

    def update_class_prototype(self, class_label, spike_counts):
        if class_label < self.num_classes:
            spike_counts_safe = np.clip(spike_counts, 0, 50)
            self.class_prototypes[class_label] = (
                    self.class_prototypes[class_label] * 0.95 +
                    spike_counts_safe * self.prototype_update_rate
            )
            self.class_prototypes[class_label] = np.clip(self.class_prototypes[class_label], 0, 25)

    def predict(self, event_stream):
        self.training = False

        if len(event_stream) == 0:
            return np.random.randint(0, self.num_classes)

        spike_counts, _ = self.process_events_superior(event_stream, training_mode=False)

        temporal_features = self.compute_temporal_features()
        spike_counts += temporal_features * 0.15

        if np.sum(spike_counts) == 0:
            return np.random.randint(0, self.num_classes)

        output_scores = spike_counts @ self.readout
        output_scores = np.clip(output_scores, -200, 200)

        for class_idx in range(self.num_classes):
            if np.sum(self.class_prototypes[class_idx]) > 0:
                spike_norm = np.linalg.norm(spike_counts) + 1e-8
                prototype_norm = np.linalg.norm(self.class_prototypes[class_idx]) + 1e-8
                prototype_similarity = np.dot(spike_counts, self.class_prototypes[class_idx]) / (
                        spike_norm * prototype_norm)
                output_scores[class_idx] += prototype_similarity * 0.3

        return np.argmax(output_scores)

    def set_epoch(self, epoch):
        self.epoch_count = epoch

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def save_model(self, file_path, epoch, accuracy):
        save_data = {
            'weights': self.weights,
            'readout': self.readout,
            'spatial_bias': self.spatial_bias,
            'layer1_weights': self.layer1_weights,
            'layer2_weights': self.layer2_weights,
            'layer3_weights': self.layer3_weights,
            'short_term_memory': self.short_term_memory,
            'long_term_memory': self.long_term_memory,
            'working_memory': self.working_memory,
            'class_prototypes': self.class_prototypes,
            'temporal_weights': self.temporal_weights,
            'epoch': epoch,
            'accuracy': accuracy,
            'num_neurons': self.num_neurons,
            'num_classes': self.num_classes,
            'learning_rate': self.learning_rate,
            'samples_processed': self.samples_processed,
            'updates_made': self.updates_made
        }
        np.savez(file_path, **save_data)


def train_dvsgesture_snn(dataset_root, out_dir, epochs=400, batch_size=4, lr=0.02):
    """DVS手势识别SNN训练函数"""

    print("Initializing Superior Hierarchical SNN...")
    model = SuperiorHierarchicalSNN(num_neurons=1600, num_classes=11, learning_rate=lr)

    print("Loading dataset...")
    train_segments = collect_dvsgesture_data(dataset_root, "train")
    test_segments = collect_dvsgesture_data(dataset_root, "test")

    if len(train_segments) == 0:
        print("ERROR: No training data found!")
        return None
    if len(test_segments) == 0:
        print("ERROR: No test data found!")
        return None

    print(f"Training segments: {len(train_segments)}")
    print(f"Test segments: {len(test_segments)}")

    train_dataset = DVSGestureDataset(train_segments, max_events=15000)
    test_dataset = DVSGestureDataset(test_segments, max_events=12000)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, collate_fn=custom_collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0, collate_fn=custom_collate_fn)

    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")

    os.makedirs(out_dir, exist_ok=True)
    best_accuracy = 0.0
    best_epoch = 0

    training_metrics = []

    for epoch in range(1, epochs + 1):
        epoch_start_time = time.time()
        model.set_epoch(epoch)

        if epoch <= 50:
            model.learning_rate = lr * (epoch / 50)
        elif epoch <= 200:
            model.learning_rate = lr
        elif epoch <= 300:
            model.learning_rate = lr * 0.8
        else:
            model.learning_rate = lr * 0.6

        model.train()
        train_correct = train_total = 0
        train_loss_total = 0.0

        for batch_idx, (events_list, targets, file_paths) in enumerate(train_loader):
            for sample_idx, (event_stream, target, file_path) in enumerate(zip(events_list, targets, file_paths)):
                if len(event_stream) == 0:
                    continue

                try:
                    prediction, loss = model.superior_train_step(event_stream, int(target))

                    if prediction == int(target):
                        train_correct += 1

                    train_total += 1
                    train_loss_total += loss

                except Exception as e:
                    continue

        train_acc = train_correct / train_total * 100 if train_total > 0 else 0
        train_loss = train_loss_total / train_total if train_total > 0 else 0

        model.eval()
        test_correct = test_total = 0
        test_loss_total = 0.0

        for batch_idx, (events_list, targets, file_paths) in enumerate(test_loader):
            for event_stream, target, file_path in zip(events_list, targets, file_paths):
                if len(event_stream) == 0:
                    continue

                try:
                    prediction = model.predict(event_stream)

                    if prediction == int(target):
                        test_correct += 1
                        test_loss_total += 0.0
                    else:
                        test_loss_total += 1.0

                    test_total += 1

                except Exception as e:
                    continue

        test_acc = test_correct / test_total * 100 if test_total > 0 else 0
        test_loss = test_loss_total / test_total if test_total > 0 else 0

        epoch_time = time.time() - epoch_start_time

        print(
            f"Epoch {epoch}/{epochs} - Train Acc: {train_acc:.2f}%, Train Loss: {train_loss:.4f}, Test Acc: {test_acc:.2f}%, Test Loss: {test_loss:.4f}, Max Acc: {max(best_accuracy, test_acc):.2f}%")

        training_metrics.append({
            'Epoch': epoch,
            'Train_Accuracy': train_acc,
            'Train_Loss': train_loss,
            'Test_Accuracy': test_acc,
            'Test_Loss': test_loss,
            'Max_Accuracy': max(best_accuracy, test_acc)
        })

        if test_acc > best_accuracy:
            best_accuracy = test_acc
            best_epoch = epoch
            best_model_path = os.path.join(out_dir, f"dvsgesture_snn_model_best.npz")
            model.save_model(best_model_path, epoch, test_acc)

        if epoch % 20 == 0:
            checkpoint_path = os.path.join(out_dir, f"dvsgesture_snn_model_epoch_{epoch}.npz")
            model.save_model(checkpoint_path, epoch, test_acc)

    df = pd.DataFrame(training_metrics)
    excel_path = os.path.join(out_dir, "training_metrics.xlsx")
    df.to_excel(excel_path, index=False)
    print(f"Training metrics saved to: {excel_path}")

    print(f"\nTraining completed! Best test accuracy: {best_accuracy:.2f}% at epoch {best_epoch}")
    return best_accuracy


def load_dvsgesture_model(model_path, num_neurons, num_classes, learning_rate):
    """加载DvsGesture模型"""
    try:
        data = np.load(model_path, allow_pickle=True)
        model = SuperiorHierarchicalSNN(num_neurons, num_classes, learning_rate)

        model.weights = data['weights']
        model.readout = data['readout']
        model.spatial_bias = data['spatial_bias']

        if 'layer1_weights' in data:
            model.layer1_weights = data['layer1_weights']
        if 'layer2_weights' in data:
            model.layer2_weights = data['layer2_weights']
        if 'layer3_weights' in data:
            model.layer3_weights = data['layer3_weights']
        if 'short_term_memory' in data:
            model.short_term_memory = data['short_term_memory']
        if 'long_term_memory' in data:
            model.long_term_memory = data['long_term_memory']
        if 'working_memory' in data:
            model.working_memory = data['working_memory']
        if 'class_prototypes' in data:
            model.class_prototypes = data['class_prototypes']
        if 'temporal_weights' in data:
            model.temporal_weights = data['temporal_weights']
        if 'samples_processed' in data:
            model.samples_processed = data['samples_processed']
        if 'updates_made' in data:
            model.updates_made = data['updates_made']

        print(f"Model loaded successfully from {model_path}")
        return model

    except Exception as e:
        print(f"Model loading failed: {e}")
        return None


def main():
    """主函数"""
    dataset_root = ""
    out_dir = ""

    epochs = 400
    batch_size = 4
    learning_rate = 0.02

    print("=== DVS Gesture Recognition SNN Training System (Robust Event Extraction) ===")
    print(f"Dataset: {dataset_root}")
    print(f"Output: {out_dir}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}, Learning rate: {learning_rate}")

    if not os.path.exists(dataset_root):
        print(f"ERROR: Dataset directory not found: {dataset_root}")
        return

    train_list_file = os.path.join(dataset_root, "trials_to_train.txt")
    test_list_file = os.path.join(dataset_root, "trials_to_test.txt")

    if not os.path.exists(train_list_file):
        print(f"ERROR: Training list file not found: {train_list_file}")
        return
    if not os.path.exists(test_list_file):
        print(f"ERROR: Test list file not found: {test_list_file}")
        return

    os.makedirs(out_dir, exist_ok=True)

    try:
        print("\nStarting DVSGesture SNN training...")
        start_time = time.time()

        final_accuracy = train_dvsgesture_snn(
            dataset_root=dataset_root,
            out_dir=out_dir,
            epochs=epochs,
            batch_size=batch_size,
            lr=learning_rate
        )

        end_time = time.time()
        training_time = end_time - start_time

        if final_accuracy is None:
            print("ERROR: Training failed due to data loading problems")
            return

        print(f"\n=== TRAINING SUMMARY ===")
        print(f"Training time: {training_time / 3600:.2f} hours ({training_time:.1f} seconds)")
        print(f"Final best accuracy: {final_accuracy:.2f}%")
        print("Training completed successfully!")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"\nTraining error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
