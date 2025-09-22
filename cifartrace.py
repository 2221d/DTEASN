import os
import numpy as np
import cv2 as cv
import math
import struct
# ---------------------- Global tracking state ----------------------
predict_state = {
    'previous_center': None,
    'previous_velocity': np.array([0.0, 0.0], dtype=np.float32),
    'previous_acceleration': np.array([0.0, 0.0], dtype=np.float32),
    'max_length': 0.0,
    'prev_bbox': None
}


def ensure_dir_exists(directory_path):
    if directory_path and not os.path.exists(directory_path):
        os.makedirs(directory_path)

def read_aedat_file(file_path):
   
    events = []
    if not os.path.isfile(file_path):
        print(f"File not found: {file_path}")
        return events

    with open(file_path, 'rb') as f:
       
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
               
                return events
            if not line.startswith(b'#'):
             
                f.seek(pos)
                break

      
        while True:
            buf = f.read(8)
            if len(buf) < 8:
                break
    
            ts, addr = struct.unpack('<II', buf)
         
            x =   (addr >> 17) & 0x7FFF
            y =   (addr >> 2)  & 0x7FFF
            p =    addr        & 0x1
       
            events.append((ts * 1e-6, x, y, p))

    return events
def output_aedat_file(events, output_file):

    with open(output_file, 'w') as f:
        for (t, x, y, p) in events:
            f.write(f"{int(round(t * 1e6))} {x} {y} {p}\n")

def estimate_nematode_length(coords):

    if len(coords) < 2:
        return 0.0

    if len(coords) > 1000:
        x_min = np.min(coords[:, 0])
        x_max = np.max(coords[:, 0])
        y_min = np.min(coords[:, 1])
        y_max = np.max(coords[:, 1])
        w = x_max - x_min
        h = y_max - y_min
        return math.sqrt(w*w + h*h)

    max_dist = 0.0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist > max_dist:
                max_dist = dist
    return max_dist

def supplement_mid_breaks(coords,
                          velocity,
                          acceleration,
                          gap_threshold=10.0,
                          max_fill_points=2):

    if len(coords) < 2:
        return coords

    coords_sorted = np.array(sorted(coords, key=lambda c: (c[0], c[1])))
    new_coords = [coords_sorted[0]]
    accel_mag = np.linalg.norm(acceleration)
    accel_threshold = 0.5
    use_accel = (accel_mag > accel_threshold)

    for i in range(len(coords_sorted) - 1):
        ptA = coords_sorted[i]
        ptB = coords_sorted[i + 1]
        distAB = np.linalg.norm(ptB - ptA)
        new_coords.append(ptB)

        if distAB > gap_threshold:
            num_fill = int(distAB // gap_threshold)
            num_fill = min(num_fill, max_fill_points)
            for k in range(1, num_fill + 1):
                alpha = k / (num_fill + 1)
                if not use_accel:
                    new_pt = ptA + alpha * (ptB - ptA)
                else:
                    dt = alpha
                    new_pt = ptA + velocity * dt + 0.5 * acceleration * (dt ** 2)
                new_coords.insert(-1, new_pt)

    return np.array(new_coords, dtype=np.float32)

def fit_circle(coords):
    if len(coords) < 3:
        return None
    x = coords[:, 0]
    y = coords[:, 1]
    x2 = x * x
    y2 = y * y
    A = np.column_stack((x, y, np.ones_like(x)))
    B = -(x2 + y2)
    try:
        sol, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
        a, b, c = sol
        cx = -a / 2
        cy = -b / 2
        r = math.sqrt((a**2 + b**2) / 4 - c)
        if 10 < r < 500:
            return (cx, cy, r)
        else:
            return None
    except:
        return None

def supplement_droplet_arc(coords,
                           gap_threshold=10.0,
                           arc_reduction_factor=4,   # Increased => fewer arc insertions
                           min_points_for_arc=12,
                           min_bbox_area=30):

    if len(coords) < min_points_for_arc:
        return coords

    x_min = np.min(coords[:, 0])
    x_max = np.max(coords[:, 0])
    y_min = np.min(coords[:, 1])
    y_max = np.max(coords[:, 1])
    w = x_max - x_min
    h = y_max - y_min
    area = w * h
    if area < min_bbox_area:
        return coords

    circle_param = fit_circle(coords)
    if circle_param is not None:
        cx, cy, r = circle_param
        if 10 < r < 500:
            angles = []
            for pt in coords:
                dx = pt[0] - cx
                dy = pt[1] - cy
                angles.append(math.atan2(dy, dx))
            angles_arr = np.sort(np.array(angles))

            new_coords = coords.tolist()
            base_gap = 5 * arc_reduction_factor
            for i in range(len(angles_arr) - 1):
                diff = angles_arr[i + 1] - angles_arr[i]
                if diff < 0:
                    diff += 2 * math.pi
                gap_count = int(diff / (math.radians(base_gap)))
                # Force at most 1 new point per gap:
                gap_count = min(gap_count, 1)

                if gap_count > 0:
                    for k in range(1, gap_count + 1):
                        alpha = angles_arr[i] + k * (diff / (gap_count + 1))
                        x_new = cx + r * math.cos(alpha)
                        y_new = cy + r * math.sin(alpha)
                        new_coords.append([x_new, y_new])
            return np.array(new_coords, dtype=np.float32)

    # Fallback => mid-break fill with fewer fill points
    velocity = np.array([0.0, 0.0], dtype=np.float32)
    acceleration = np.array([0.0, 0.0], dtype=np.float32)
    return supplement_mid_breaks(coords, velocity, acceleration,
                                 gap_threshold=gap_threshold,
                                 max_fill_points=1)  # Even fewer in fallback


def determine_shape_type(coords, aspect_ratio_threshold=2.0):
    if len(coords) < 2:
        return "unknown"
    x_min = np.min(coords[:, 0])
    x_max = np.max(coords[:, 0])
    y_min = np.min(coords[:, 1])
    y_max = np.max(coords[:, 1])
    w = x_max - x_min
    h = y_max - y_min
    if min(w, h) < 1e-9:
        return "unknown"
    ratio = max(w, h) / (min(w, h) + 1e-9)
    if ratio > aspect_ratio_threshold:
        return "nematode"
    else:
        return "droplet"


def predict_and_supplement_events(coords,
                                  window_end,
                                  arc_factor=4,
                                  min_points_for_arc=12,
                                  min_bbox_area=30):
    global predict_state
    if len(coords) == 0:
        return coords

    shape_type = determine_shape_type(coords)
    x_min = np.min(coords[:, 0])
    x_max = np.max(coords[:, 0])
    y_min = np.min(coords[:, 1])
    y_max = np.max(coords[:, 1])
    w = x_max - x_min
    h = y_max - y_min
    area = w * h


    if shape_type == "droplet" and len(coords) >= min_points_for_arc and area >= min_bbox_area:
        coords = supplement_droplet_arc(coords,
                                        gap_threshold=10.0,
                                        arc_reduction_factor=arc_factor,
                                        min_points_for_arc=min_points_for_arc,
                                        min_bbox_area=min_bbox_area)

    curr_length = estimate_nematode_length(coords)
    if curr_length > predict_state['max_length']:
        predict_state['max_length'] = curr_length

    new_center = np.mean(coords, axis=0)
    velocity = np.array([0.0, 0.0], dtype=np.float32)
    acceleration = np.array([0.0, 0.0], dtype=np.float32)


    if predict_state['previous_center'] is not None:
        velocity = new_center - predict_state['previous_center']
        acceleration = velocity - predict_state['previous_velocity']

    predict_state['previous_center'] = new_center
    predict_state['previous_velocity'] = velocity
    predict_state['previous_acceleration'] = acceleration


    coords = supplement_mid_breaks(coords,
                                   velocity,
                                   acceleration,
                                   gap_threshold=10.0,
                                   max_fill_points=2)  # Reduced from 5
    return coords

def create_supplement_events(old_coords, new_coords, timestamp):
    if len(old_coords) == 0 and len(new_coords) > 0:
        return [(timestamp, int(round(pt[0])), int(round(pt[1])), 1)
                for pt in new_coords]

    threshold_dist = 1.0
    new_events = []
    for pt in new_coords:
        dists = np.linalg.norm(old_coords - pt, axis=1) if len(old_coords) > 0 else []
        if len(dists) == 0 or np.min(dists) > threshold_dist:
            x, y = pt
            new_events.append((timestamp, int(round(x)), int(round(y)), 1))
    return new_events

def densify_droplet_events(events, full_resolution, fill_radius=1,
                           max_events_threshold=2000):

    if not events or fill_radius < 1:
        return events

    if len(events) > max_events_threshold:

        fill_radius = 0


    fw, fh = full_resolution
    new_evs_set = set()
    for (t, x, y, p) in events:
        for dx in range(-fill_radius, fill_radius + 1):
            for dy in range(-fill_radius, fill_radius + 1):
                nx = x + dx
                ny = y + dy
                if 0 <= nx < fw and 0 <= ny < fh:
                    new_evs_set.add((t, nx, ny, p))

    return list(new_evs_set)


def advanced_tracking_cluster(coords, weights, radius=25,
                              convergence_threshold=0.5, max_iter=20):

    if len(coords) == 0:
        return []
    coords = np.array(coords)
    weights = np.array(weights)
    center = np.average(coords, axis=0, weights=weights)
    for _ in range(max_iter):
        dists = np.linalg.norm(coords - center, axis=1)
        in_r = np.where(dists <= radius)[0]
        if len(in_r) == 0:
            break
        new_center = np.average(coords[in_r], axis=0, weights=weights[in_r])
        if np.linalg.norm(new_center - center) < convergence_threshold:
            center = new_center
            break
        center = new_center

    final_dists = np.linalg.norm(coords - center, axis=1)
    best_idx = np.where(final_dists <= radius)[0]
    return best_idx.tolist()

def compute_bounding_box(coords):
    if len(coords) == 0:
        return (0, 0, 0, 0)
    x_min = int(np.min(coords[:, 0]))
    y_min = int(np.min(coords[:, 1]))
    x_max = int(np.max(coords[:, 0]))
    y_max = int(np.max(coords[:, 1]))
    return (x_min, y_min, x_max, y_max)

def process_window(events_window, window_end, tau):
    coords = []
    weights = []
    for (t, x, y, p) in events_window:
        w = math.exp(-(window_end - t) / tau)
        coords.append([x, y])
        weights.append(w)
    return np.array(coords), weights, events_window


def init_kalman():
    kf = cv.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    return kf

def update_kalman(kf, measurement):
    kf.correct(np.array(measurement, dtype=np.float32))
    prediction = kf.predict()
    return prediction[0], prediction[1]


def remap_events_to_full_resolution(frame_events, bbox, full_resolution):
    x_min, y_min, x_max, y_max = bbox
    fw, fh = full_resolution
    if x_max <= x_min or y_max <= y_min:
        return []
    out = []
    for (t, x, y, p) in frame_events:
        new_x = int(round((x - x_min) / (x_max - x_min) * (fw - 1)))
        new_y = int(round((y - y_min) / (y_max - y_min) * (fh - 1)))
        out.append((t, new_x, new_y, p))
    return out


def process_event_stream(events,
                         full_resolution=(346, 260),
                         window_size=0.02,
                         window_step=0.01,
                         tau=None,
                         min_cluster_size=5):

    # 按时间排序
    events.sort(key=lambda e: e[0])
    # 输出调试信息
    print(f"[DEBUG][process_event_stream] Received {len(events)} events")
    # 直接返回
    return events
# ---------------------- 3. Preprocessing function ----------------------
def preprocess_all(raw_root, track_root):

    train_dir = os.path.join(raw_root, 'train')
    classes = sorted([
        d for d in os.listdir(train_dir)
        if os.path.isdir(os.path.join(train_dir, d))
    ])
    print(f"[DEBUG] Detected classes: {classes}")

 
    for split in ('train', 'test'):
        for cls in classes:
            raw_dir   = os.path.join(raw_root, split, cls)
            track_dir = os.path.join(track_root, split, cls)
            ensure_dir_exists(track_dir)

            for filename in os.listdir(raw_dir):
                if not filename.endswith('.aedat'):
                    continue
                in_path  = os.path.join(raw_dir, filename)
                out_path = os.path.join(track_dir, filename)

             
                if os.path.isfile(out_path):
                    print(f"[DEBUG] Skipping existing: {out_path}")
                    continue

            
                events = read_aedat_file(in_path)
                print(f"[DEBUG] Read '{in_path}': {len(events)} events")

          
                tracked = process_event_stream(events)
                print(f"[DEBUG] Tracked '{in_path}': {len(tracked)} events")

                output_aedat_file(tracked, out_path)
                print(f"[DEBUG] Wrote '{out_path}' ({os.path.getsize(out_path)} bytes)")


