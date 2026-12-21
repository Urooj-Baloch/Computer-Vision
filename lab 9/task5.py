import argparse
import glob
import os
import sys
import time
import numpy as np
import cv2
from common import MODEL_DIR, OUTPUT_DIR, Display, ensure_models, open_source

ensure_models()
sys.path.insert(0, MODEL_DIR)
from mp_persondet import MPPersonDet
from mp_pose import MPPose

parser = argparse.ArgumentParser()
parser.add_argument("--source", default="0")
parser.add_argument("--max-frames", type=int, default=0)
parser.add_argument("--no-show", action="store_true")
args = parser.parse_args()

os.makedirs(OUTPUT_DIR, exist_ok=True)

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)]
ANGLES = {"L elbow": (11, 13, 15), "R elbow": (12, 14, 16), "L shoulder": (13, 11, 23), "R shoulder": (14, 12, 24), "L knee": (23, 25, 27), "R knee": (24, 26, 28)}
READOUT = {"nose": 0, "L shoulder": 11, "R shoulder": 12, "L elbow": 13, "R elbow": 14, "L wrist": 15, "R wrist": 16, "L hip": 23, "R hip": 24, "L knee": 25, "R knee": 26}

detector = MPPersonDet(os.path.join(MODEL_DIR, "person_detection_mediapipe_2023mar.onnx"), scoreThreshold=0.5)
estimator = MPPose(os.path.join(MODEL_DIR, "pose_estimation_mediapipe_2023mar.onnx"), confThreshold=0.5)


def joint_angle(a, b, c):
    v1, v2 = a - b, c - b
    cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def draw_pose(frame, landmarks):
    out = frame.copy()
    pts = landmarks[:33, :2].astype(int)
    vis = landmarks[:33, 3]
    t = max(2, int(round(max(frame.shape[:2]) / 300)))
    for a, b in CONNECTIONS:
        if vis[a] > 0.4 and vis[b] > 0.4:
            cv2.line(out, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), t, cv2.LINE_AA)
    for i, p in enumerate(pts):
        if vis[i] > 0.4:
            cv2.circle(out, tuple(p), t + 1, (0, 0, 255), -1, cv2.LINE_AA)
    angles = {}
    for name, (a, b, c) in ANGLES.items():
        if min(vis[a], vis[b], vis[c]) > 0.4:
            ang = joint_angle(pts[a].astype(float), pts[b].astype(float), pts[c].astype(float))
            angles[name] = ang
            cv2.putText(out, f"{ang:.0f}", (pts[b][0] + 8, pts[b][1] - 8), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, max(frame.shape[:2]) / 1200), (0, 255, 255), 2, cv2.LINE_AA)
    return out, pts, vis, angles


def panel(frame, pts, vis, angles, fps):
    h = max(frame.shape[0], 470)
    frame = cv2.copyMakeBorder(frame, 0, h - frame.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    side = np.zeros((h, 300, 3), np.uint8)
    cv2.putText(side, f"FPS {fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    y = 52
    cv2.putText(side, "Joint (x, y) px", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for name, idx in READOUT.items():
        y += 20
        text = f"{name:<11}{pts[idx][0]:5d},{pts[idx][1]:5d}" if vis[idx] > 0.4 else f"{name:<11}   hidden"
        cv2.putText(side, text, (10, y), cv2.FONT_HERSHEY_PLAIN, 1.1, (0, 255, 0), 1, cv2.LINE_AA)
    y += 30
    cv2.putText(side, "Angles (deg)", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for name in ANGLES:
        y += 20
        text = f"{name:<11}{angles[name]:6.1f}" if name in angles else f"{name:<11}   hidden"
        cv2.putText(side, text, (10, y), cv2.FONT_HERSHEY_PLAIN, 1.1, (0, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([frame, side])


def demo_frames():
    paths = sorted(glob.glob("images/person.jpg") + glob.glob("images/messi5.jpg"))
    for k in range(60):
        base = cv2.imread(paths[(k // 30) % len(paths)])
        h, w = base.shape[:2]
        zoom = 1.0 + 0.08 * np.sin(k / 6.0)
        shift = 12 * np.sin(k / 9.0)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 3 * np.sin(k / 8.0), zoom)
        m[0, 2] += shift
        yield cv2.warpAffine(base, m, (w, h), borderMode=cv2.BORDER_REFLECT)


cap = open_source(args.source)
if cap is None:
    print(f"Source {args.source} could not be opened, running on the demo frame sequence")
    frames = demo_frames()
else:
    frames = iter(lambda: cap.read()[1], None)

display = Display("Pose estimation (press q to quit, s to save)", enabled=not args.no_show)
writer = None
fps_smooth = 0.0
count = 0
shots = 0
log = open(os.path.join(OUTPUT_DIR, "task5_pose_coordinates.csv"), "w")
log.write("frame," + ",".join(f"{n.replace(' ', '_')}_{c}" for n in READOUT for c in ("x", "y")) + "," + ",".join(n.replace(" ", "_") + "_angle" for n in ANGLES) + "\n")
for frame in frames:
    if frame is None:
        break
    start = time.perf_counter()
    persons = detector.infer(frame)
    result = None
    if persons is not None and len(persons):
        best = persons[np.argmax(persons[:, -1])]
        result = estimator.infer(frame, best)
    elapsed = time.perf_counter() - start
    fps_smooth = 1.0 / elapsed if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 / elapsed
    if result is not None:
        annotated, pts, vis, angles = draw_pose(frame, result[1])
        shown = panel(annotated, pts, vis, angles, fps_smooth)
        row = [str(count)] + [str(int(pts[i][j])) if vis[i] > 0.4 else "" for i in READOUT.values() for j in (0, 1)] + [f"{angles[n]:.1f}" if n in angles else "" for n in ANGLES]
        log.write(",".join(row) + "\n")
    else:
        blank = np.zeros((frame.shape[0], 300, 3), np.uint8)
        cv2.putText(blank, "No person found", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        shown = np.hstack([frame, blank])
    if writer is None:
        writer = cv2.VideoWriter(os.path.join(OUTPUT_DIR, "task5_pose.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (shown.shape[1], shown.shape[0]))
    writer.write(shown)
    key = display.show(shown)
    if count in (5, 20, 40, 50) or key == ord("s"):
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"task5_pose_screenshot_{shots}.png"), shown)
        shots += 1
    count += 1
    if key == ord("q") or (args.max_frames and count >= args.max_frames):
        break

log.close()
if cap is not None:
    cap.release()
if writer is not None:
    writer.release()
display.close()
print(f"Processed {count} frames, average {fps_smooth:.1f} FPS")
