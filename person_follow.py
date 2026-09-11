#!/usr/bin/env python3
"""
Person-following per Unitree G1 — YOLO pose tracking (caviglia) + RealSense depth
+ LocoClient. Camera montata con tilt verso il basso.

Uso:
    python3 person_follow.py <network_interface>
    es: python3 person_follow.py eth0
"""

import sys
import time
import math
import threading
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

# ============================================================
# CONFIG
# ============================================================
CAMERA_HEIGHT_M = 1.25    # misurato
HFOV_FALLBACK_DEG = 86.0  # valore reale misurato sulla tua camera; usato solo se la lettura intrinsics fallisce

CAM_TILT_FROM_VERTICAL_DEG = 42.4   # dato tuo, misurato
VFOV_DEG = 55.2                     # dato tuo, misurato
CAM_DEPRESSION_DEG = 90.0 - CAM_TILT_FROM_VERTICAL_DEG  # 47.6°, sotto l'orizzonte

# range di copertura a terra, calcolato dalla geometria camera
_upper_edge_deg = CAM_DEPRESSION_DEG - VFOV_DEG / 2  # 20.0°
_lower_edge_deg = CAM_DEPRESSION_DEG + VFOV_DEG / 2  # 75.2°
NEAR_LIMIT_M = CAMERA_HEIGHT_M / math.tan(math.radians(_lower_edge_deg))
FAR_LIMIT_M = CAMERA_HEIGHT_M / math.tan(math.radians(_upper_edge_deg))

# --- controllo ---
TARGET_DIST = 1.3
KP_LIN, KP_ANG = 0.5, 1.2
MAX_VX, MAX_OMEGA = 0.6, 0.8
DEADBAND_DIST = 0.15
LOOP_HZ = 15
LOST_GRACE_S = 0.8
WATCHDOG_TIMEOUT_S = 0.5
LOST_NEAR_MARGIN_M = 0.15  # se perso mentre era vicino al NEAR_LIMIT -> comportamento diverso

CONF_THRESH = 0.5
KP_PRIORITY = {"ankle": (15, 16), "knee": (13, 14), "hip": (11, 12)}

DRY_RUN = True  # True: stampa i comandi invece di muovere il robot. Passa a False solo dopo aver verificato i log.
EMA_ALPHA = 0.3  # smoothing su bearing/distanza: più basso = più smooth ma più lag


def do_move(client, vx, vy, omega):
    if DRY_RUN:
        print(f"[dry-run] vx={vx:+.2f} vy={vy:+.2f} omega={omega:+.2f}")
    else:
        client.Move(vx, vy, omega)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ============================================================
# RealSense setup
# ============================================================
def init_camera():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    try:
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_profile.get_intrinsics()
        hfov_deg, vfov_deg = rs.rs2_fov(intr)
        print(f"[cfg] HFOV letto da calibrazione camera: {hfov_deg:.1f}deg (VFOV: {vfov_deg:.1f}deg)")
    except Exception as e:
        hfov_deg = HFOV_FALLBACK_DEG
        print(f"[warn] lettura HFOV da intrinsics fallita ({e}), uso fallback {hfov_deg}deg")

    return pipeline, align, hfov_deg


def get_depth_at_point(depth_frame, pt, window=3):
    x, y = int(pt[0]), int(pt[1])
    h, w = depth_frame.shape
    x0, x1 = max(0, x - window), min(w, x + window + 1)
    y0, y1 = max(0, y - window), min(h, y + window + 1)
    patch = depth_frame[y0:y1, x0:x1].astype(np.float32) * 0.001  # mm -> m
    valid = patch[patch > 0]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def get_bearing(pt_x, image_width, hfov_deg):
    cx = image_width / 2.0
    frac = (pt_x - cx) / cx
    return -frac * math.radians(hfov_deg / 2.0)  # + = target a sinistra


def get_grounding_point(keypoints_xy, keypoints_conf):
    for name, (li, ri) in KP_PRIORITY.items():
        pts = []
        for idx in (li, ri):
            if keypoints_conf[idx] > CONF_THRESH:
                pts.append(keypoints_xy[idx])
        if pts:
            x = sum(p[0] for p in pts) / len(pts)
            y = sum(p[1] for p in pts) / len(pts)
            return (x, y), name
    return None, None


# ============================================================
# Target selection
# ============================================================
def iter_tracked_people(result):
    """Yield (track_id, grounding_point, kp_name) per ogni persona con id valido."""
    if result.boxes.id is None or result.keypoints is None:
        return
    ids = result.boxes.id.cpu().numpy()
    kxy = result.keypoints.xy.cpu().numpy()
    kconf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else None
    for i, tid in enumerate(ids):
        if kconf is None:
            continue
        pt, kp_name = get_grounding_point(kxy[i], kconf[i])
        if pt is not None:
            yield int(tid), pt, kp_name


def pick_initial_target(result, depth_frame):
    """Sceglie la persona più vicina (depth minima) tra quelle valide."""
    best = None
    for tid, pt, kp_name in iter_tracked_people(result):
        d = get_depth_at_point(depth_frame, pt)
        if d is None or d <= 0:
            continue
        if best is None or d < best[1]:
            best = (tid, d, pt, kp_name)
    return best[0] if best else None


def select_by_id(result, target_id, depth_frame):
    for tid, pt, kp_name in iter_tracked_people(result):
        if tid == target_id:
            d = get_depth_at_point(depth_frame, pt)
            return pt, d, kp_name
    return None, None, None


# ============================================================
# Main
# ============================================================
def main():
    if len(sys.argv) < 2:
        print(f"Usage: python3 {sys.argv[0]} <network_interface>")
        sys.exit(1)
    iface = sys.argv[1]

    print(f"[cfg] depression={CAM_DEPRESSION_DEG:.1f}deg  "
          f"coverage: {NEAR_LIMIT_M:.2f}m - {FAR_LIMIT_M:.2f}m "
          f"(camera_height={CAMERA_HEIGHT_M}m)")
    if not (NEAR_LIMIT_M < TARGET_DIST < FAR_LIMIT_M):
        print("[warn] TARGET_DIST fuori dal range di copertura calcolato — rivedi CAMERA_HEIGHT_M o TARGET_DIST")

    # --- init robot ---
    ChannelFactoryInitialize(0, iface)
    client = LocoClient()
    client.SetTimeout(10.0)
    client.Init()
    time.sleep(1)
    print(f"[cfg] DRY_RUN={DRY_RUN} — {'nessun comando di movimento verrà inviato' if DRY_RUN else 'IL ROBOT SI MUOVERÀ DAVVERO'}")

    # --- init camera + model ---
    pipeline, align, hfov_deg = init_camera()
    # YOLO26 richiede ultralytics>=8.3.187 -> dipendenza polars -> niente wheel
    # aarch64/py3.8, si romperebbe al build da sorgente (puccinialin/Rust).
    # YOLO11-pose è la scelta corretta su questo setup, non un fallback.
    model = YOLO("yolo11n-pose.pt")

    state = {"locked_id": None, "last_seen_t": 0.0, "last_dist": None,
              "smooth_bearing": None, "smooth_dist": None}
    lock = threading.Lock()

    def watchdog():
        while True:
            time.sleep(0.1)
            with lock:
                if time.time() - state["last_seen_t"] > WATCHDOG_TIMEOUT_S:
                    do_move(client, 0.0, 0.0, 0.0)

    threading.Thread(target=watchdog, daemon=True).start()

    print("[run] avvio loop di following. Ctrl+C per fermare.")
    try:
        while True:
            t0 = time.time()
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame_rs = frames.get_depth_frame()
            if not color_frame or not depth_frame_rs:
                continue

            color_img = np.asanyarray(color_frame.get_data())
            depth_img = np.asanyarray(depth_frame_rs.get_data())

            results = model.track(color_img, classes=[0], persist=True,
                                   tracker="bytetrack.yaml", verbose=False)
            result = results[0]

            now = time.time()
            pt = dist = kp_name = None

            with lock:
                locked_id = state["locked_id"]

            if locked_id is None:
                new_id = pick_initial_target(result, depth_img)
                if new_id is not None:
                    with lock:
                        state["locked_id"] = new_id
                    locked_id = new_id

            if locked_id is not None:
                pt, dist, kp_name = select_by_id(result, locked_id, depth_img)

            if pt is not None and dist is not None and dist > 0:
                raw_bearing = get_bearing(pt[0], color_img.shape[1], hfov_deg)

                with lock:
                    if state["smooth_bearing"] is None:
                        state["smooth_bearing"] = raw_bearing
                        state["smooth_dist"] = dist
                    else:
                        state["smooth_bearing"] = EMA_ALPHA * raw_bearing + (1 - EMA_ALPHA) * state["smooth_bearing"]
                        state["smooth_dist"] = EMA_ALPHA * dist + (1 - EMA_ALPHA) * state["smooth_dist"]
                    bearing = state["smooth_bearing"]
                    smoothed_dist = state["smooth_dist"]

                dist_err = smoothed_dist - TARGET_DIST

                vx = 0.0 if abs(dist_err) < DEADBAND_DIST else clamp(KP_LIN * dist_err, -MAX_VX, MAX_VX)
                omega = clamp(KP_ANG * bearing, -MAX_OMEGA, MAX_OMEGA)

                with lock:
                    state["last_seen_t"] = now
                    state["last_dist"] = dist
                do_move(client, vx, 0.0, omega)
            else:
                with lock:
                    was_near = (state["last_dist"] is not None and
                                state["last_dist"] < NEAR_LIMIT_M + LOST_NEAR_MARGIN_M)
                    time_since_seen = now - state["last_seen_t"]

                if was_near:
                    # target probabilmente uscito dal basso del frame (troppo vicino) -> stop immediato
                    do_move(client, 0.0, 0.0, 0.0)
                    with lock:
                        state["locked_id"] = None
                        state["last_dist"] = None
                        state["smooth_bearing"] = None
                        state["smooth_dist"] = None
                elif time_since_seen > LOST_GRACE_S:
                    do_move(client, 0.0, 0.0, 0.0)
                    with lock:
                        state["locked_id"] = None
                        state["last_dist"] = None
                        state["smooth_bearing"] = None
                        state["smooth_dist"] = None
                # altrimenti: entro grace period, mantieni ultimo comando (nessuna azione)

            elapsed = time.time() - t0
            time.sleep(max(0, 1.0 / LOOP_HZ - elapsed))

    except KeyboardInterrupt:
        print("\n[stop] interruzione manuale")
    finally:
        do_move(client, 0.0, 0.0, 0.0)
        pipeline.stop()


if __name__ == "__main__":
    main()
