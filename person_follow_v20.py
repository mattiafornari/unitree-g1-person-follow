#!/usr/bin/env python3
"""
    Person-following v20: ricerca fino a 3 m, allineamento e controllo fluido.
    Selezione e continuita geometriche, nessun confronto degli abiti.
    Cinque conferme, gap massimo 0.8s; restano limite di freschezza 0.8s e watchdog.
    Log [vision] ogni secondo con motivi di rifiuto e tempi.
    Segui/fermo conservano il riferimento; cerca lo azzera. DRY_RUN=True.
    ID del tracker, non garanzia di identita. Vedi README_V20.md.
    Uso: python3 person_follow_v20.py <network_interface>
"""

import os
import sys
import time
import math
import socket
import json
import threading
import subprocess
import shutil
from collections import deque
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

from g1_speaker import RobotSpeaker
_robot_speaker = RobotSpeaker()

# ============================================================
# CONFIG
# ============================================================
CAMERA_HEIGHT_M = 1.25
# Direzione ricostruita con intrinseci calibrati; nessun fallback HFOV.

CAM_TILT_FROM_VERTICAL_DEG = 42.4
VFOV_DEG = 55.2
CAM_DEPRESSION_DEG = 90.0 - CAM_TILT_FROM_VERTICAL_DEG

_upper_edge_deg = CAM_DEPRESSION_DEG - VFOV_DEG / 2
_lower_edge_deg = CAM_DEPRESSION_DEG + VFOV_DEG / 2
NEAR_LIMIT_M = CAMERA_HEIGHT_M / math.tan(math.radians(_lower_edge_deg))
FAR_LIMIT_M = CAMERA_HEIGHT_M / math.tan(math.radians(_upper_edge_deg))

TARGET_DIST = 0.60  # distanza orizzontale dal punto sotto la camera, metri
KP_LIN, KP_ANG = 0.8, 1.2  # controllo originale v4
MAX_VX, MAX_OMEGA = 1.0, 0.8  # 1.0 m/s: tiene il passo di una camminata normale (~1.2-1.4 m/s reale), ancora moderato
DEADBAND_DIST = 0.05  # fascia di arresto longitudinale: 55–65 cm
LOOP_HZ = 15
LOST_GRACE_S = 0.8
WATCHDOG_TIMEOUT_S = 1.5  # timeout di avanzamento dei thread, non di presenza del target
LOST_NEAR_MARGIN_M = 0.15

ORIENT_THRESHOLD_DEG = 30.0
MAX_OMEGA_RATE = 3.0
KP_LAT = 0.4
MAX_VY = 0.3
CLOSE_RANGE_FOR_STRAFE_M = TARGET_DIST + 0.3

# --- ricerca automatica (dentro FOLLOWING, invariata da v4) ---
SEARCH_OMEGA = 0.6       # rad/s, rotazione durante la ricerca — copre un giro completo in ~10.5s
SEARCH_TIMEOUT_S = 12.0  # >= 2*pi/SEARCH_OMEGA, così la ricerca arriva a scandire tutte le direzioni
BEARING_HISTORY_S = 1.0  # finestra su cui mediare il bearing per decidere la direzione di
                          # ricerca — più robusto del solo ultimo campione, rumoroso proprio
                          # quando il target è ai margini del FOV prima di uscirne

# --- NUOVO v5: comandi vocali ---
VOICE_SOCKET_PATH = "/tmp/g1_follow_voice.sock"
VOICE_SEARCH_TIMEOUT_S = 60.0  # "cerca" vocale: molto più lungo del SEARCH_TIMEOUT_S automatico,
                                # niente ultimo bearing noto da cui ripartire vicino, si scandisce da zero
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIO_FOUND_PATH = os.path.join(_SCRIPT_DIR, "persona_trovata.mp3")
AUDIO_NOT_FOUND_PATH = os.path.join(_SCRIPT_DIR, "nessuno_trovato.mp3")

DETECTION_CONF_THRESH = 0.5  # confidenza box, distinta dalla confidenza dei giunti
CONF_THRESH = 0.5
KP_PRIORITY = {"ankle": (15, 16), "knee": (13, 14), "hip": (11, 12)}

DRY_RUN = True  # nuova macchina a stati non ancora validata sul robot — verifica i log,
                # poi passa a False. (In v4 era False: qui parte deliberatamente conservativa.)
EMA_ALPHA = 0.3
ACQUIRE_MAX_DIST = 3.0
FILTER_TAU_S = 0.06
ALIGN_TOLERANCE = math.radians(5)
ALIGN_HOLD_S = 0.35
ALIGN_MAX_OMEGA = 0.4

ENGINE_PATH = "yolo11n-pose.engine"

# Soglie euristiche da validare con immagini reali, non probabilità di identità.
IDENTITY_CONFIRM_FRAMES = 5
IDENTITY_MAX_GAP_S = 0.8  # coerente con la freschezza massima, senza accettare frame vecchi





class TargetIdentity:
    """Traccia geometrica per scena singola. Nessuna identificazione dagli abiti."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.reference = None  # solo ID selezionato, compatibilità con la FSM
        self.track_id = None
        self.last_target = None
        self.last_target_t = None
        self.pending = None
        self.pending_t = None
        self.count = 0
        self.blocked = False
        self.reason = "in attesa di selezione geometrica"

    def stop_tracking(self, reason):
        self.blocked = True
        self.track_id = None
        self.reason = reason + "; di' cerca per selezionare nuovamente"
        return None

    @staticmethod
    def coherent(previous, target, dt):
        if not 0 < dt <= IDENTITY_MAX_GAP_S:
            return False
        a = np.asarray(previous["position"][:2], dtype=float)
        b = np.asarray(target["position"][:2], dtype=float)
        return (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and
                float(np.linalg.norm(b-a)) <= min(0.45, 0.08+2.0*dt))

    def select(self, candidates, stamp, allow_new):
        if self.blocked:
            return None
        if self.reference is not None:
            if stamp-self.last_target_t > IDENTITY_MAX_GAP_S:
                return self.stop_tracking("perdita prolungata")
            if len(candidates) > 1:
                return self.stop_tracking("piu candidati geometrici: ambiguita")
            if candidates and candidates[0]["id"] != self.reference:
                return self.stop_tracking("ID cambiato")
            if (candidates and self.coherent(self.last_target, candidates[0], stamp-self.last_target_t)):
                self.last_target = dict(candidates[0])
                self.last_target_t = stamp
                self.reason = f"continuita geometrica id={self.reference}"
                return candidates[0]
            self.reason = "traccia sospesa: misura assente o posizione incoerente"
            return None
        if not allow_new or len(candidates) != 1 or not candidates[0].get("acquirable", True):
            self.pending = None
            self.pending_t = None
            self.count = 0
            self.reason = ("in attesa di segui/cerca" if not allow_new else
                           "acquisizione: serve un solo candidato geometrico affidabile")
            return None
        target = candidates[0]
        if not np.all(np.isfinite(target["position"])):
            self.pending = None
            self.count = 0
            self.reason = "posizione non finita"
            return None
        if (self.pending is not None and self.pending["id"] == target["id"] and
                self.coherent(self.pending, target, stamp-self.pending_t)):
            self.count += 1
        else:
            self.count = 1
        self.pending = dict(target)
        self.pending_t = stamp
        self.reason = f"conferma geometrica id={target['id']} {self.count}/{IDENTITY_CONFIRM_FRAMES}"
        if self.count < IDENTITY_CONFIRM_FRAMES:
            return None
        self.reference = self.track_id = target["id"]
        self.last_target = dict(target)
        self.last_target_t = stamp
        self.reason = f"agganciato id={self.track_id}, solo geometria"
        return target



def detection_is_credible(confidence):
    return math.isfinite(float(confidence)) and confidence >= DETECTION_CONF_THRESH


def search_velocity(state, now):
    """Non ruotare con candidati geometrici credibili o visione non recente.

    Il timer della ricerca continua a scorrere anche durante questa attesa.
    """
    if state["identity"].blocked:
        return 0.0
    if now - state.get("perception_t", 0.0) > LOST_GRACE_S:
        return 0.0
    if state.get("search_blockers", 0) > 0:
        return 0.0
    return SEARCH_OMEGA * state["last_bearing_sign"]


def reset_target(state):
    """Solo 'cerca' dimentica l'identità. Chiamare con lock acquisito."""
    state["identity"].reset()
    state["target_epoch"] += 1
    state.update(locked_id=None, last_seen_t=0.0, last_dist=None,
                 smooth_bearing=None, smooth_dist=None, last_omega=0.0,
                 mode="IDLE", search_start_t=None)
    state["bearing_history"].clear()


def publish_identity(state, candidates, frame_ts, epoch):
    """Commit atomico: risultati iniziati prima di cerca/fermo sono scartati."""
    if epoch != state["target_epoch"]:
        return "inferenza precedente a reset: scartata"
    if time.monotonic() - frame_ts > LOST_GRACE_S:
        return "frame scaduto (>0.8s): scartato"
    target = state["identity"].select(candidates, frame_ts,
                                     state["voice_mode"] in ("FOLLOWING", "SEARCHING_VOICE"))
    previous_id = state["locked_id"]
    previous_stamp = state["last_seen_t"]
    state["locked_id"] = target["id"] if target else None
    if target is None:
        state["smooth_bearing"] = state["smooth_dist"] = None
        return state["identity"].reason
    bearing = target["bearing"]
    if previous_id != target["id"] or state["smooth_bearing"] is None:
        state["smooth_bearing"], state["smooth_dist"] = bearing, target["dist"]
    else:
        alpha = 1.0 - math.exp(-max(0.0, frame_ts - previous_stamp) / FILTER_TAU_S)
        state["smooth_bearing"] += alpha * (bearing - state["smooth_bearing"])
        state["smooth_dist"] += alpha * (target["dist"] - state["smooth_dist"])
    state["raw_bearing"] = bearing
    state["geometry_source"] = target.get("source")
    state["last_seen_t"] = frame_ts
    state["last_dist"] = target["dist"]
    return state["identity"].reason


def do_move(client, vx, vy, omega):
    if DRY_RUN:
        print(f"[dry-run] vx={vx:+.2f} vy={vy:+.2f} omega={omega:+.2f}")
    else:
        client.Move(vx, vy, omega)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class MotionWatchdog:
    """Arbitra i comandi e controlla avanzamento, anche su immagini senza persone.

    Le chiamate SDK sono serializzate; una SDK bloccata richiede comunque
    un timeout/arresto indipendente lato robot.
    """

    def __init__(self, send, timeout, clock=time.monotonic):
        self.send = send
        self.timeout = timeout
        self.clock = clock
        self.lock = threading.Lock()
        self.progress = dict.fromkeys(("capture", "inference", "control"))
        self.reason = None
        self.posture_owned = False

    def beat(self, component, timestamp=None):
        with self.lock:
            self.progress[component] = self.clock() if timestamp is None else timestamp

    def _stale(self):
        now = self.clock()
        return [name for name, stamp in self.progress.items()
                if stamp is None or now - stamp > self.timeout]

    def move(self, vx, vy, omega):
        with self.lock:
            if self.posture_owned:
                return
            if self._stale():
                vx = vy = omega = 0.0
            self.send(vx, vy, omega)

    def check(self):
        with self.lock:
            if self.posture_owned:
                return
            stale = self._stale()
            reason = ", ".join(stale) if stale else None
            if reason != self.reason:
                print(f"[watchdog] stop: {reason}" if reason else "[watchdog] pipeline operativa")
                self.reason = reason
            if stale:
                self.send(0.0, 0.0, 0.0)

    def handoff_posture(self):
        with self.lock:
            if self.posture_owned:
                return False
            # Stop prima del passaggio; nessun Move, incluso cleanup, dopo.
            self.posture_owned = True
            self.send(0.0, 0.0, 0.0)
            return True

    def run(self, stop_event):
        while not stop_event.wait(0.1):
            self.check()


def load_model():
    if os.path.exists(ENGINE_PATH):
        print(f"[cfg] carico motore TensorRT: {ENGINE_PATH}")
        return YOLO(ENGINE_PATH)
    print(f"[cfg] {ENGINE_PATH} non trovato, uso yolo11n-pose.pt (fp32)")
    return YOLO("yolo11n-pose.pt")


def announce(path, label):
    _robot_speaker.announce(path, label)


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
        pipeline.stop()
        raise RuntimeError("Calibrazione RealSense non disponibile") from e

    return pipeline, align


def get_depth_at_point(depth_frame, pt, depth_scale, window=3):
    if not np.all(np.isfinite(pt)) or not math.isfinite(depth_scale) or depth_scale <= 0:
        return None
    h, w = depth_frame.shape
    if not (0 <= pt[0] < w and 0 <= pt[1] < h):
        return None
    x, y = int(pt[0]), int(pt[1])
    x0, x1 = max(0, x - window), min(w, x + window + 1)
    y0, y1 = max(0, y - window), min(h, y + window + 1)
    patch = depth_frame[y0:y1, x0:x1].astype(np.float64) * depth_scale
    valid = patch[(patch > 0) & np.isfinite(patch)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def camera_to_robot(point):
    """RealSense (destra, basso, avanti) -> robot (avanti, sinistra, alto).

    Origine sul piano sotto la camera; yaw/roll di montaggio assunti nulli.
    Pitch fisso confermato: 42.4 gradi dalla verticale, 47.6 sotto l'orizzonte.
    """
    x, y, z = point
    angle = math.radians(CAM_DEPRESSION_DEG)
    return (z * math.cos(angle) - y * math.sin(angle), -x,
            CAMERA_HEIGHT_M - z * math.sin(angle) - y * math.cos(angle))


def get_person_geometry(kxy, kconf, depth, intrinsics, depth_scale):
    # Campiona ciascun giunto separatamente: il pixel medio tra le gambe può
    # appartenere al pavimento o allo sfondo. Media solo dopo la ricostruzione 3D.
    for region, indices in list(KP_PRIORITY.items()) + [("shoulder", (5, 6))]:
        points = []
        for index in indices:
            if kconf[index] <= CONF_THRESH or not np.isfinite(kconf[index]):
                continue
            pixel = kxy[index]
            distance = get_depth_at_point(depth, pixel, depth_scale)
            if distance is None:
                continue
            optical = rs.rs2_deproject_pixel_to_point(intrinsics, list(map(float, pixel)), distance)
            point = camera_to_robot(optical)
            if (np.all(np.isfinite(point)) and point[0] > 0 and
                    (region != "shoulder" or 0.6 <= point[2] <= 2.4)):
                points.append(point)
        if points and (region != "shoulder" or len(points) == 2):
            forward, left, height = np.mean(points, axis=0)
            if math.hypot(forward, left) > ACQUIRE_MAX_DIST:
                continue
            return {"source": region, "dist": math.hypot(forward, left),
                    "bearing": math.atan2(left, forward),
                    "position": (float(forward), float(left), float(height))}
    return None


class SmoothFollower:
    """Anticipazione breve della misura relativa; non stima la velocità assoluta."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.rates = (0.0, 0.0)
        self.output = (0.0, 0.0, 0.0)
        self.tick = None

    def step(self, distance, bearing, stamp, now, source=None):
        dt_control = min(0.15, max(0.001, now - self.tick)) if self.tick is not None else 1 / LOOP_HZ
        self.tick = now
        if self.last is not None and stamp > self.last[0]:
            dt = stamp - self.last[0]
            if dt <= 0.2 and source == self.last[3]:
                raw = (clamp((distance-self.last[1])/dt, -1.0, 1.0),
                       clamp((bearing-self.last[2])/dt, -0.8, 0.8))
                alpha = 1 - math.exp(-dt / 0.2)
                self.rates = tuple(a + alpha*(b-a) for a, b in zip(self.rates, raw))
            else:
                self.rates = (0.0, 0.0)
        if self.last is None or stamp > self.last[0]:
            self.last = (stamp, distance, bearing, source)
        # Compensazione limitata del ritardo. Mai proiettare misure mancanti.
        horizon = 0.12 if now-stamp < 0.15 else 0.0
        predicted_bearing = bearing + clamp(horizon*self.rates[1], -0.06, 0.06)
        error = distance - TARGET_DIST
        error = math.copysign(max(0.0, abs(error)-DEADBAND_DIST), error)
        vx = clamp(KP_LIN * (error + horizon*self.rates[0]), -MAX_VX, MAX_VX)
        vy = clamp(KP_LAT*predicted_bearing, -MAX_VY, MAX_VY) if distance < CLOSE_RANGE_FOR_STRAFE_M else 0.0
        omega = clamp(KP_ANG*predicted_bearing, -MAX_OMEGA, MAX_OMEGA)
        if abs(bearing) > math.radians(ORIENT_THRESHOLD_DEG):
            vx = vy = 0.0
        commands = []
        for desired, previous, acceleration in zip((vx, vy, omega), self.output, (0.8, 0.6, MAX_OMEGA_RATE)):
            rate = acceleration if abs(desired) > abs(previous) else max(acceleration, 1.2)
            commands.append(clamp(desired, previous-rate*dt_control, previous+rate*dt_control))
        if abs(bearing) > math.radians(ORIENT_THRESHOLD_DEG):
            commands[0] = commands[1] = 0.0
        if distance <= TARGET_DIST-DEADBAND_DIST:
            commands[0] = min(0.0, commands[0])
        self.output = tuple(commands)
        return self.output


def alignment_tick(state, now):
    """Solo rotazione; conferma su misure distinte e fresche, mai su un frame congelato."""
    stamp = state["last_seen_t"]
    bearing = state["smooth_bearing"]
    if state["locked_id"] is None or bearing is None or now-stamp > 0.2:
        state["aligned_since"] = None
        return 0.0, False
    if abs(bearing) <= ALIGN_TOLERANCE:
        if state.get("aligned_since") is None:
            state["aligned_since"] = stamp
        return 0.0, stamp-state["aligned_since"] >= ALIGN_HOLD_S
    state["aligned_since"] = None
    return clamp(KP_ANG*bearing, -ALIGN_MAX_OMEGA, ALIGN_MAX_OMEGA), False


def compute_command(bearing, smoothed_dist, last_omega, loop_hz):
    bearing_deg = math.degrees(bearing)
    dist_err = smoothed_dist - TARGET_DIST

    if abs(bearing_deg) > ORIENT_THRESHOLD_DEG:
        vx_target = 0.0
        vy_target = 0.0
        omega_target = clamp(KP_ANG * bearing, -MAX_OMEGA, MAX_OMEGA)
    else:
        vx_target = 0.0 if abs(dist_err) < DEADBAND_DIST else clamp(KP_LIN * dist_err, -MAX_VX, MAX_VX)
        omega_target = clamp(KP_ANG * bearing, -MAX_OMEGA, MAX_OMEGA)
        vy_target = clamp(KP_LAT * bearing, -MAX_VY, MAX_VY) if smoothed_dist < CLOSE_RANGE_FOR_STRAFE_M else 0.0

    max_delta = MAX_OMEGA_RATE / loop_hz
    omega = clamp(omega_target, last_omega - max_delta, last_omega + max_delta)
    return vx_target, vy_target, omega


# ============================================================
# Thread: capture
# ============================================================
def capture_loop(pipeline, align, state, lock, stop_event, motion):
    while not stop_event.is_set():
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        color_frame = frames.get_color_frame()
        depth_frame_rs = frames.get_depth_frame()
        if not color_frame or not depth_frame_rs:
            continue
        color_img = np.asanyarray(color_frame.get_data())
        depth_img = np.asanyarray(depth_frame_rs.get_data())
        intrinsics = depth_frame_rs.profile.as_video_stream_profile().get_intrinsics()
        depth_scale = depth_frame_rs.get_units()
        if not math.isfinite(depth_scale) or depth_scale <= 0:
            raise RuntimeError("Scala della profondità RealSense non valida")
        with lock:
            state["latest_color"] = color_img
            state["latest_depth"] = depth_img
            state["depth_intrinsics"] = intrinsics
            state["depth_scale"] = depth_scale
            state["frame_ts"] = time.monotonic()
            frame_ts = state["frame_ts"]
        motion.beat("capture", frame_ts)


# ============================================================
# Thread: inference (YOLO + tracking + selezione target)
# Attivo sempre: mantiene l'identità selezionata anche in WAITING.
# Una nuova identità può essere selezionata solo in FOLLOWING/SEARCHING_VOICE.
# ============================================================
def inference_loop(model, state, lock, stop_event, motion):
    last_processed_ts = 0.0
    last_log_t = 0.0
    while not stop_event.is_set():
        with lock:
            color_img = state["latest_color"]
            depth_img = state["latest_depth"]
            intrinsics = state["depth_intrinsics"]
            depth_scale = state["depth_scale"]
            frame_ts = state["frame_ts"]
            epoch = state["target_epoch"]
            trusted_id = state["identity"].track_id
            trusted_t = state["identity"].last_target_t

        if color_img is None or frame_ts == last_processed_ts:
            time.sleep(0.005)
            continue
        last_processed_ts = frame_ts

        inference_start = time.monotonic()
        results = model.track(color_img, classes=[0], persist=True,
                               tracker="bytetrack.yaml", verbose=False)
        result = results[0]

        candidates = []
        rejected_confidence = 0
        rejected_geometry = 0
        if result.boxes.id is not None and result.keypoints is not None and result.keypoints.conf is not None:
            boxes = {int(tid): box for tid, box in zip(result.boxes.id.cpu().numpy(),
                                                     result.boxes.xyxy.cpu().numpy())}
            for tid, confidence, kxy, kconf in zip(result.boxes.id.cpu().numpy(),
                                     result.boxes.conf.cpu().numpy(),
                                     result.keypoints.xy.cpu().numpy(),
                                     result.keypoints.conf.cpu().numpy()):
                tid = int(tid)
                keeping_track = (tid == trusted_id and trusted_t is not None and
                                 0 < frame_ts-trusted_t <= 0.2)
                if not (detection_is_credible(confidence) or
                        (keeping_track and math.isfinite(float(confidence)) and confidence >= 0.35)):
                    rejected_confidence += 1
                    continue
                geometry = get_person_geometry(kxy, kconf, depth_img, intrinsics, depth_scale)
                if geometry is None:
                    rejected_geometry += 1
                if geometry is not None:
                    candidates.append({"id": tid, "acquirable": detection_is_credible(confidence), **geometry})
        with lock:
            if epoch == state["target_epoch"] and time.monotonic() - frame_ts <= LOST_GRACE_S:
                state["search_blockers"] = len(candidates)
                state["perception_t"] = frame_ts
            reason = publish_identity(state, candidates, frame_ts, epoch)
            voice_mode = state["voice_mode"]
            measured_dist = state["smooth_dist"]
        now = time.monotonic()
        if now - last_log_t >= 1.0:
            visible = len(result.boxes) if result.boxes is not None else 0
            tracked = len(result.boxes.id) if result.boxes is not None and result.boxes.id is not None else 0
            confidences = [round(float(c), 3) for c in result.boxes.conf.cpu().numpy()] if visible else []
            ids = [int(i) for i in result.boxes.id.cpu().numpy()] if tracked else []
            distance_label = "n/d" if measured_dist is None else f"{measured_dist:.3f}m"
            print(f"[vision] distanza={distance_label} obiettivo={TARGET_DIST:.2f}m mode={voice_mode} box_grezzi={visible} conf={confidences} id={tracked} ids={ids} "
                  f"scarti_conf={rejected_confidence} scarti_geometria={rejected_geometry} "
                  f"blocchi_ricerca={len(candidates)} "
                  f"geometria={len(candidates)} "
                  f"inferenza={now-inference_start:.3f}s eta={now-frame_ts:.3f}s: {reason}")
            last_log_t = now
        # Anche nessun rilevamento è un risultato valido. Usa l'età del frame:
        # un'inferenza lenta non deve rendere fresca un'immagine vecchia.
        motion.beat("inference", frame_ts)


# ============================================================
# Thread: voice listener — riceve cmd e params da bridge_v2.py
# via socket Unix locale e li deposita in state["voice_cmd_pending"] per il
# control loop (ultimo comando, con priorità a un fermo già in attesa).
# ============================================================
def parse_motion_command(msg):
    """Valida il protocollo prima di modificare lo stato del controllo."""
    if not isinstance(msg, dict):
        raise ValueError("comando non valido")
    cmd = msg.get("cmd")
    if cmd in ("segui", "cerca", "fermo", "siediti"):
        return {"cmd": cmd}
    if cmd not in ("walk_forward", "turn"):
        raise ValueError("comando sconosciuto")
    params = msg.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("parametri non validi")
    key, default = ("distance_m", 1.0) if cmd == "walk_forward" else ("angle_deg", 180.0)
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("parametro numerico non finito o non valido")
    if cmd == "walk_forward":
        if value < 0:
            raise ValueError("distance_m deve essere positiva o zero")
        velocity, duration = (0.5, 0.0, 0.0), min(value / 0.5, 15.0)
    else:
        velocity = (0.0, 0.0, 0.5 if value > 0 else -0.5)
        duration = min(abs(math.radians(value) / 0.5), 15.0)
    return {"cmd": cmd, "velocity": velocity, "duration": duration}


def start_manual_motion(state, command, now):
    """Chiamare con state lock acquisito: il manuale sostituisce ogni ricerca."""
    state.update(voice_mode="MANUAL", mode="IDLE", search_start_t=None,
                 voice_search_start_t=None, last_omega=0.0,
                 manual_velocity=command["velocity"],
                 manual_deadline=now + command["duration"])


def manual_motion_tick(state, now):
    """Nessuna attesa bloccante: il loop può consumare subito il prossimo comando."""
    if now >= state["manual_deadline"]:
        state.update(voice_mode="WAITING", manual_deadline=None)
        return (0.0, 0.0, 0.0)
    return state["manual_velocity"]


def voice_listener_loop(state, lock, stop_event):
    if os.path.exists(VOICE_SOCKET_PATH):
        try:
            os.remove(VOICE_SOCKET_PATH)
        except OSError:
            pass

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(VOICE_SOCKET_PATH)
    srv.listen(4)
    srv.settimeout(0.5)  # per poter ricontrollare stop_event periodicamente
    print(f"[voice] in ascolto su {VOICE_SOCKET_PATH}")

    try:
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            try:
                conn.settimeout(2.0)
                data = b""
                while not data.endswith(b"\n") and len(data) < 4096:
                    chunk = conn.recv(256)
                    if not chunk:
                        break
                    data += chunk
                line = data.decode("utf-8", errors="ignore").strip()
                if line:
                    command = parse_motion_command(json.loads(line))
                    with lock:
                        pending = state["voice_cmd_pending"]
                        # Un arresto già ricevuto non può essere sovrascritto.
                        if pending is None or pending["cmd"] != "fermo":
                            state["voice_cmd_pending"] = command
                    print(f"[voice] comando ricevuto: {command['cmd']}")
            except Exception as e:
                print(f"[voice] errore gestione comando: {e}")
            finally:
                conn.close()
    finally:
        srv.close()
        try:
            os.remove(VOICE_SOCKET_PATH)
        except OSError:
            pass


# ============================================================
# Main: init + control loop (fixed LOOP_HZ)
# voice_mode (WAITING/FOLLOWING/SEARCHING_VOICE) sopra la FSM interna
# TRACKING/SEARCHING/IDLE, con identità persistente anche dopo la ricerca.
# ============================================================
def main():
    if len(sys.argv) < 2:
        print(f"Usage: python3 {sys.argv[0]} <network_interface>")
        sys.exit(1)
    iface = sys.argv[1]

    print(f"[cfg] depression={CAM_DEPRESSION_DEG:.1f}deg  "
          f"coverage: {NEAR_LIMIT_M:.2f}m - {FAR_LIMIT_M:.2f}m "
          f"(camera_height={CAMERA_HEIGHT_M}m)")
    print(f"[cfg] distanza obiettivo={TARGET_DIST:.2f}m tolleranza=+/-{DEADBAND_DIST:.2f}m")
    if not (NEAR_LIMIT_M < TARGET_DIST < FAR_LIMIT_M):
        print("[warn] TARGET_DIST fuori dal range di copertura calcolato")

    ChannelFactoryInitialize(0, iface)
    client = LocoClient()
    client.SetTimeout(10.0)
    client.Init()
    time.sleep(1)
    print(f"[cfg] DRY_RUN={DRY_RUN} — {'nessun comando di movimento verrà inviato' if DRY_RUN else 'IL ROBOT SI MUOVERÀ DAVVERO'}")

    pipeline, align = init_camera()
    model = load_model()

    state = {
        "latest_color": None, "latest_depth": None, "frame_ts": 0.0,
        "depth_intrinsics": None, "depth_scale": None,
        "identity": TargetIdentity(), "target_epoch": 0,
        "search_blockers": 0, "perception_t": 0.0,
        "locked_id": None, "last_seen_t": 0.0, "last_dist": None,
        "smooth_bearing": None, "smooth_dist": None, "last_omega": 0.0,
        "mode": "IDLE", "search_start_t": None, "last_bearing_sign": 1.0,
        "bearing_history": deque(maxlen=max(1, int(LOOP_HZ * BEARING_HISTORY_S))),
        # --- NUOVO v5 ---
        "voice_mode": "WAITING",  # WAITING | FOLLOWING | SEARCHING_VOICE | MANUAL
        "voice_cmd_pending": None,
        "voice_search_start_t": None,
        "manual_deadline": None, "manual_velocity": (0.0, 0.0, 0.0),
    }
    lock = threading.Lock()
    stop_event = threading.Event()
    motion = MotionWatchdog(lambda vx, vy, omega: do_move(client, vx, vy, omega),
                            WATCHDOG_TIMEOUT_S)

    threading.Thread(target=capture_loop, args=(pipeline, align, state, lock, stop_event, motion), daemon=True).start()
    threading.Thread(target=inference_loop, args=(model, state, lock, stop_event, motion), daemon=True).start()
    threading.Thread(target=voice_listener_loop, args=(state, lock, stop_event), daemon=True).start()

    threading.Thread(target=motion.run, args=(stop_event,), daemon=True).start()

    print("[run] avvio loop di controllo (v20 — comandi vocali segui/cerca/fermo). Ctrl+C per fermare.")
    print("[run] stato iniziale: WAITING — in attesa di 'segui' o 'cerca' via voce.")
    follower = SmoothFollower()
    last_tracking_log_t = 0.0
    try:
        while True:
            motion.beat("control")
            t0 = time.monotonic()
            now = t0

            # --- 1. consuma l'eventuale comando vocale arrivato dall'ultimo tick ---
            with lock:
                command = state["voice_cmd_pending"]
                state["voice_cmd_pending"] = None
                voice_mode = state["voice_mode"]
                voice_cmd = command["cmd"] if command else None
                if command:
                    state["manual_deadline"] = None

            if voice_mode == "POSTURE_LOCK":
                if command:
                    print("[sit] controllo postura al robot: comandi ignorati; usare telecomando. Nessun riavvio automatico.")
                time.sleep(1.0 / LOOP_HZ)
                continue

            if voice_cmd == "siediti":
                if "--enable-sit" not in sys.argv:
                    print("[sit] disabilitato: avviare con --enable-sit per la prova predisposta")
                    continue
                follower.reset()
                with lock:
                    state["target_epoch"] += 1
                    state["voice_mode"] = "POSTURE_LOCK"
                    state["mode"] = "IDLE"
                    state["locked_id"] = None
                    state["smooth_bearing"] = state["smooth_dist"] = None
                motion.handoff_posture()
                def request_sit():
                    try:
                        if DRY_RUN:
                            print("[sit] DRY_RUN: Sit non inviato; blocco locomozione simulato")
                        else:
                            get_fsm = getattr(client, "GetFsmId", None)
                            if callable(get_fsm):
                                code, before = get_fsm()
                                print("[sit] FSM prima:", code, before)
                                if code != 0:
                                    raise RuntimeError("Lettura FSM fallita: Sit non inviato")
                            else:
                                print("[sit] SDK senza GetFsmId: nessuna telemetria FSM")
                            result = client.Sit()
                            print("[sit] ritorno Sit:", result, "(None non conferma successo)")
                            if callable(get_fsm):
                                print("[sit] FSM dopo richiesta:", get_fsm())
                    except Exception as exc:
                        print("[sit] esito incerto/errore:", repr(exc))
                    print("[sit] POSTURE_LOCK: nessun altro comando locomotorio. Verificare postura reale.")
                threading.Thread(target=request_sit, daemon=True).start()
                continue

            if command:
                follower.reset()
                with lock:
                    state["aligned_since"] = None

            if voice_cmd == "fermo":
                with lock:
                    state["voice_mode"] = "WAITING"
                    state["mode"] = "IDLE"
                    state["target_epoch"] += 1
                    state["locked_id"] = None
                    state["last_dist"] = None
                    state["smooth_bearing"] = None
                    state["smooth_dist"] = None
                    state["last_omega"] = 0.0
                    state["search_start_t"] = None
                    state["voice_search_start_t"] = None
                voice_mode = "WAITING"
                motion.move(0.0, 0.0, 0.0)
                print("[voice-fsm] FERMO -> WAITING")

            elif voice_cmd == "segui":
                with lock:
                    state["voice_mode"] = "FOLLOWING"
                    if (state["identity"].reference is not None and
                            (state["locked_id"] is None or now - state["last_seen_t"] > LOST_GRACE_S)):
                        state["mode"] = "SEARCHING"
                        state["search_start_t"] = now
                voice_mode = "FOLLOWING"
                print("[voice-fsm] SEGUI -> FOLLOWING")

            elif voice_cmd == "cerca":
                with lock:
                    state["voice_mode"] = "SEARCHING_VOICE"
                    state["voice_search_start_t"] = now
                    reset_target(state)
                    state["locked_id"] = None
                    state["last_dist"] = None
                    state["smooth_bearing"] = None
                    state["smooth_dist"] = None
                    state["last_omega"] = 0.0
                voice_mode = "SEARCHING_VOICE"
                print("[voice-fsm] CERCA -> SEARCHING_VOICE (max 60s)")

            elif voice_cmd in ("walk_forward", "turn"):
                with lock:
                    start_manual_motion(state, command, time.monotonic())
                voice_mode = "MANUAL"
                print(f"[voice-fsm] {voice_cmd} -> MANUAL ({command['duration']:.1f}s)")

            # --- 2. dispatch in base al voice_mode corrente ---
            if voice_mode == "WAITING":
                motion.move(0.0, 0.0, 0.0)

            elif voice_mode == "MANUAL":
                with lock:
                    velocity = manual_motion_tick(state, time.monotonic())
                motion.move(*velocity)

            elif voice_mode == "FOLLOWING":
                # === FSM interna con riaggancio della sola identità selezionata ===
                with lock:
                    bearing = state["smooth_bearing"]
                    smoothed_dist = state["smooth_dist"]
                    last_dist = state["last_dist"]
                    last_seen_t = state["last_seen_t"]
                    last_omega = state["last_omega"]
                    locked_id = state["locked_id"]
                    geometry_source = state.get("geometry_source")
                    raw_bearing = state.get("raw_bearing", bearing)
                    mode = state["mode"]
                    search_start_t = state["search_start_t"]
                    last_bearing_sign = state["last_bearing_sign"]

                fresh = (locked_id is not None and bearing is not None
                          and (now - last_seen_t) <= 0.2)

                if not fresh:
                    follower.reset()
                if fresh:
                    vx, vy, omega = follower.step(smoothed_dist, bearing, last_seen_t, now, geometry_source)
                    with lock:
                        state["last_omega"] = omega
                        state["mode"] = "TRACKING"
                        state["bearing_history"].append(bearing)
                        avg_bearing = sum(state["bearing_history"]) / len(state["bearing_history"])
                        state["last_bearing_sign"] = 1.0 if avg_bearing >= 0 else -1.0
                    motion.move(vx, vy, omega)
                    if now - last_tracking_log_t >= 1.0:
                        print(f"[tracking] distanza={smoothed_dist:.3f}m "
                              f"angolo={math.degrees(bearing):+.1f}deg grezzo={math.degrees(raw_bearing):+.1f}deg "
                              f"fonte={geometry_source} "
                              f"richiesta vx={vx:+.3f}m/s vy={vy:+.3f}m/s "
                              f"omega={omega:+.3f}rad/s")
                        last_tracking_log_t = now

                elif mode == "TRACKING":
                    # Non continuare a traslare su una persona non verificata.
                    motion.move(0.0, 0.0, 0.0)
                    # stima non più fresca: decidere se e come mollare il target
                    was_near = last_dist is not None and last_dist < NEAR_LIMIT_M + LOST_NEAR_MARGIN_M
                    time_since_seen = now - last_seen_t
                    if was_near or time_since_seen > LOST_GRACE_S:
                        next_mode = "IDLE" if was_near else "SEARCHING"
                        with lock:
                            state["locked_id"] = None
                            state["last_dist"] = None
                            state["smooth_bearing"] = None
                            state["smooth_dist"] = None
                            state["last_omega"] = 0.0
                            state["mode"] = next_mode
                            state["search_start_t"] = now if next_mode == "SEARCHING" else None
                        motion.move(0.0, 0.0, 0.0)
                        print(f"[fsm] target perso -> {next_mode}"
                              f"{' (near-field, bearing inaffidabile)' if was_near else ''}")
                    # Durante la tolleranza resta fermo, poi cerca la stessa identità.

                elif mode == "SEARCHING":
                    if search_start_t is not None and (now - search_start_t) > SEARCH_TIMEOUT_S:
                        with lock:
                            state["mode"] = "IDLE"
                            state["search_start_t"] = None
                        motion.move(0.0, 0.0, 0.0)
                        print("[fsm] ricerca scaduta senza esito -> IDLE")
                    else:
                        with lock:
                            omega = search_velocity(state, time.monotonic())
                        motion.move(0.0, 0.0, omega)
                else:
                    motion.move(0.0, 0.0, 0.0)

            elif voice_mode == "SEARCHING_VOICE":
                with lock:
                    bearing = state["smooth_bearing"]
                    locked_id = state["locked_id"]
                    last_seen_t = state["last_seen_t"]
                    last_bearing_sign = state["last_bearing_sign"]
                    voice_search_start_t = state["voice_search_start_t"]

                fresh = (locked_id is not None and bearing is not None
                          and (now - last_seen_t) <= 0.2)

                if voice_search_start_t is not None and (now - voice_search_start_t) > VOICE_SEARCH_TIMEOUT_S:
                    motion.move(0.0, 0.0, 0.0)
                    with lock:
                        state["voice_mode"] = "WAITING"
                        state["voice_search_start_t"] = None
                        state["locked_id"] = None
                    announce(AUDIO_NOT_FOUND_PATH, "nessuno trovato entro il tempo massimo")
                    print("[voice-fsm] CERCA: timeout senza esito -> WAITING")

                elif fresh:
                    with lock:
                        state["mode"] = "ALIGNING"
                        omega, aligned = alignment_tick(state, now)
                        if aligned:
                            state["voice_mode"] = "WAITING"
                            state["mode"] = "IDLE"
                            state["voice_search_start_t"] = None
                            state["last_omega"] = 0.0
                    motion.move(0.0, 0.0, omega)
                    if aligned:
                        announce(AUDIO_FOUND_PATH, "persona trovata")
                        print("[voice-fsm] CERCA: allineamento completato -> WAITING")
                else:
                    with lock:
                        state["aligned_since"] = None
                        omega = search_velocity(state, time.monotonic())
                    motion.move(0.0, 0.0, omega)

            elapsed = time.monotonic() - t0
            time.sleep(max(0, 1.0 / LOOP_HZ - elapsed))

    except KeyboardInterrupt:
        print("\n[stop] interruzione manuale")
    finally:
        stop_event.set()
        motion.move(0.0, 0.0, 0.0)
        time.sleep(0.2)
        pipeline.stop()


if __name__ == "__main__":
    main()
