# Unitree G1 Person Follow

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics YOLO Pose](https://img.shields.io/badge/Ultralytics-YOLO%20Pose-111F68)](https://docs.ultralytics.com/)
[![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-5B4B8A)](https://github.com/ifzhang/ByteTrack)
[![Unitree SDK2 Python](https://img.shields.io/badge/Unitree-SDK2%20Python-00AEEF)](https://github.com/unitreerobotics/unitree_sdk2_python)
[![Intel RealSense](https://img.shields.io/badge/Intel-RealSense-0071C5)](https://www.intelrealsense.com/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Whisper](https://img.shields.io/badge/Speech-Whisper-412991)](https://github.com/openai/whisper)
[![Ollama](https://img.shields.io/badge/LLM-Ollama-000000)](https://ollama.com/)
[![Vosk](https://img.shields.io/badge/Offline%20speech-Vosk-4B8BBE)](https://alphacephei.com/vosk/)

An experimental person-detection and following system for the Unitree G1, using an Intel RealSense camera and YOLO Pose. The repository also contains an optional voice-control path: a bridge running on the robot captures commands, a PC server transcribes and interprets them, and the follower executes the resulting action.

> **Safety:** robot motion is safety-critical. `person_follow_v20.py` sets `DRY_RUN = True` by default, so it prints motion commands without sending them to the robot. Do not disable dry-run until the setup, stop behavior, and motion have been evaluated in a controlled environment. The tracker follows a tracking ID using geometric continuity; it does not identify a person.

## Repository structure

| File | Purpose |
| --- | --- |
| `person_follow_v20.py` | Main robot-side follower. Captures color and depth frames, runs YOLO Pose and ByteTrack, estimates target geometry, manages tracking/search states, and computes locomotion commands. It also listens for commands on a Unix socket. |
| `server_5_with_follow.py` | PC-side FastAPI audio service. Whisper transcribes Italian audio; direct phrase matching or Ollama maps a request to an action. Provides `POST /process` and, when requested, `GET /audio/output`. |
| `bridge_v6.py` | Robot-side voice bridge. Vosk detects the wake word and local stop commands, sends recorded audio to the server, and forwards returned actions to the follower's Unix socket. It does not play spoken server replies. |
| `bridge_v6parlato.py` | Alternative bridge that also plays spoken replies from the server. Run only one bridge at a time. |
| `persona_trovata.mp3`, `nessuno_trovato.mp3` | Audio feedback used by the follower after a voice search succeeds or times out. |

The repository contains scripts from several iterations, and some comments or help messages refer to older version names. Check the selected script's options and behavior before deployment. The repository does not include a dependency lockfile, `requirements.txt`, or the deployment-specific `g1_speaker` module imported by the follower.

## How the system works

The project can run in two modes:

1. **Vision-only following:** run `person_follow_v20.py`. The camera, inference, and control pipeline runs on the robot; a voice bridge and PC server are not required. The follower starts in `WAITING` and remains stopped until a command is received through its socket.
2. **Voice-controlled following:** run the PC server and the robot follower, then optionally start one of the bridges. The bridge handles wake-word detection and local emergency-stop phrases; the server handles speech transcription and command interpretation; the follower remains the authority that validates commands and controls motion.

```mermaid
flowchart LR
    Camera[RealSense RGB + depth] --> Capture[Capture thread]
    Capture --> Inference[YOLO Pose + ByteTrack]
    Inference --> Geometry[Target geometry and identity checks]
    Geometry --> Control[15 Hz state machine and motion controller]
    Control --> Robot[Unitree G1 locomotion]
    Mic[Robot microphone] --> Bridge[Vosk voice bridge]
    Bridge -->|WAV /process| Server[FastAPI + Whisper + optional Ollama]
    Server -->|action JSON| Bridge
    Bridge -->|JSON over Unix socket| Control
    Control -->|search feedback audio| Robot
```

### Vision and motion path

`person_follow_v20.py` starts separate capture, inference, voice-listener, and watchdog threads, while the main loop runs the control state machine at 15 Hz. The camera is configured for aligned 640x480 color and depth streams. YOLO Pose detects people and estimates body-joint keypoints in each frame; ByteTrack associates detections across frames and assigns temporary tracking IDs. The follower uses the keypoints—not clothing or facial features—to choose a reliable body location, samples its depth from the RealSense image, and converts it into the person's distance and bearing relative to the robot. Those geometric measurements drive target selection and following. YOLO Pose does not identify who a person is, and a tracking ID is not a persistent identity. Only results belonging to the current target-selection epoch and still fresh enough are published; the control loop consumes the latest valid measurement instead of queueing old frames for later motion.

The geometric selector prioritizes ankle, knee, hip, then shoulder keypoints. It uses the associated depth samples to estimate 3D position, horizontal distance, and bearing. It requires a single reliable candidate and five consecutive geometrically consistent frames before acquiring a new target. Once selected, the tracker does not silently switch to another person: an ID change, ambiguous candidates, or prolonged loss blocks that selection until a new `cerca` command resets it.

The control state machine separates voice-level intent from internal tracking behavior:

- **WAITING:** hold still until `segui` or `cerca` is received.
- **FOLLOWING:** follow the selected track. A stale measurement stops translation. After a prolonged loss, the follower may rotate to reacquire the same track for up to 12 seconds.
- **SEARCHING_VOICE:** `cerca` clears the prior selection and scans for up to 60 seconds. Once one target is acquired, the robot aligns to it, announces success, and returns to `WAITING`.
- **MANUAL:** `walk_forward` and `turn` execute a bounded, timed motion, then return to `WAITING`.
- **fermo:** stop, invalidate the current selection, and return to `WAITING`.

The tracking search rotates at `0.6 rad/s`; automatic reacquisition during following has a 12-second timeout. Voice search has its own 60-second timeout and scans from a reset target state. A target found during voice search must be aligned within 5 degrees for 0.35 seconds before search completes. On timeout, the follower stops and plays `nessuno_trovato.mp3`; on success, it plays `persona_trovata.mp3`.

### Voice command path

The voice path is optional and consists of two scripts plus the follower's socket listener:

1. The bridge continuously reads the microphone and runs a local Vosk recognizer. It forwards a command only after detecting the wake word **NomeRobot** (either with the command or immediately before it).
2. Stop words such as `fermo`, `fermati`, `stop`, and `basta` are recognized locally, including in partial recognition results. The bridge invalidates outstanding requests and sends `fermo` without waiting for the PC server.
3. For other utterances, the bridge sends a WAV recording to `POST /process` on the PC. The server transcribes Italian audio with Whisper. It handles known, complete phrases directly; otherwise, it asks the configured Ollama model for a supported tool/action. The server does not treat arbitrary model text as a movement command.
4. The bridge rejects expired or invalidated responses, then sends a JSON command to `/tmp/g1_follow_voice.sock`. The follower validates the command and its numeric parameters before changing state. This keeps command interpretation separate from motion execution.
5. `bridge_v6.py` uses non-verbal feedback and does not play the server's speech. `bridge_v6parlato.py` also downloads and plays the server's optional audio reply. Both bridges stop locally and invalidate pending responses on a stop command.

By default, the bridge rejects a response older than 45 seconds (configurable from 1 to 120 seconds). The server's TTS is requested by the spoken bridge; a `fermo` action does not receive a spoken confirmation. Audio errors and invalid server responses should be treated as failures, not as evidence that an action was executed.

## Mathematical workflow

### 1. Camera coordinates to target geometry

For each usable pose keypoint, the code samples a small depth patch and uses the RealSense intrinsics to reconstruct a 3D point in camera coordinates. It then transforms that point from RealSense `(right, down, forward)` coordinates to robot `(forward, left, up)` coordinates.

Let $(x,y,z)$ be a point in the optical camera frame, $\theta$ the camera depression angle, and $h$ the camera height. The transform implemented in the code is:

$$
\begin{aligned}
x_r &= z\cos\theta-y\sin\theta,\\
y_r &= -x,\\
z_r &= h-z\sin\theta-y\cos\theta.
\end{aligned}
$$

The horizontal distance and bearing relative to the robot's forward axis are:

$$
d=\sqrt{x_r^2+y_r^2},\qquad
\beta=\mathrm{atan2}(y_r,x_r).
$$

A candidate is within the acquisition range if $d\leq 3.0\,\mathrm{m}$ (`ACQUIRE_MAX_DIST`). New acquisition requires one reliable geometric candidate for five consecutive frames. Between consecutive candidate positions, the time interval must satisfy $0<\Delta t\leq0.8\,\mathrm{s}$ and displacement must not exceed:

$$
\Delta p_{\max}=\min(0.45,\;0.08+2\Delta t)\ \mathrm{m}.
$$

If the tracker ID changes, the track is lost for too long, or multiple candidates make the scene ambiguous, the follower does not silently select someone else. It stops following that selection and requires a new search.

### 2. Filtering and following controller

Distance and bearing are smoothed with an exponential filter with `FILTER_TAU_S = 0.06 s`. For each new measurement, the update factor and filtered value are:

$$
\alpha=1-e^{-\Delta t/\tau},\qquad
\hat q_k=\hat q_{k-1}+\alpha(q_k-\hat q_{k-1}),
$$

where $q$ is either the measured distance or bearing and $\tau=0.06\,\mathrm{s}$. The controller also estimates recent distance and bearing rates to compensate, within limits, for measurement latency. Prediction is used only for fresh measurements; missing measurements are not projected forward.

The desired distance is `TARGET_DIST = 0.60 m`, with a `DEADBAND_DIST = 0.05 m` tolerance. The longitudinal error after applying the deadband is:

$$
e_d=\mathrm{sgn}(d-0.60)\max(|d-0.60|-0.05,0).
$$

The nominal proportional controller calculates forward, lateral, and angular velocity, clipped to configured limits:

$$
\begin{aligned}
v_x &= \mathrm{clip}(0.8e_d,-1.0,1.0),\\
v_y &= \begin{cases}\mathrm{clip}(0.4\beta,-0.3,0.3),&d<0.90\\0,&d\geq0.90,\end{cases}\\
\omega &= \mathrm{clip}(1.2\beta,-0.8,0.8).
\end{aligned}
$$

Here velocities are in m/s and $\omega$ is in rad/s. If $|\beta|>30^\circ$, translation is disabled while the robot turns to align. The implementation further applies bounded latency compensation and rate limits on changes in commanded velocity, so the equations above describe the nominal controller rather than every per-frame adjustment. These parameters are implementation values, not performance or safety guarantees.

### 3. Freshness, loss handling, and watchdog

The controller accepts target measurements only while they are fresh; following requires a measurement no more than 0.2 seconds old. A target may remain temporarily unavailable for up to the 0.8-second loss grace period. During this interval the robot stops translating. Automatic reacquisition can then scan for the previously selected ID; voice search instead clears the old ID and can acquire a new target. If the camera/inference/control pipeline stops making progress for more than `WATCHDOG_TIMEOUT_S = 1.5 s`, the watchdog sends zero velocity. This software watchdog does not replace a hardware emergency stop.

## Setup and running

This repository does not include a `requirements.txt` or machine-specific deployment configuration. Install the dependencies, models, and SDKs required by each script using their upstream instructions and the hardware platform's requirements.

1. **PC/server:** install Python dependencies used by `server_5_with_follow.py`, including FastAPI, Uvicorn, Whisper, HTTPX, and Edge TTS. For requests that are not handled by direct phrase matching, the server expects Ollama on `localhost:11434` with model `qwen2.5:7b-instruct-q4_K_M`.
2. **Robot/follower:** install dependencies used by `person_follow_v20.py`, including NumPy, `pyrealsense2`, Ultralytics, and Unitree SDK2. Connect and calibrate a RealSense camera. Provide `yolo11n-pose.engine`, or allow the script to load `yolo11n-pose.pt`. The imported `g1_speaker` module must also be made available in the runtime environment.
3. Start the server on the PC, for example: `python3 server_5_with_follow.py` (listens on port 8000).
4. Start the follower on the robot, passing the Unitree network interface: `python3 person_follow_v20.py <network_interface>`.
5. Optionally, start **one** bridge on the robot. For example: `python3 bridge_v6.py --model <vosk_model_directory> --api-url http://<pc-ip>:8000`. `bridge_v6parlato.py` accepts similar options and also plays spoken replies.
6. Verify logs, connectivity, stop behavior, and all motion in `DRY_RUN`. Enabling real movement requires responsible evaluation and supervision on the robot.

Use `--list-devices` to list audio devices. See `python3 bridge_v6.py --help` for bridge options. The spoken bridge uses the same Vosk model and server URL options.

## Limitations and operational notes

- Target selection is geometric and based on a tracker ID; it is not biometric recognition and does not guarantee persistent identity.
- YOLO confidence, keypoint quality, depth measurements, and camera calibration affect position estimates. The heuristic thresholds must be validated under real operating conditions.
- Camera height/tilt and target distance settings assume the mounting geometry described in `person_follow_v20.py`.
- The audio server endpoints shown here have no authentication. Run the server only on a trusted network and apply appropriate network restrictions.
- Use the robot's hardware emergency stop for safety-critical situations. Do not rely solely on software, networking, or voice recognition.
