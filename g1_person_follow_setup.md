# Person-Following su Unitree G1 — Setup e Log Tecnico

## Obiettivo

Far sì che il G1 segua una persona in movimento, camminando in modo appropriato, usando la locomotion policy RL già presente onboard (zero-shot, nessun training necessario) più un layer di percezione/tracking che genera i comandi di velocità.

## Hardware

- Robot: Unitree G1 EDU U6, mano Inspire RH56DFTP
- Compute robot: Jetson Orin NX 16GB — JetPack 5.1.1, CUDA 11.4, Python 3.8
- Camera: Intel RealSense D435i, montata puntata verso il basso
  - Tilt dalla verticale: 42.4° → depressione dall'orizzonte: 47.6°
  - VFOV misurato (mount fisico/CAD): 55.2°
  - Altezza da terra: 1.25 m
  - Copertura a terra calcolata: **0.33 m – 3.43 m** davanti al robot
  - HFOV/VFOV letti a runtime dalle intrinsics della camera: 55.5° / 43.1° (fallback hardcoded nello script: 86°, da verificare — discrepanza con la lettura live, probabilmente dovuta alla risoluzione/stream configurato; la lettura a runtime ha comunque precedenza)

## Architettura

```
YOLO11-pose (persona, tracked) → grounding point (caviglia) → bearing + distanza
   → smoothing EMA → errore vs setpoint → (vx, vy, ω)
   → LocoClient.Move() → [locomotion policy RL onboard Unitree, già zero-shot]
```

Punti chiave della scelta architetturale:

- **Nessuna nuova locomotion/navigation policy da caricare**: il G1 ha già un controllore RL onboard esposto via `LocoClient.Move(vx, vy, omega)`, che gestisce equilibrio e gait. Il progetto genera solo i tre numeri di velocità target.
- **Grounding point = caviglia, non bbox**: con la camera inclinata verso il basso, il corpo intero raramente rientra nel frame. Priorità keypoint: caviglia (15,16) → ginocchio (13,14) → anca (11,12), in base a quali sono sopra soglia di confidenza.
- **Target lock persistente**: un ID di tracking (ByteTrack, incluso in Ultralytics) viene agganciato alla prima persona rilevata (la più vicina per depth) e mantenuto — nessun "insegui chiunque sia più vicino ora" quando il target si perde temporaneamente.
- **Distinzione lost-near vs lost-far**: se il target viene perso mentre era vicino al limite di copertura minimo (0.33 m + margine), probabile uscita dal basso del frame per eccessiva vicinanza → stop immediato. Se perso mentre era lontano, grace period (0.8 s) poi stop.

## Modello di percezione: perché YOLO11-pose e non YOLO26

`ultralytics>=8.3.187` introduce `polars` come dipendenza obbligatoria. `polars` non ha wheel precompilata per aarch64+Python 3.8, quindi pip tenta la build da sorgente Rust; il bootstrap automatico di Rust (`puccinialin`) richiede a sua volta Python≥3.9 — deadlock strutturale sul Python 3.8 di JetPack 5.1.1, non risolvibile senza compilare `polars` da sorgente sul Jetson (lento, fragile).

**Fix**: pin esplicito a `ultralytics<8.3.187` (risolto a `8.3.186`), che non richiede `polars`. Conseguenza accettata: niente YOLO26 su questo setup — YOLO11n-pose è la scelta corretta, non un ripiego temporaneo.

## Problemi di ambiente incontrati e risolti

### 1. Isolamento venv su Jetson
Torch/torchvision su JetPack 5.1.1 sono build custom NVIDIA (CUDA 11.4/aarch64), non disponibili come wheel PyPI generiche. Venv creato con `--system-site-packages` per ereditarle, evitando di romperle con una reinstallazione isolata.

### 2. `polars`/`puccinialin` (vedi sopra)
Risolto pinnando `ultralytics<8.3.187`.

### 3. Mismatch torch/torchvision dopo `pip install torchvision` senza `--no-deps`
Installare la wheel `torchvision` matched (NVIDIA, versione `0.16.2+c6f3977`) **senza** `--no-deps` ha fatto sì che pip risolvesse anche `torch` da PyPI generico, sostituendo silenziosamente il build NVIDIA (`2.1.0a0+41361538.nv23.6`) con un torch 2.4.1 stock — causando `RuntimeError: Couldn't load custom C++ ops` all'inferenza.

**Fix definitivo**: reinstallare entrambe le wheel matched con `--force-reinstall --no-deps`:
```bash
pip install --force-reinstall --no-deps \
  https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl

pip install --force-reinstall --no-deps \
  https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.16.2+c6f3977-cp38-cp38-linux_aarch64.whl
```
**Regola per il futuro**: qualsiasi `pip install` di torch/torchvision su questo Jetson va sempre con `--no-deps`.

### 4. `unitree_sdk2_python` e `pyrealsense2` già presenti a livello di sistema
Ereditati via `--system-site-packages` da installazioni precedenti (`~/inspire_hand_ws/unitree_sdk2_python`, pyrealsense2 2.55.1.6486) — nessuna reinstallazione necessaria.

## Setup ambiente — sequenza comandi (validata)

```bash
mkdir -p ~/g1_follow
cd ~/g1_follow

python3 -m venv --system-site-packages venv_loco
source venv_loco/bin/activate

# verifica eredità torch di sistema
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# atteso: 2.1.0a0+41361538.nv23.6 True

# cyclonedds — versione richiesta dall'SDK: 0.10.2
pip show cyclonedds   # se assente o diverso: pip install cyclonedds==0.10.2

# unitree_sdk2_python — verificare che sia già visibile, altrimenti installare da source
python3 -c "import unitree_sdk2py; print(unitree_sdk2py.__file__)"

# ultralytics — pinnato per evitare la dipendenza polars
pip install "ultralytics<8.3.187"

# se il comando sopra ha alterato torch/torchvision, ripristinare le wheel matched:
pip install --force-reinstall --no-deps <wheel torch NVIDIA nv23.06>
pip install --force-reinstall --no-deps <wheel torchvision 0.16.2+c6f3977>

# pyrealsense2 — verificare presenza
python3 -c "import pyrealsense2"

# lap (dipendenza di bytetrack) — auto-installata da Ultralytics al primo model.track()
```

Verifica finale:
```bash
python3 -c "
from ultralytics import YOLO
m = YOLO('yolo11n-pose.pt')
r = m('https://ultralytics.com/images/bus.jpg')
print('inference ok', r[0].keypoints.shape)
"
# atteso: inference ok torch.Size([4, 17, 3])  (o N persone rilevate nell'immagine)
```

## Script: `person_follow.py`

Percorso: `~/g1_follow/person_follow.py`

### Config principali
| Parametro | Valore | Note |
|---|---|---|
| `CAMERA_HEIGHT_M` | 1.25 | misurato |
| `CAM_TILT_FROM_VERTICAL_DEG` | 42.4 | misurato |
| `VFOV_DEG` | 55.2 | misurato (mount fisico) |
| `HFOV_FALLBACK_DEG` | 86.0 | usato solo se la lettura intrinsics fallisce |
| `TARGET_DIST` | 1.3 m | setpoint distanza di following |
| `MAX_VX` / `MAX_OMEGA` | 0.6 / 0.8 | clamp di sicurezza |
| `LOOP_HZ` | 15 | frequenza minima del loop di controllo |
| `WATCHDOG_TIMEOUT_S` | 0.5 | stop forzato se il loop percezione si blocca |
| `LOST_GRACE_S` | 0.8 | grace period prima dello stop su target perso "lontano" |
| `EMA_ALPHA` | 0.3 | smoothing bearing/distanza |
| `DRY_RUN` | **True di default** | stampa i comandi invece di muoverli |

### HFOV auto-rilevato
Lo script legge HFOV/VFOV reali dalle intrinsics del color stream RealSense a runtime (`rs.rs2_fov`), invece di assumerli da datasheet — `HFOV_FALLBACK_DEG` è usato solo se questa lettura fallisce.

### Sicurezza incorporata
- **`DRY_RUN`**: quando `True`, calcola e stampa `vx/vy/omega` senza mai chiamare `client.Move()`. Va verificato prima di ogni modifica sostanziale ai parametri di controllo.
- **Watchdog thread indipendente**: forza stop se il loop principale si blocca per più di `WATCHDOG_TIMEOUT_S`.
- **Smoothing EMA** su bearing e distanza: riduce il jitter naturale del keypoint caviglia durante il passo (oscillazione sinistra/destra ad ogni falcata), che senza filtro produceva inversioni di segno di `omega`/`vx` frame-a-frame.
- **Nessuna sequenza di stand-up automatica**: lo script assume il robot già portato in stato di camminata dal controller fisico prima del lancio (rimossa una precedente sequenza `Damp()`→`Squat2StandUp()` su richiesta esplicita, per non interferire con lo stato già impostato manualmente).

### Logica di selezione/perdita target
- Aggancio iniziale: persona rilevata più vicina per depth (mediana in una finestra 3×3 px attorno al grounding point, non singolo pixel).
- Perso mentre vicino al limite di copertura minimo (`NEAR_LIMIT_M + margine`): stop immediato, probabile uscita dal basso del frame.
- Perso mentre lontano: grace period 0.8 s, poi stop e reset del lock — mai riassegnazione automatica ad un altro ID.

## Stato attuale / prossimi passi

- [x] Pipeline percezione + tracking validata (inferenza su immagine di test, 4 persone rilevate correttamente)
- [x] Geometria camera calcolata e verificata (range di copertura compatibile con `TARGET_DIST`)
- [x] Dry-run testato: valori di comando stabili dopo introduzione smoothing EMA
- [ ] Test con `DRY_RUN = False` sul robot reale (spazio libero, telecomando fisico di sicurezza pronto)
- [ ] Verificare se serve un `client.Start()` esplicito dopo aver portato il robot in stato di cammino — non confermabile a priori, dipende dalla versione firmware
- [ ] Verificare/pinnare la versione di `cyclonedds` (0.10.2 richiesta dall'SDK) se non già allineata
- [ ] Chiarire discrepanza HFOV (86° assunto vs 55.5° letto a runtime dalle intrinsics) — verificare risoluzione/stream RealSense effettivamente in uso
- [ ] Possibile estensione futura: fusione con LiDAR MID-360 per bearing/distanza ridondanti in caso di occlusione parziale del target visivo
