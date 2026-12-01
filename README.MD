# YOLO Person Follow

Sistema sperimentale per il rilevamento e il seguimento di una persona con Unitree G1, camera Intel RealSense e YOLO Pose. Il repository include anche un percorso vocale: un bridge sul robot acquisisce i comandi e un server sul PC li trascrive e interpreta.

> **Attenzione:** il movimento del robot è una funzione safety-critical. In `person_follow_v20.py` `DRY_RUN = True` per impostazione predefinita: vengono stampati i comandi, ma non inviati al robot. Non disabilitare il dry-run finché configurazione, arresto e comportamento non sono stati verificati in un ambiente controllato. Il tracker segue un ID di tracking e una continuità geometrica; non riconosce l'identità di una persona.

## Componenti

| File | Ruolo |
| --- | --- |
| `person_follow_v20.py` | Acquisisce immagini RGB e profondità, rileva pose con YOLO, stima posizione e bearing del target e calcola i comandi di locomozione. Espone un socket Unix per i comandi vocali. |
| `server_5_with_follow.py` | Server FastAPI per l'audio: Whisper trascrive l'italiano e un'interpretazione diretta o Ollama converte la richiesta in un'azione. Espone `POST /process` e, se richiesto, `GET /audio/output`. |
| `bridge_v6.py` | Bridge audio sul robot: Vosk rileva la wake word e le richieste, invia l'audio al server e inoltra le azioni al socket locale del follower. L'arresto è gestito localmente. |
| `bridge_v6parlato.py` | Variante del bridge che riproduce anche le risposte audio del server. |
| `persona_trovata.mp3`, `nessuno_trovato.mp3` | Feedback audio della ricerca vocale del follower. |
| `bridge_v6parlato.py`, `bridge_v6.py` | Varianti alternative del bridge; avviarne una sola alla volta. |

I nomi dei file e i commenti interni riflettono anche versioni precedenti del progetto; verificare sempre le opzioni e la compatibilità direttamente nello script utilizzato.

## Workflow

Il percorso di tracking usa tre thread principali: acquisizione RealSense, inferenza YOLO Pose con tracking ByteTrack e ciclo di controllo a 15 Hz. Un watchdog arresta il movimento se uno dei thread smette di aggiornare il proprio avanzamento. Il bridge vocale è opzionale: il follower può essere eseguito anche senza inviare comandi vocali.

### 1. Dalla camera alla geometria del target

I keypoint della persona sono ordinati per priorità (caviglie, ginocchia, anche, spalle). Per ciascun keypoint valido si campiona la profondità e si ricostruisce il punto 3D con gli intrinseci della camera. La conversione dal sistema RealSense `(destra, basso, avanti)` al sistema robot `(avanti, sinistra, alto)` applica la posa camera configurata nello script.

Indicando con $(x,y,z)$ il punto nel sistema ottico, con $\theta$ la depressione della camera e con $h$ la sua altezza, la trasformazione implementata è:

$$
\begin{aligned}
x_r &= z\cos\theta-y\sin\theta,\\
y_r &= -x,\\
z_r &= h-z\sin\theta-y\cos\theta.
\end{aligned}
$$

La distanza orizzontale e il bearing rispetto all'asse frontale del robot sono:

$$
d=\sqrt{x_r^2+y_r^2},\qquad
\beta=\operatorname{atan2}(y_r,x_r).
$$

Una misura è acquisibile entro `ACQUIRE_MAX_DIST = 3.0 m`. Durante l'acquisizione deve esserci un solo candidato geometrico affidabile per cinque frame consecutivi. La coerenza tra due posizioni successive richiede un intervallo $0<\Delta t\leq0.8\,\mathrm{s}$ e uno spostamento non superiore a:

$$
\Delta p_{\max}=\min(0.45,\;0.08+2\Delta t)\ \mathrm{m}.
$$

Se l'ID cambia, la traccia si interrompe troppo a lungo o la scena diventa ambigua, il follower non sceglie silenziosamente un'altra persona: resta fermo e richiede una nuova ricerca.

### 2. Filtraggio e comando di inseguimento

Bearing e distanza vengono filtrati con un esponenziale a costante temporale `FILTER_TAU_S = 0.06 s`. Per una misura nuova, il fattore di aggiornamento è:

$$
\alpha=1-e^{-\Delta t/\tau},\qquad
\hat q_k=\hat q_{k-1}+\alpha(q_k-\hat q_{k-1}),
$$

con $q$ pari alla distanza o al bearing misurato e $\tau=0.06\,\mathrm{s}$. Il controller stima inoltre le variazioni recenti di distanza e bearing per compensare, in modo limitato, la latenza delle misure recenti.

La distanza desiderata è `TARGET_DIST = 0.60 m`, con una zona morta di `DEADBAND_DIST = 0.05 m`. L'errore longitudinale con zona morta è:

$$
e_d=\operatorname{sgn}(d-0.60)\max(|d-0.60|-0.05,0).
$$

Il controller proporzionale calcola velocità longitudinale, laterale e velocità angolare, saturandole ai limiti configurati:

$$
\begin{aligned}
v_x &= \operatorname{clip}(0.8e_d,-1.0,1.0),\\
v_y &= \begin{cases}\operatorname{clip}(0.4\beta,-0.3,0.3),&d<0.90\\0,&d\geq0.90,\end{cases}\\
\omega &= \operatorname{clip}(1.2\beta,-0.8,0.8).
\end{aligned}
$$

Le velocità sono espresse in m/s e $\omega$ in rad/s. Se $|\beta|>30^\circ$, il robot ruota per riallinearsi e non trasla. Le uscite sono inoltre limitate nel loro tasso di variazione per rendere il movimento più fluido. I valori sono parametri del controller, non garanzie di prestazione o sicurezza.

### 3. Stati di tracking e ricerca

- **WAITING:** fermo, in attesa di `segui` o `cerca`.
- **FOLLOWING:** segue la traccia già selezionata. Se la misura diventa obsoleta, interrompe la traslazione; dopo una perdita prolungata può cercare la stessa traccia per un massimo di 12 s.
- **SEARCHING_VOICE:** `cerca` azzera la selezione precedente e avvia una ricerca vocale fino a 60 s. La rotazione di ricerca è `0.6 rad/s`; quando trova un candidato, il robot si allinea e termina la ricerca.
- **MANUAL:** `walk_forward` o `turn` esegue un movimento temporizzato, poi torna in attesa.
- **fermo:** interrompe il movimento, invalida la selezione e torna a **WAITING**.

Le misure sono considerate fresche solo entro le finestre temporali definite nel codice. Se il watchdog rileva un thread non aggiornato per più di 1.5 s, comanda velocità nulle. Il watchdog software non sostituisce un arresto di emergenza hardware.

### 4. Percorso dei comandi vocali

Il bridge ascolta la wake word **Camillo** e riconosce l'arresto anche senza contattare il server. Le richieste vengono inviate al server FastAPI; Whisper produce una trascrizione e l'interpretazione restituisce un'azione supportata. Il bridge scarta risposte scadute o precedenti a un arresto, quindi invia al socket Unix `/tmp/g1_follow_voice.sock` un messaggio JSON con comando e parametri. Il follower valida il comando prima di aggiornare la macchina a stati.

Nel bridge senza parlato l'audio non viene riprodotto; la variante `bridge_v6parlato.py` riproduce invece la risposta del server. In entrambi i casi il bridge interrompe localmente il movimento quando rileva parole di arresto e invalida le risposte pendenti.

## Avvio e configurazione

Il progetto non include un `requirements.txt` né la configurazione delle macchine: dipendenze, modelli e SDK vanno installati secondo le rispettive istruzioni e in base all'hardware disponibile.

1. Configurare il PC/server con Python e le dipendenze usate da `server_5_with_follow.py` (FastAPI, Uvicorn, Whisper, HTTPX ed Edge TTS). Per l'interpretazione non diretta, il server si aspetta Ollama su `localhost:11434` con il modello `qwen2.5:7b-instruct-q4_K_M`.
2. Sul robot installare le dipendenze usate da `person_follow_v20.py`, tra cui NumPy, `pyrealsense2`, Ultralytics e Unitree SDK2. Preparare una camera RealSense e il modello `yolo11n-pose.engine` oppure consentire il caricamento di `yolo11n-pose.pt`. È inoltre importato `g1_speaker`, che deve essere disponibile nell'ambiente di esecuzione.
3. Avviare il server sul PC, per esempio con `python3 server_5_with_follow.py` (ascolta sulla porta 8000).
4. Sul robot, avviare il follower indicando l'interfaccia di rete Unitree: `python3 person_follow_v20.py <interfaccia_di_rete>`.
5. Facoltativamente, avviare **un solo** bridge. Esempio: `python3 bridge_v6.py --model <cartella_modello_vosk> --api-url http://<ip-pc>:8000`. `bridge_v6parlato.py` accetta opzioni analoghe e usa anche la riproduzione audio.
6. Verificare log, connessioni, arresto e comportamento in `DRY_RUN`. L'abilitazione del movimento reale richiede valutazione e supervisione responsabili sul robot.

Per elencare i dispositivi audio del bridge, usare `--list-devices`. Le opzioni complete sono disponibili con `python3 bridge_v6.py --help`.

## Limiti e note operative

- La selezione è geometrica e basata sull'ID del tracker: non è riconoscimento biometrico o garanzia di identità persistente.
- Confidenza YOLO, qualità dei keypoint, profondità e calibrazione camera influenzano la stima; le soglie euristiche vanno validate con dati e condizioni reali.
- Parametri di inclinazione/altezza camera e target distance in `person_follow_v20.py` presuppongono il montaggio indicato nel codice.
- Il server audio espone endpoint HTTP senza autenticazione nel codice mostrato: eseguirlo solo su una rete fidata e configurare le regole di rete di conseguenza.
- Per problemi di movimento o sicurezza, privilegiare l'arresto hardware e non fare affidamento esclusivo su software, rete o riconoscimento vocale.
