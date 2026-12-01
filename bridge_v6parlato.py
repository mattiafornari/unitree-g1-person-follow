"""Bridge v5 parlato: risposte vocali dal server v3, compatibile con person_follow_v7.

Dipendenze hardware importate solo in main. Vedi README_VOCE_V4.md.
Nessuna chiamata alla SDK motoria e nessun download automatico di modelli.
"""
import argparse
from collections import deque
import io
import json
import math
from pathlib import Path
import queue
import re
import socket
import threading
import time
import wave

STOP_WORDS = {"fermo", "fermati", "stop", "basta", "arrestati"}
ACTIONS = {"siediti", "segui", "cerca", "fermo", "walk_forward", "turn"}
RESPONSE_MAX_AGE_S = 45.0  # configurabile; lo stop invalida sempre le risposte precedenti
SOCKET_PATH = "/tmp/g1_follow_voice.sock"


def words(text):
    return re.findall(r"\w+", text.lower())


def stop_requested(text):
    # Scelta prudente: una parola di arresto, anche in una frase, prevale.
    return bool(STOP_WORDS.intersection(words(text)))


def addressed(text):
    tokens = words(text)
    return bool(tokens) and (tokens[0] == "camillo" or tokens[:2] == ["ehi", "camillo"])


def send_command(name, params=None):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(0.3)
        channel.connect(SOCKET_PATH)
        channel.sendall((json.dumps({"cmd": name, "params": params or {}}) + "\n").encode())


class CommandGate:
    """Serializza invii e invalida tutte le risposte PC precedenti a uno stop."""
    def __init__(self, sender=send_command, silence=lambda: None):
        self.sender = sender
        self.lock = threading.Lock()
        self.generation = 0
        self.silence = silence

    def token(self):
        with self.lock:
            return self.generation

    def stop(self):
        with self.lock:
            self.generation += 1  # invalida anche se il socket non è disponibile
            self.silence()
            self.sender("fermo")

    def dispatch(self, action, token):
        with self.lock:
            if token != self.generation:
                return False
            name = action.get("name")
            if name not in ACTIONS:
                raise ValueError(f"Azione non supportata: {name}")
            if name == "fermo":
                self.generation += 1
                self.silence()
            self.sender(name, action.get("params", {}))
            return True


def wav_bytes(pcm, rate):
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return out.getvalue()


class Listener:
    """Un decoder continuo; invio al PC solo dopo Camillo, stop anche sui parziali."""
    def __init__(self, recognizer, gate, jobs, rate, notify=print, clock=time.monotonic,
                 speaking=lambda: False):
        self.recognizer, self.gate, self.jobs = recognizer, gate, jobs
        self.rate, self.notify, self.clock = rate, notify, clock
        self.speaking = speaking
        self.reset()

    def reset(self):
        self.recognizer.Reset()
        self.buffer = deque()
        self.size = 0
        self.started = None
        self.armed_until = 0
        self.stopped = False
        self.token = self.gate.token()
        self.echo_utterance = False

    def feed(self, pcm):
        if self.speaking():
            self.echo_utterance = True
            self.armed_until = 0
        self.buffer.append(pcm)
        self.size += len(pcm)
        # Mantiene max 8 secondi; se una frase è troppo lunga non viene eseguita.
        while self.size > self.rate * 2 * 8 and self.buffer:
            self.size -= len(self.buffer.popleft())
        final = self.recognizer.AcceptWaveform(pcm)
        result = json.loads(self.recognizer.Result() if final else self.recognizer.PartialResult())
        text = result.get("text" if final else "partial", "")
        if text and self.started is None:
            self.started = self.clock()
            self.token = self.gate.token()
        if stop_requested(text) and not self.stopped:
            self.stopped = True
            self.armed_until = 0
            self.gate.stop()
            self.notify("Arresto locale inviato")
        if not final:
            return
        now = self.clock()
        tokens = words(text)
        wake = addressed(text)
        only_wake = tokens in (["camillo"], ["ehi", "camillo"])
        if self.stopped or self.echo_utterance:
            self.armed_until = 0
        elif only_wake:
            self.armed_until = now + 4.0
            self.notify("Camillo in ascolto del comando")
        elif tokens and (wake or now < self.armed_until):
            if self.started is not None and now - self.started <= 8:
                try:
                    self.jobs.put_nowait((self.token, now, wav_bytes(b"".join(self.buffer), self.rate)))
                    self.notify("Comando ricevuto")
                except queue.Full:
                    self.notify("PC occupato: ripetere il comando dopo la risposta")
            else:
                self.notify("Frase troppo lunga: ripetere Camillo e un comando breve")
            self.armed_until = 0
        self.buffer.clear()
        self.size = 0
        self.started = None
        self.stopped = False
        self.token = self.gate.token()
        self.echo_utterance = False


def process_job(job, gate, post, api_url, clock=time.monotonic, speak=None):
    token, created, audio = job
    if token != gate.token() or clock() - created > 8:
        return False
    response = post(f"{api_url}/process", files={"audio": ("audio.wav", audio, "audio/wav")},
                    timeout=(3, RESPONSE_MAX_AGE_S + 5), params={"synthesize": "true"})
    response.raise_for_status()
    data = response.json()
    # Una risposta troppo tardiva non deve iniziare un movimento inatteso.
    if clock() - created > RESPONSE_MAX_AGE_S or token != gate.token():
        return False
    print(f"PC: {data.get('reply', '')}")
    action = data.get("action")
    dispatched = gate.dispatch(action, token) if action else False
    # Il movimento precede l'audio; uno stop non riceve una conferma parlata.
    if speak and data.get("audio_url") and (not action or dispatched) and (not action or action.get("name") != "fermo"):
        speak(data["audio_url"], token)
    return dispatched


class SpeechPlayer:
    """Download sul worker; avvio/stop atomici rispetto alla generazione comandi."""
    def __init__(self, music, get, api_url, clock=time.monotonic):
        self.music, self.get, self.api_url, self.clock = music, get, api_url, clock
        self.active = threading.Event()
        self.tail_until = 0

    def speaking(self):
        return self.active.is_set() or self.clock() < self.tail_until

    def stop(self):
        self.music.stop()
        self.tail_until = self.clock() + 0.5
        self.active.clear()

    def play(self, path, token, gate):
        # I server del progetto espongono soltanto questo endpoint audio.
        if path != "/audio/output":
            raise ValueError("Endpoint audio non previsto")
        if token != gate.token():
            return
        response = self.get(self.api_url + path, timeout=(3, 8))
        response.raise_for_status()
        audio = io.BytesIO(response.content)
        with gate.lock:
            if token != gate.generation:
                return
            self.active.set()
            try:
                self.music.load(audio, "mp3")
                self.music.play()
            except Exception:
                self.active.clear()
                raise
        try:
            deadline = self.clock() + 10
            while self.music.get_busy() and token == gate.token() and self.clock() < deadline:
                time.sleep(0.05)
        finally:
            with gate.lock:
                self.stop()


def worker(jobs, gate, done, api_url, notify, player):
    import requests
    while not done.is_set():
        try:
            job = jobs.get(timeout=0.2)
        except queue.Empty:
            continue
        try:
            if process_job(job, gate, requests.post, api_url,
                           speak=lambda path, token: player.play(path, token, gate)):
                notify("Comando inoltrato")
            else:
                print("Nessuna azione: risposta scaduta, annullata o solo testuale")
        except Exception as exc:
            print(f"Errore PC/socket: {exc}")


class AudioRecovery:
    """Arresta e risincronizza dopo un gap; non riprende il comando precedente."""
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.failures = deque()

    def recover(self, reason, gate, listener, audio, jobs, faults):
        gate.stop()  # invalida anche le risposte HTTP ancora in volo
        faults.clear()  # nuovi fault durante il reset restano segnalati
        for buffer in (audio, jobs):
            while True:
                try:
                    buffer.get_nowait()
                except queue.Empty:
                    break
        listener.reset()
        now = self.clock()
        self.failures.append(now)
        while self.failures and now - self.failures[0] > 10:
            self.failures.popleft()
        print(f"[audio] {reason}; stop inviato, audio vecchio scartato ({len(self.failures)}/3 in 10s)")
        if len(self.failures) >= 3:
            raise RuntimeError("Audio instabile: tre interruzioni in 10s. Controllare microfono/carico Jetson.")
        print("[audio] Ascolto ripristinato. Ripetere Camillo e il comando; nessuna ripresa automatica.")

def main():
    global RESPONSE_MAX_AGE_S
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Cartella modello Vosk italiano locale")
    parser.add_argument("--device", help="Nome o indice microfono; preferire una sorgente con AEC")
    parser.add_argument("--api-url", default="http://192.168.123.100:8000")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--response-max-age", type=float, default=45.0, help="Scadenza risposta PC in secondi (default 45)")
    args = parser.parse_args()
    if not math.isfinite(args.response_max_age) or not 1 <= args.response_max_age <= 120:
        parser.error("--response-max-age deve essere tra 1 e 120 secondi")
    RESPONSE_MAX_AGE_S = args.response_max_age
    import sounddevice as sd
    if args.list_devices:
        print(sd.query_devices())
        return
    from vosk import Model, KaldiRecognizer
    if not args.model or not Path(args.model).is_dir():
        parser.error("Modello Vosk locale assente: vedere README_bridge_v3.md")
    model = Model(args.model)
    if model.vosk_model_find_word("camillo") < 0:
        parser.error("Il modello non contiene 'camillo': serve un vocabolario italiano che includa Camillo")
    device = int(args.device) if args.device and args.device.isdigit() else args.device
    rate = int(sd.query_devices(device, "input")["default_samplerate"])
    sd.check_input_settings(device=device, channels=1, dtype="int16", samplerate=rate)
    recognizer = KaldiRecognizer(model, rate)
    audio = queue.Queue(maxsize=40)  # buffer di burst; limite di eta resta 0.5s
    jobs = queue.Queue(maxsize=1)
    done, overflow = threading.Event(), threading.Event()
    fault_reason = [""]
    recovery = AudioRecovery()
    import requests
    import pygame
    pygame.mixer.init()
    player = SpeechPlayer(pygame.mixer.music, requests.get, args.api_url)
    gate = CommandGate(silence=player.stop)

    # I toni confermano il risveglio; il worker riproduce le risposte del server.
    try:
        import pygame
        import array
        # Usa il formato già configurato, senza reinizializzare il mixer.
        frequency, _, channels = pygame.mixer.get_init()
        tone = pygame.mixer.Sound(buffer=array.array("h", [int(1500 * math.sin(2 * math.pi * 880 * i / frequency))
                                                          for i in range(int(frequency * 0.05))
                                                          for _ in range(channels)]).tobytes())
    except Exception as exc:
        tone = None
        print(f"Feedback sonoro non disponibile: {exc}")

    def notify(message):
        print(message)
        if tone is not None:
            tone.play()

    listener = Listener(recognizer, gate, jobs, rate, notify, speaking=player.speaking)

    def callback(indata, frames, timing, status):
        if status:
            fault_reason[0] = f"PortAudio: {status}"
            overflow.set()
        try:
            audio.put_nowait((time.monotonic(), bytes(indata)))
        except queue.Full:
            fault_reason[0] = "Coda audio piena: decoder in ritardo"
            overflow.set()

    # Verifica il collegamento e porta il follower in attesa prima di ascoltare.
    gate.stop()
    threading.Thread(target=worker, args=(jobs, gate, done, args.api_url, notify, player), daemon=True).start()
    try:
        with sd.RawInputStream(samplerate=rate, blocksize=int(rate * 0.05), device=device,
                               dtype="int16", channels=1, callback=callback):
            print("Ascolto continuo: 'Camillo, seguimi'; 'fermo' sempre locale. Ctrl+C per uscire.")
            while not done.is_set():
                if overflow.is_set():
                    recovery.recover(fault_reason[0], gate, listener, audio, jobs, overflow)
                    continue
                try:
                    stamp, pcm = audio.get(timeout=1)
                except queue.Empty:
                    raise RuntimeError("Microfono non risponde")
                if time.monotonic() - stamp > 0.5:
                    recovery.recover("Frame audio piu vecchio di 0.5s", gate, listener, audio, jobs, overflow)
                    continue
                listener.feed(pcm)
    except KeyboardInterrupt:
        print("Chiusura")
    finally:
        done.set()
        try:
            gate.stop()
        except Exception as exc:
            print(f"ARRESTO NON INOLTRATO: {exc}")


if __name__ == "__main__":
    main()
