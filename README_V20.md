# Compatibilità SDK Sit — v20

L'SDK del Jetson espone Sit (SetFsmId(3)) ma non GetFsmId. Il test originale
falliva prima di inviare Sit. probe_g1_sit_v2.py e person_follow_v20.py rendono
opzionale la lettura FSM quando il metodo manca. Nessun aggiornamento SDK richiesto.
Se il metodo esiste ma restituisce errore, la richiesta non viene inviata.
Senza getter si registra esplicitamente l'assenza di telemetria; il ritorno
None di Sit non conferma successo. Nessun retry automatico.

Con follower e bridge chiusi, sedia e robot già predisposti:

```bash
python3 probe_g1_sit_v2.py eth0 --execute
```

Senza --execute si stampa soltanto il codice SDK installato. La prova reale
invia una sola richiesta e non modifica la postura alla fine.

Per la voce usare person_follow_v20.py eth0 --enable-sit con server_5_with_follow.py
e bridge_v6.py o bridge_v6parlato.py. DRY_RUN=True iniziale. Restano il blocco
POSTURE_LOCK e tutte le limitazioni della v19: dopo Sit, fermo/Ctrl+C non
annullano la manovra interna. Gestirla con telecomando/procedura verificata;
nessun riavvio del follower finché il robot non è tornato in postura operativa.

Quattro test simulati verificano SDK con/senza getter, errore di lettura e
assenza di --execute. Compilazione verificata; nessuna esecuzione sul robot.
