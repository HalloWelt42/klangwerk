---
zweck: "Die Sprachdienste des Hauses, je Modell ein eigener Prozess: Sprechen, Stimmklon, Hören, Sprechermerkmal, Sprechertrennung, Stimme entfernen, die Tonarbeit der Apps und ffmpeg für die Apps."
geraet: [mac]
abhaengigkeiten: [maschinenraum]
daten:
  - "Mac: die Modelle in der Modellablage `~/Maschinenraum/modelle/huggingface` (Qwen3-TTS, Whisper Large V3, ECAPA, pyannote)"
  - "Mac: das Modell zum Entfernen der Stimme in `~/Maschinenraum/modelle/stimme-entfernen` (BS-RoFormer, 1,2 GB)"
  - "Mac: Dienstdateien `~/Maschinenraum/dienste/klangwerk-*.toml` (je Dienst eine)"
  - "Mac: erzeugte Audiodateien bis zum Abholen im Ordner für Zwischendateien des Systems (`klangwerk/`), Ergebnisse des ffmpeg-Dienstes darunter in `klangwerk/ffmpeg/` (höchstens eine Stunde)"
sicherung:
  - "nichts Eigenes zu sichern: der Code liegt im Repo, die Dienstdateien schreibt die Installation neu, die Modelle lassen sich neu laden; die Modellablage gehört zur Sicherung des Macs (siehe Grundlage Mac)"
schluessel_orte:
  - "Mac: `KLANGWERK_HF_TOKEN` unter `[umgebung]` in `~/Maschinenraum/dienste/klangwerk-trennen.toml` (Zugang für das gesperrte Modell der Sprechertrennung)"
einrichten: einrichten.sh
stand: f46b64d
---

# Klangwerk

## Zweck

Das Klangwerk ersetzt den früheren Sammelprozess für Sprache: jeder Dienst ist ein eigener Prozess mit genau einem
Modell, lädt es beim Start und gibt den Speicher beim Anhalten wieder frei. So schaltet und misst der
[[Maschinenraum]] jeden einzeln, und die [[Leitstelle]] vermittelt die Fähigkeiten an die Apps.

| Dienst | Fähigkeit | Modell |
|---|---|---|
| sprechen | stimme | Qwen3-TTS CustomVoice 8 Bit (neun Stimmen) |
| klonen | stimme_klonen | Qwen3-TTS Base bf16 |
| klonen-8bit | stimme_klonen | Qwen3-TTS Base in 8 Bit, Variante von Klonen für laufenden Ton: Er erklingt schon beim Rechnen (Gespräch mit dem [[Assistent]]en); bf16 ist dafür zu langsam |
| hoeren | hoeren | Whisper Large V3 (MLX), dazu Silero für Sprechpausen; bis zwei Instanzen |
| hoeren-8bit | hoeren | Whisper Large V3 in 8 Bit (MLX), Variante von Hören |
| hoeren-turbo | hoeren | Whisper Large V3 Turbo (MLX), Variante von Hören |
| hoeren-moss | hoeren, sprecher_trennen | MOSS-Transcribe-Diarize 0.9B (MLX, bfloat16): Text mit Sprechern, in Abschnitten an Sprechpausen, eigene Umgebung `.venv-moss`; trennt auch Sprecher wie `trennen` |
| sprecher | sprecher_erkennen | ECAPA, auf dem Prozessor |
| trennen | sprecher_trennen | pyannote 3.1 (braucht einen Zugang) |
| stimme-entfernen | stimme_entfernen | BS-RoFormer (MLX), zerlegt eine Aufnahme in Stimme und Rest; eigene Umgebung `.venv-stimme` |
| ton | ton | ohne Modell: ffmpeg, die Tonarbeit der Apps (wandeln, messen, blenden, legen, mischen) |
| ffmpeg | medien | ohne Modell: jede ffmpeg-Arbeit der Apps; die App nennt ihre Argumente, der Dienst reicht sie unverändert durch (siehe unten) |
| musik | musik | MiniMax-Music3 (MLX, mxfp8; bf16 als `musik-bf16`), Lied aus Beschreibung und Liedtext; Prüfdienst, Dienstdatei vorerst von Hand (siehe unten) |

Sichtbar heißen die Dienste nach ihrem Modell: der `name` der Dienstdatei ist der echte Modellname, etwa "Whisper Large
V3", "Qwen3-TTS 1.7B Base", "ECAPA-TDNN" oder "pyannote speaker-diarization 3.1"; der Tondienst ohne Modell heißt nach
seiner Aufgabe "Tonbearbeitung". Maschinenraum, Leitstelle und die Apps setzen die Aufgabe aus der Fähigkeit klein
dahinter ("Whisper Large V3 · Spracherkennung"). Kennungen wie `klangwerk-hoeren` bleiben, gespeicherte Auswahlen der
Apps gelten also weiter.

Die Ports stehen unten im Block "Auf einen Blick" (aus den Dienstdateien). Ohne Klangwerk kann die
[[Vertonung]] weder sprechen noch hören, und die Apps können keinen Ton bearbeiten.

### ffmpeg für die Apps

Der Dienst `ffmpeg` rechnet für die Apps auf dem Mac, was sonst ffmpeg auf dem Pi täte: Videos neu kodieren, Ton
herauslösen, Standbilder, Messfilter. Er schreibt nichts vor. Die App schickt ihre ffmpeg-Argumente, der Dienst setzt
nur Eingaben und Ausgaben ein. So läuft jede Option, die das ffmpeg des Macs kann, auch künftige.

- Auftrag: `POST /ffmpeg/auftrag` mit `eingaben` (Name zu https-Adresse; ffmpeg liest selbst und nur, was es braucht),
  `ausgaben` (Name zu Endung), `argumente` mit `{name}` als Platzhalter und optional `dauer_s`.
- Antwort: ein Strom aus JSON-Zeilen. Zuerst `start`, dann laufend `fortschritt` mit Zeit, Anteil, Tempo und Restzeit,
  am Ende `fertig` mit den Ausgaben und dem Protokoll von ffmpeg oder `fehler`. Trennt die App die Verbindung, endet ffmpeg.
- Ergebnis: `GET /ffmpeg/ergebnis/<auftrag>/<datei>` bei derselben Instanz, danach `DELETE /ffmpeg/ergebnis/<auftrag>`.
  Was niemand abholt, verfällt nach einer Stunde.
- Pfade außerhalb des Arbeitsordners lehnt der Dienst ab: absolute Pfade, `..`, `~` und Adressen in den Argumenten.

Je Mac laufen bis zu 4 Aufträge zugleich, eine App bekommt davon höchstens 2 (`plaetze`, `plaetze_je_anwendung` in der
Dienstdatei). Die Leitstelle schickt die Arbeit zuerst an den Mac mit 128 GB, dann an mac32. Die Apps fragen vor jeder
Umwandlung die Leitstelle, ob ffmpeg bereit ist, und rechnen sonst mit ihrem eigenen ffmpeg.

## Was sie braucht

- Mac nach [[Grundlage Mac]]: Python ab 3.11, ffmpeg (Homebrew), die Modellablage.
- [[Maschinenraum]]: die Installation trägt die Dienste in `~/Maschinenraum/dienste/` ein; gestartet werden sie dort
  oder über die Leitstelle, nie von der Installation selbst.
- Die Pakete kommen mit festen Ständen aus `einschraenkungen.txt` (MLX, torch, der Appkern für die Tonarbeit).
- Für die Sprechertrennung ein Zugang bei Hugging Face mit freigeschaltetem pyannote-Modell.

## Neu einrichten

Zwei Wege. Aus der Sicherung: die Modellablage zurückspielen (siehe [[Grundlage Mac]]) und die Dienstdateien mit dem
Ordner `~/Maschinenraum`; dann laufen die Dienste nach der Installation sofort. Frisch: die Installation schreibt die
Dienstdateien neu, die Modelle werden einmal geladen, und die Sprechertrennung bekommt ihren Zugang neu.

### 1. Klon und Installation

```
git clone {{repo}} {{ordner}}
cd {{ordner}} && ./einrichten.sh
```

`./einrichten.sh` ruft `./installieren.sh`: `.venv` im Klon mit den Ständen aus `einschraenkungen.txt` und `.venv-moss`
für Hören mit MOSS über MLX (mlx-audio ab 0.6, Stände aus `einschraenkungen-moss.txt`), `.venv-stimme` für das
Entfernen der Stimme (Stände aus `einschraenkungen-stimme.txt`), dann je Dienst
eine Datei `~/Maschinenraum/dienste/klangwerk-<dienst>.toml`, aber nur, wenn es sie noch nicht gibt (Änderungen von
Hand bleiben). In die Datei von Hören kommen dazu die Sprachen des Modells (`sprachen`, aus seinem Tokenizer), die
über die Leitstelle als Steckbrief an die Apps gehen. Die Datei von Hören mit MOSS nennt die Abschnittslänge
(`KLANGWERK_ABSCHNITT_S`); die sichere Höchstlänge je Auftrag steht nach der Messreihe als
`KLANGWERK_ABSCHNITT_HOECHSTENS_S` darin; sie nennt die Fähigkeiten hoeren und sprecher_trennen. Eine vorhandene
Datei behält ihre Fähigkeiten; für die Sprechertrennung mit MOSS dort `faehigkeiten = ["hoeren", "sprecher_trennen"]`
setzen. Gestartet wird nichts.

Probe: `ls ~/Maschinenraum/dienste/klangwerk-*.toml | wc -l` meldet 12 (mit den beiden Prüfdiensten für Musik 14), und der Maschinenraum zeigt
sie unter Dienste.

Der Musikdienst ist noch ein Prüfdienst (MUS-1): seine Dateien `klangwerk-musik.toml` (mxfp8, Port 8792) und
`klangwerk-musik-bf16.toml` (bf16, Port 8793, `KLANGWERK_MODELL = "mlx-community/MiniMax-Music3-bf16"`) entstehen
von Hand mit `befehl = [".venv-moss/bin/python", "-m", "klangwerk", "musik", "--port", "$MASCHINENRAUM_PORT"]`,
`faehigkeiten = ["musik"]` und `speicher_grenze_gb = 96`; das Einrichtungsskript legt sie erst nach der Hörprobe an.

### 2. Modelle laden

Aus der Sicherung liegen sie in der Modellablage. Frisch einmal je Modelldienst ohne die Sperre fürs Netz starten, so
dass er sein Modell in die Modellablage lädt, und wieder beenden, etwa
`HF_HUB_CACHE=~/Maschinenraum/modelle/huggingface .venv/bin/python -m klangwerk sprechen --port 18781` (Hören mit MOSS
mit `.venv-moss/bin/python -m klangwerk hoeren-moss`, die Varianten in 8 Bit und Turbo mit dem `KLANGWERK_MODELL` aus ihrer
Dienstdatei); die Dienstdateien setzen danach `HF_HUB_OFFLINE=1`. Für `trennen` vorher den Zugang als `KLANGWERK_HF_TOKEN` unter `[umgebung]` in seine
Dienstdatei schreiben. Das Modell zum Entfernen der Stimme lädt nie von selbst: seine Datei
`model_bs_roformer_ep_317_sdr_12.9755.ckpt` (samt `.yaml`) liegt in `~/Maschinenraum/modelle/stimme-entfernen`.

Probe: der Dienst meldet auf `/gesundheit` den Zustand `bereit` (beim Laden 503 mit `laedt`, ohne Zugang `ohne_zugang`).
Ohne zu starten: `.venv/bin/python -m klangwerk <dienst> --pruefen` sagt `vorhanden` oder `fehlt` mit Grund; so prüft
auch der Maschinenraum (Feld `modellpruefung` der Dienstdatei, die Installation trägt es in neue Dateien ein).

### 3. Starten über den Maschinenraum

Im [[Maschinenraum]] die Dienste starten oder die [[Leitstelle]] sie nach Bedarf starten lassen.

Probe: `curl -s {{pruefadresse:klangwerk-ton}}` meldet `"zustand":"bereit"`, ebenso `/gesundheit` des ffmpeg-Dienstes (Dienstdatei `klangwerk-ffmpeg.toml`, dort als `modell` die Fassung von ffmpeg), ebenso die Prüfadressen der übrigen Dienste
nach dem Laden ihres Modells; die Leitstelle zeigt die Fähigkeiten unter Dienste.

## Sicherung und Rückspielen

Das Klangwerk hält keine eigenen Daten: der Code liegt im Repo, die Dienstdateien schreibt die Installation neu, und die
erzeugten Audiodateien leben nur bis zum Abholen. Was eine Neueinrichtung dauern lässt, sind die Modelle in der
Modellablage (mehrere Gigabyte); sie gehören zur Sicherung des Macs (siehe [[Grundlage Mac]]). Der Zugang der
Sprechertrennung steht nur in ihrer Dienstdatei und gehört mit `~/Maschinenraum` in dieselbe Sicherung.

## Wenn etwas klemmt

Die Reparatur der Sprachwahl, der vollständigen Ausgabe, des Tempos und kurzer Satzanfänge ist in
`docs/SPRACHAUSGABE.md` beschrieben (HELF-244 bis HELF-246). Die Sprachwahl gelangt jetzt ausdrücklich zum Modell;
das Tempo wird nach der Synthese bei gleicher Tonhöhe umgesetzt. Die Vertonung unterscheidet neue Ergebnisse über eine
eigene Synthesefassung, ohne frühere Audiofassungen zu löschen (HELF-247).

- Ein Dienst meldet `gestoert` mit "Modell fehlt" oder startet gar nicht: das Modell fehlt in der Modellablage, und die
  Dienstdatei sperrt das Netz (`HF_HUB_OFFLINE=1`); Schritt 2. Nennt der Grund Links ins Leere, ist es mit Links aufs
  Hauptlager ausgelagert und das Hauptlager nicht eingehängt.
- `trennen` meldet `ohne_zugang`: `KLANGWERK_HF_TOKEN` fehlt oder das Modell ist für den Zugang nicht freigeschaltet (ein
  fehlendes Modell heißt dort `gestoert`).
- Der Tondienst meldet nicht bereit: ffmpeg oder ffprobe fehlen im Suchpfad des Maschinenraums (Homebrew).
- In einer Abschrift fehlt Gesprochenes: der Hördienst (Whisper) vergleicht nach dem Erkennen die Sprachstellen mit den
  Wörtern und hört jede Strecke ohne Text noch einmal für sich (BT-91). Was er dabei nicht sicher hört, steht als
  `luecken` in der Antwort (Zeiten, kein Text), was dazukam, als `nachgehoert`; beides steht auch im Protokoll des
  Dienstes ("Nachgehört", "Sprache ohne Text").
- Speicher knapp: je Dienst ein Prozess mit seinem Modell (zusammen rund 16 GB); die Leitstelle hält Dienste an, die
  sie nicht braucht. Die Anmeldung je Dienst (`speicher_gb` in der Dienstdatei) folgt den gemessenen Arbeitsspitzen im
  Maschinenraum, Whisper Large V3 etwa 6,5 GB je Instanz, in 8 Bit 5,5 GB; liegt ein Dienst darüber, beendet ihn die Speicherwache bei
  knappem Rechner zuerst.
