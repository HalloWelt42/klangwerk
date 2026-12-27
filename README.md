# Klangwerk

Sprachdienste, je Modell ein eigener Prozess: Sprechen, Stimmklon, Hören, Sprechermerkmal und Sprechertrennung.
Jeder Dienst lädt beim Start genau sein Modell; laufen heißt geladen, anhalten heißt der Speicher ist wieder frei.
So lässt sich jeder einzeln schalten und messen, statt dass ein Sammelprozess alle Modelle auf einmal hält.

## Zusammenspiel

Das Klangwerk gehört zu [Leitstelle](https://github.com/HalloWelt42/leitstelle),
[Maschinenraum](https://github.com/HalloWelt42/maschinenraum) und [Stellwerk](https://github.com/HalloWelt42/stellwerk).
Der Maschinenraum des Rechners startet, hält an und misst die Dienste; die Leitstelle vermittelt die Anfragen der
Anwendungen an sie und plant ihren Speicher ein. Die Dienste lauschen nur auf ihrem Rechner (`127.0.0.1`);
Anwendungen erreichen sie über die Leitstelle. Die Anwendungen selbst, etwa eine Sprachwerkstatt, sind Webapps im
Stellwerk und halten keine eigenen Modelle.

```
Webapps (Stellwerk)  ->  Leitstelle  ->  Maschinenraum  ->  Klangwerk sprechen, klonen, hoeren (und Varianten), sprecher, trennen, ton, ffmpeg
```

## Die Dienste

| Dienst | Port | Fähigkeit | Modell (Vorgabe) | Rechnet auf |
|---|---|---|---|---|
| `sprechen` | 8781 | stimme | Qwen3-TTS 1.7B CustomVoice 8-bit | Grafik (MLX) |
| `klonen` | 8782 | stimme_klonen | Qwen3-TTS 1.7B Base bf16 | Grafik (MLX) |
| `klonen-8bit` | 8804 | stimme_klonen | Qwen3-TTS 1.7B Base in 8 Bit (Dienst `klonen` mit `KLANGWERK_MODELL`), schnell genug für laufenden Ton | Grafik (MLX) |
| `hoeren` | 8783 | hoeren | Whisper Large V3, Silero für Sprachpausen | Grafik (MLX) |
| `hoeren-8bit` | 8788 | hoeren | Whisper Large V3 in 8 Bit (Dienst `hoeren` mit `KLANGWERK_MODELL`) | Grafik (MLX) |
| `hoeren-turbo` | 8789 | hoeren | Whisper Large V3 Turbo (Dienst `hoeren` mit `KLANGWERK_MODELL`) | Grafik (MLX) |
| `hoeren-moss` | 8787 | hoeren, sprecher_trennen | MOSS-Transcribe-Diarize 0.9B in bfloat16: Text, Zeitmarken und Sprecher, in Abschnitten an Sprechpausen, eigene Umgebung `.venv-moss` | Grafik (MLX) |
| `sprecher` | 8784 | sprecher_erkennen | ECAPA-TDNN (SpeechBrain) | Prozessor |
| `trennen` | 8785 | sprecher_trennen | pyannote speaker-diarization 3.1 | Grafik (torch) |
| `stimme-entfernen` | 8805 | stimme_entfernen | BS-RoFormer (ep_317): zerlegt eine Aufnahme in Stimme und Rest (Musik, Geräusche), 44,1 kHz Stereo, eigene Umgebung `.venv-stimme` | Grafik (MLX) |
| `ton` | 8786 | ton | ohne Modell: ffmpeg und numpy (Rechnung und Routen aus `appkern.ton`) | Prozessor |
| `ffmpeg` | 8798 | medien | ohne Modell: ffmpeg mit den Argumenten der App, unverändert durchgereicht | Prozessor und Videoeinheit |
| `musik` | 8792 | musik | MiniMax-Music3 in MLX (mxfp8 von mlx-community; bf16 als Dienst `musik-bf16` auf 8793 mit `KLANGWERK_MODELL`): Lied aus Beschreibung und Liedtext, bis etwa 6 Minuten Stereo, eigene Umgebung `.venv-moss`; Prüfdienst (MUS-1), Dienstdatei vorerst von Hand | Grafik (MLX) |

Ein anderes Modell für denselben Zweck (etwa VoiceDesign statt CustomVoice) ist ein weiterer Dienst mit
`KLANGWERK_MODELL` in seiner Dienstdatei. Je Prozess bleibt es bei einem Modell.

Hören gibt es so in mehreren Fassungen: alle haben die Fähigkeit hoeren und dieselbe Schnittstelle, die App wählt je
Auftrag die Kennung des Dienstes (etwa `klangwerk-hoeren-moss`), die Leitstelle entscheidet nur, ob und wann er rechnet.
MOSS-Transcribe-Diarize läuft über MLX (mlx-audio ab 0.6) in einer eigenen Umgebung `.venv-moss` mit den Ständen aus
`einschraenkungen-moss.txt`, damit die übrigen Dienste bei mlx-audio 0.4 bleiben. Es hört nie eine ganze Aufnahme am
Stück, sondern Abschnitte bis `KLANGWERK_ABSCHNITT_S` (Vorgabe 30 s, Messreihe HELF-87), geschnitten nur in Sprechpausen (Modul
`abschnitte`, dasselbe wie für Whisper), mit dem letzten Beitrag des vorigen Abschnitts als Vorlauf; Sprecher werden
über den Vorlauf und den Stimmabdruck (ECAPA) über die Abschnitte geführt. Jeder MLX-Dienst rechnet unter der Grenze des
Maschinenraums (`MASCHINENRAUM_SPEICHER_GRENZE_GB` mal `KLANGWERK_SPEICHER_GRENZE_ANTEIL`, Vorgabe 0,9).

Innerhalb eines Dienstes rechnet immer nur ein Auftrag zugleich. Mehrere Dienste laufen gleichzeitig: gemessen liefen
Synthese und Erkennung als getrennte Prozesse je 30 und 40 Durchläufe parallel ohne Fehler, jeder etwa ein Drittel
langsamer als allein. Der Zwischenspeicher für Grafikpuffer ist begrenzt (`KLANGWERK_MLX_ZWISCHENSPEICHER_GB`, Vorgabe
2) und wird nach jeder Rechnung geleert. Feste Zeitgrenzen für Arbeit gibt es nicht.

## Schnittstellen

Jeder Dienst: `GET /gesundheit` (200, sobald das Modell bereit ist, sonst 503 mit `zustand` laedt, ohne_zugang oder
gestoert). Ein fehlendes Modell heißt gestoert, mit dem Grund in `meldung`; ohne_zugang bleibt dem fehlenden Zugang zu
gesperrten Modellen.

Modellprüfung ohne Laden und ohne Netz: `klangwerk <dienst> --pruefen` endet mit 0, wenn alle Modelle des Dienstes im
Zwischenspeicher liegen (bei der Sprechertrennung samt den Teilmodellen ihrer Pipeline, beim Hören mit MOSS samt
Stimmabdruck), sonst mit 1. Die letzte Zeile nennt den Grund, auch Links ins Leere (Hauptlager nicht eingehängt). Der
Maschinenraum ruft das über das Feld `modellpruefung` der Dienstdatei.

| Dienst | Aufrufe |
|---|---|
| sprechen | `POST /v1/audio/speech` (übliches Format, Antwort WAV); `POST /tts` (JSON, Datei unter `GET /tts/audio/<datei>`); `GET /tts/voices`; laufend `POST /tts/strom` (wie `/tts`), dann `GET /tts/strom/<kennung>` |
| klonen | `POST /tts/clone` (Formular: `text`, `ref_audio`, `ref_text`, `language`, `speed`); `GET /tts/audio/<datei>`; laufend `POST /tts/clone/strom` (dasselbe Formular), dann `GET /tts/strom/<kennung>` |
| hoeren | `POST /v1/audio/transcriptions` (`json`, `text`, `verbose_json`); `POST /stt` (Segmente mit Wortzeiten); `POST /stt/stream` (Ereignisstrom je Segment); alle nehmen einen Hinweis `prompt` (bis 1000 Zeichen, etwa ein Satz in sauberer Schreibweise und Fachwörter), den jedes Fenster von höchstens 28 s an Sprachpausen bekommt, ohne Bezug auf den vorigen Text; Sprache ohne Text hört der Dienst noch einmal für sich, `nachgehoert` nennt, was dazukam, `luecken`, was danach noch fehlt (Zeiten in Sekunden) |
| hoeren-moss | wie trennen `POST /speaker/diarize` (Sprecherzeiten `turns`, mit `num_speakers` werden die ähnlichsten Stimmen zusammengelegt), so nimmt eine App die Sprecher von MOSS zum Text eines anderen Hördienstes; wie hoeren `POST /stt` und `POST /v1/audio/transcriptions`, ohne Strom; jedes Segment nennt `speaker` (S01, S02, ...), `speakers` zählt sie auf, `words` bleibt leer (nur Beitragszeiten), `speaker_sicher` sagt, ob die Zuordnung über Abschnitte sicher ist; `abschnitte` nennt Plan und Messwerte je Abschnitt, `warnungen` Notschnitte und Formatfehler; der Hinweis `prompt` geht als Hotwords hinter die Anweisung des Modells; `abschnitt_s` (15 bis 240) wählt die Obergrenze je Auftrag |
| sprecher | `POST /speaker/embed` (Datei und `segments` als JSON-Liste von start, end; Abdruck mit 192 Werten oder null unter 1 s) |
| trennen | `POST /speaker/diarize` (Datei, optional `num_speakers`, `hf_token`); Antwort `turns` mit start, end, speaker |
| stimme-entfernen | `POST /stimme/entfernen` (Datei); Antwort `stimme` und `rest` (Dateien unter `GET /tts/audio/<datei>`, zusammen wieder das Original), `stimme_db`, `rest_db` (null: nichts zu hören), `rechenzeit_s` |
| ton | `POST /ton/aufbereiten`, `/ton/blenden`, `/ton/legen`, `/ton/mischen` (Dateien und `auftrag` als JSON, Modelle in `appkern.ton`); erzeugte Dateien einmal abholen mit `GET /ton/ergebnis/<name>`. Alle Tonarbeit der Apps läuft hier, der Pi rechnet nicht |
| ffmpeg | `POST /ffmpeg/auftrag` (JSON: `eingaben` Name zu http(s)-Adresse, `ausgaben` Name zu Endung, `argumente` alles hinter ffmpeg mit `{name}`, optional `dauer_s`); Antwort ein Strom aus JSON-Zeilen `start`, `fortschritt` (Zeit, Anteil, Tempo, Restzeit), `fertig` (Ausgaben, Protokoll) oder `fehler`; Ergebnis mit `GET /ffmpeg/ergebnis/<auftrag>/<datei>` (mit Range), danach `DELETE /ffmpeg/ergebnis/<auftrag>`; Pfade außerhalb des Arbeitsordners abgelehnt |
| musik | `POST /musik` (JSON: `beschreibung`, `liedtext` mit Abschnittsmarken, `dauer_s` bis 300, `schritte` 4 bis 30, `startwert`), Antwort wie `/tts` mit `rechenzeit_s`; Datei unter `GET /tts/audio/<datei>`; `GET /musik/steckbrief` (Höchstdauer, Schritte, Referenzaudio, Lizenzhinweis); rechnet etwa 19- bis 21-mal so lang wie das Lied (M4 Max, mxfp8) |

Die Aufrufe `/tts`, `/tts/clone`, `/stt`, `/stt/stream` und `/speaker/*` entsprechen einem älteren Sammeldienst, damit
Anwendungen ohne Umbau umziehen können. Übernommen sind auch seine Nachbesserungen: Wiederholung bei leerer Ausgabe,
Entfernen eines kurzen Artefakts am Satzanfang beim Klonen, Schutz vor Halluzinationen und Abschnitte von 6 bis 15 s
mit Wortzeiten beim Hören.

## Installieren

Python 3.11 oder neuer, ffmpeg; die Modelle laden beim ersten Start aus dem Netz oder aus dem Zwischenspeicher.

```bash
./installieren.sh
```

Das Skript legt `.venv` mit den erprobten Paketständen aus `einschraenkungen.txt` an und trägt, wenn es einen
Maschinenraum gibt, je Dienst eine Datei unter `~/Maschinenraum/dienste/` ein (vorhandene bleiben). Die
Sprechertrennung braucht einen Zugang zu den gesperrten pyannote-Modellen: `KLANGWERK_HF_TOKEN` unter `[umgebung]` in
ihrer Dienstdatei oder die Anmeldung von huggingface_hub auf dem Rechner. Von Hand:

```bash
.venv/bin/klangwerk sprechen
```

## Laufender Ton

Sprechen und Stimmklon geben den Ton auf Wunsch schon heraus, während das Modell rechnet. Der erste Aufruf nimmt den
Auftrag an und nennt seine Kennung, der zweite (`GET /tts/strom/<kennung>`) rechnet und liefert dabei eine WAV (16 Bit, mono) mit
offener Länge. Der Auftrag gilt einmal und verfällt nach einer Minute; wer die Verbindung schließt, beendet die Rechnung.
Stille am Anfang fällt weg. Das Tempo setzt erst die Tonverarbeitung am fertigen Ton um, laufend geht deshalb nur 1.0.

Damit die Wiedergabe nicht stockt, muss der Dienst schneller rechnen, als gesprochen wird. Gemessen am 23.12.2026 auf dem M4
Max über die Leitstelle mit je fünf Sätzen, Stücke von 0,16 s, nach dem ersten Satz zum Warmlaufen:

| Modell | erster Ton | schneller als Sprechen | Speicher |
|---|---|---|---|
| Qwen3-TTS 1.7B Base bf16 | 0,35 bis 0,37 s | 0,90- bis 0,96-mal, reicht knapp nicht | bis 8,0 GB |
| Qwen3-TTS 1.7B Base 8 Bit | 0,28 bis 0,35 s | 1,6- bis 2,6-mal | bis 5,8 GB |

## Einstellungen

Je Dienst über Umgebungsvariablen (in der Dienstdatei des Maschinenraums unter `[umgebung]`):

| Variable | Vorgabe | Bedeutung |
|---|---|---|
| `KLANGWERK_MODELL` | je Dienst | Modell dieses Dienstes |
| `KLANGWERK_ADRESSE` | 127.0.0.1 | nur dieser Rechner |
| `KLANGWERK_MLX_ZWISCHENSPEICHER_GB` | 2 | Grenze für behaltene Grafikpuffer |
| `KLANGWERK_STUECK_S` | 0.16 | laufender Ton: so viel Ton je Stück |
| `KLANGWERK_HOCHLADEN_GB` | 2 | größte angenommene Audiodatei |
| `KLANGWERK_ERGEBNISSE` | Zwischenordner/klangwerk | Ablage erzeugter Audiodateien |
| `KLANGWERK_HF_TOKEN` | keiner | Zugang für die Sprechertrennung |

## Entwickeln

```bash
.venv/bin/python -m pytest
```

```bash
.venv/bin/python -m pytest -m echt
```

Der erste Aufruf prüft alle Dienste mit Schein-Modellen. Der zweite läuft mit den echten Modellen eine Kette: sprechen,
wiedererkennen, Stimme klonen, Stimmabdrücke vergleichen.

---

## Lizenz

**Nicht-kommerzielle Nutzung** - Siehe [LICENSE](LICENSE)

Erlaubt: Private Nutzung, Installation, persönliche Anpassungen, Teilen mit Quellenangabe

Verboten: Kommerzielle Nutzung, Verkauf, Einbindung in kommerzielle Produkte

---

## Unterstützen

Klangwerk ist ein privates Hobby-Projekt. Kein Tracking, keine Werbung, keine Kompromisse.

Wenn dir das Projekt gefällt, kannst du ihm einen Stern geben - oder direkt hier:

[![Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/HalloWelt42)

**Crypto:**

| Coin | Adresse |
|------|---------|
| BTC | `bc1qnd599khdkv3v3npmj9ufxzf6h4fzanny2acwqr` |
| DOGE | `DL7tuiYCqm3xQjMDXChdxeQxqUGMACn1ZV` |
| ETH | `0x8A28fc47bFFFA03C8f685fa0836E2dBe1CA14F27` |

Copyright (c) 2026 HalloWelt42
