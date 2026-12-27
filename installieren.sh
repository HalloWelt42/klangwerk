#!/bin/sh
# Klangwerk installieren oder aktualisieren: Umgebung mit den erprobten Paketständen, dann je Dienst eine Datei im
# Maschinenraum (~/Maschinenraum/dienste/klangwerk-<dienst>.toml), sofern es den Maschinenraum gibt und die Datei
# noch nicht existiert. Gestartet wird nichts; das geschieht im Maschinenraum oder über die Leitstelle.
set -eu

HIER="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"
DIENSTE="${MASCHINENRAUM_ORDNER:-$HOME/Maschinenraum}/dienste"

"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || { echo "Python 3.11 oder neuer nötig" >&2; exit 1; }
[ -d "$HIER/.venv" ] || "$PYTHON" -m venv "$HIER/.venv"
"$HIER/.venv/bin/pip" install --quiet --upgrade pip
"$HIER/.venv/bin/pip" install --quiet -c "$HIER/einschraenkungen.txt" -e "$HIER[mlx,torch,ton]"
echo "Umgebung bereit: $HIER/.venv"
# Hören mit MOSS über MLX braucht mlx-audio ab 0.6, die übrigen Dienste bleiben bei 0.4: eigene Umgebung
[ -d "$HIER/.venv-moss" ] || "$PYTHON" -m venv "$HIER/.venv-moss"
"$HIER/.venv-moss/bin/pip" install --quiet --upgrade pip
"$HIER/.venv-moss/bin/pip" install --quiet -c "$HIER/einschraenkungen-moss.txt" -e "$HIER[moss,test]"
echo "Umgebung bereit: $HIER/.venv-moss"
# Stimme entfernen verlangt ein bestimmtes mlx: eigene Umgebung
[ -d "$HIER/.venv-stimme" ] || "$PYTHON" -m venv "$HIER/.venv-stimme"
"$HIER/.venv-stimme/bin/pip" install --quiet --upgrade pip
"$HIER/.venv-stimme/bin/pip" install --quiet -c "$HIER/einschraenkungen-stimme.txt" -e "$HIER[stimme]"
echo "Umgebung bereit: $HIER/.venv-stimme"

# Als Name trägt jede Datei den echten Modellnamen (der Tondienst ohne Modell seine Aufgabe); die Aufgabe
# (Spracherkennung, Sprachausgabe ...) zeigt der Maschinenraum aus der Fähigkeit dahinter, sie gehört nicht in den Namen.
# Varianten: [modul] Python-Modul des Dienstes (Vorgabe die Kennung), [umgebung] eine weitere Zeile unter [umgebung],
# [venv] Umgebung (Vorgabe .venv)
dienstdatei() {   # kennung name beschreibung port faehigkeiten (mit Leerzeichen getrennt) speicher_gb [startzeit_s] [plaetze] [instanzen] [modul] [umgebung] [venv]
  datei="$DIENSTE/klangwerk-$1.toml"
  if [ -f "$datei" ]; then echo "bleibt: $datei"; return; fi
  faehigkeiten=$(printf '"%s", ' $5)
  cat > "$datei" <<EOF
# Klangwerk: $2. Je Prozess genau ein Modell (der Tondienst ohne); es lädt beim Start, laufen heißt bereit.
name = "$2"
beschreibung = "$3"
ordner = "$HIER"
befehl = ["${12:-.venv}/bin/python", "-m", "klangwerk", "${10:-$1}", "--port", "\$MASCHINENRAUM_PORT"]
modellpruefung = ["${12:-.venv}/bin/python", "-m", "klangwerk", "${10:-$1}", "--pruefen"]
port = $4
pruefadresse = "http://127.0.0.1:$4/gesundheit"
faehigkeiten = [${faehigkeiten%, }]
speicher_gb = $6
startzeit_s = ${7:-300}
anhaltezeit_s = 30
plaetze = ${8:-1}
instanzen = ${9:-1}

[umgebung]
HF_HUB_OFFLINE = "1"
${11:-}
EOF
  echo "eingetragen: $datei"
}

# Der ffmpeg-Dienst (MR-19) läuft dauerhaft und hat kein Modell: ohne Modellprüfung und ohne HF_HUB_OFFLINE, die Leitstelle
# hält ihn nicht an. Je Mac 4 Läufe zugleich, eine App höchstens 2 davon (Nutzer 20.12.2026); braucht Maschinenraum ab 0.30.
ffmpeg_dienstdatei() {
  datei="$DIENSTE/klangwerk-ffmpeg.toml"
  if [ -f "$datei" ]; then echo "bleibt: $datei"; return; fi
  cat > "$datei" <<EOF
# Klangwerk: ffmpeg für die Apps (MR-19). Ohne Modell; die App nennt ihre Argumente, der Dienst reicht sie durch.
name = "ffmpeg"
beschreibung = "Jede ffmpeg-Arbeit der Apps auf dem Mac: umwandeln, schneiden, Standbilder, Ton herauslösen, messen; die Argumente der App gehen unverändert durch"
ordner = "$HIER"
befehl = [".venv/bin/python", "-m", "klangwerk", "ffmpeg", "--port", "\$MASCHINENRAUM_PORT"]
port = 8798
pruefadresse = "http://127.0.0.1:8798/gesundheit"
faehigkeiten = ["medien"]
# der Dienst selbst ist klein, jeder Lauf ein eigener ffmpeg-Prozess (H.264 in 1080p: einige hundert MB)
speicher_gb = 2
startzeit_s = 30
anhaltezeit_s = 30
plaetze = 4
plaetze_je_anwendung = 2
leitstelle_anhalten = false
EOF
  echo "eingetragen: $datei"
}

if [ -d "$DIENSTE" ]; then
  dienstdatei sprechen "Qwen3-TTS 1.7B CustomVoice" "Sprachsynthese mit Qwen3-TTS CustomVoice (9 Stimmen)" 8781 stimme 3
  dienstdatei klonen "Qwen3-TTS 1.7B Base" "Stimme aus einer Referenz klonen, Qwen3-TTS Base" 8782 stimme_klonen 6
  # Für laufenden Ton (HELF-552): bf16 rechnet auf dem M4 Max etwas langsamer, als gesprochen wird, die Wiedergabe stockte;
  # in 8 Bit bleibt Spielraum
  dienstdatei klonen-8bit "Qwen3-TTS 1.7B Base (8 Bit)" "Stimme aus einer Referenz klonen, schnell genug für laufenden Ton" 8804 stimme_klonen 8 300 1 1 \
    klonen 'KLANGWERK_MODELL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"'
  dienstdatei hoeren "Whisper Large V3" "Spracherkennung mit Whisper Large V3" 8783 hoeren 6.5 300 1 2   # gemessen bis 6,13 GB je Instanz (HELF-149)
  "$HIER/.venv/bin/python" -m klangwerk.selbstauskunft hoeren "$DIENSTE/klangwerk-hoeren.toml"   # Sprachen des Modells
  # Varianten des Hörens: weitere Dienste mit eigenem Modell, für die Apps je Auftrag wählbar
  # gemessen bis 4,75 GB (HELF-149)
  dienstdatei hoeren-8bit "Whisper Large V3 (8 Bit)" "Spracherkennung mit Whisper Large V3 in 8 Bit" 8788 hoeren 5.5 300 1 1 \
    hoeren 'KLANGWERK_MODELL = "mlx-community/whisper-large-v3-mlx-8bit"'
  "$HIER/.venv/bin/python" -m klangwerk.selbstauskunft hoeren "$DIENSTE/klangwerk-hoeren-8bit.toml"
  dienstdatei hoeren-turbo "Whisper Large V3 Turbo" "Spracherkennung mit Whisper Large V3 Turbo (schneller, kleinerer Dekodierer)" 8789 hoeren 3 300 1 1 \
    hoeren 'KLANGWERK_MODELL = "mlx-community/whisper-large-v3-turbo"'
  "$HIER/.venv/bin/python" -m klangwerk.selbstauskunft hoeren "$DIENSTE/klangwerk-hoeren-turbo.toml"
  # Sprachen nennt die Herkunft nicht einzeln (über 50); ohne Liste prüft die App nur die Form. Er trennt auch Sprecher
  # (wie der Dienst trennen), so lassen sich seine Sprecher zum Text eines anderen Hördienstes nehmen
  dienstdatei hoeren-moss "MOSS-Transcribe-Diarize 0.9B" "Spracherkennung mit Sprechertrennung und Zeitmarken (MOSS-Transcribe-Diarize 0.9B über MLX, in Abschnitten an Sprechpausen)" 8787 "hoeren sprecher_trennen" 5 300 1 1 \
    hoeren-moss 'KLANGWERK_ABSCHNITT_S = "30"
KLANGWERK_ABSCHNITT_HOECHSTENS_S = "240"' .venv-moss
  dienstdatei sprecher "ECAPA-TDNN" "Stimmabdruck je Abschnitt (ECAPA), auf dem Prozessor" 8784 sprecher_erkennen 1
  # Sprechertrennung braucht KLANGWERK_HF_TOKEN unter [umgebung] ihrer Dienstdatei
  dienstdatei trennen "pyannote speaker-diarization 3.1" "Wer spricht wann: trennt die Sprecher einer Aufnahme nach Zeit (pyannote)" 8785 sprecher_trennen 2
  # Das Modell liegt als Datei in ~/Maschinenraum/modelle/stimme-entfernen; gemessen 28.12.2026: 65 Minuten Ton 11 GB
  dienstdatei stimme-entfernen "BS-RoFormer" "Zerlegt eine Aufnahme in Stimme und Rest (Musik, Geräusche)" 8805 stimme_entfernen 12 120 1 1 \
    stimme-entfernen "" .venv-stimme
  dienstdatei ton "Tonbearbeitung" "Tonarbeit der Apps ohne Modell: wandeln, messen, blenden, legen, mischen (ffmpeg)" 8786 ton 1 30 4
  ffmpeg_dienstdatei
else
  echo "Kein Maschinenraum unter $DIENSTE; Dienste von Hand starten: $HIER/.venv/bin/klangwerk <dienst>"
fi
