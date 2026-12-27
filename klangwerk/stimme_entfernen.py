"""Dienst stimme-entfernen (TV-25): zerlegt eine Aufnahme in Stimme und Rest (Musik, Geräusche, Raum), mit
BS-RoFormer über MLX. Für Vertonungen, die nur die Sprache ersetzen und alles andere behalten.

POST /stimme/entfernen  Datei (jedes Format, das ffmpeg liest); Antwort `stimme` und `rest` wie /tts, dazu beide Pegel und
                        die Rechenzeit
GET /tts/audio/<name>   eine der beiden Dateien holen

Beide Spuren sind auf das Abtastwert genau so lang wie die gewandelte Aufnahme. Der Rest ist die Aufnahme minus Stimme:
zusammen ergeben sie wieder das Original, nichts geht verloren und nichts verschiebt sich.

Das Modell liegt als Datei im Ordner KLANGWERK_MODELL (nicht im Zwischenspeicher von Hugging Face); geladen wird nie aus
dem Netz."""

from __future__ import annotations

import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import File, HTTPException, UploadFile
from pydantic import BaseModel

from .ausgabe import Audioergebnis, abholen_anbieten, ablegen
from .unterbau import Einstellungen, Rechner, anwendung, datei_annehmen, wegraeumen

log = logging.getLogger("klangwerk.stimme_entfernen")
PORT = 8805
RATE = 44100
MODELLDATEI = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
VORGABE = str(Path.home() / "Maschinenraum/modelle/stimme-entfernen")


class Zerlegt(BaseModel):
    stimme: Audioergebnis
    rest: Audioergebnis
    stimme_db: float | None      # Pegel, solange gesprochen wird; None: keine Stimme
    rest_db: float | None        # Pegel der lauten Stellen des Rests; None: still
    rechenzeit_s: float


def stereo(quelle: Path, ziel: Path) -> np.ndarray:
    """Die Aufnahme als 44,1 kHz Stereo (das Modell kennt nur das), zugleich als Datei für das Modell."""
    lauf = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(quelle), "-vn", "-ar", str(RATE), "-ac", "2", "-c:a", "pcm_f32le", str(ziel)],
                          capture_output=True, text=True)
    if lauf.returncode != 0:
        raise ValueError(f"Aufnahme nicht lesbar: {lauf.stderr.strip()[-200:]}")
    ton, _ = sf.read(str(ziel), dtype="float32", always_2d=True)
    if not len(ton):
        raise ValueError("Aufnahme ohne Ton")
    return ton


def angleichen(ton: np.ndarray, laenge: int) -> np.ndarray:
    """Auf genau `laenge` Abtastwerte: am Ende kürzen oder mit Stille füllen."""
    return ton[:laenge] if len(ton) >= laenge else np.pad(ton, ((0, laenge - len(ton)), (0, 0)))


def pegel_db(ton: np.ndarray, *, schwelle_db: float | None = None, anteil: float | None = None) -> float | None:
    """Pegel aus Rahmen von 10 ms, Kanäle gemittelt: über alle Rahmen ab `schwelle_db` oder als Wert, unter dem `anteil` der
    Rahmen liegt (kurze Geräusche in sonst stiller Aufnahme zählen so mit)."""
    rahmen = RATE // 100
    n = len(ton) // rahmen
    if not n:
        return None
    rms = np.sqrt((ton[: n * rahmen].mean(axis=1).reshape(n, rahmen) ** 2).mean(axis=1))
    if schwelle_db is not None:
        rms = rms[rms > 10 ** (schwelle_db / 20)]
    if not rms.size:
        return None
    wert = float(np.quantile(rms, anteil)) if anteil is not None else float(np.sqrt((rms ** 2).mean()))
    return round(20 * float(np.log10(wert)), 1) if wert > 1e-6 else None


class Motor:
    def __init__(self, ordner: str) -> None:
        self.ordner = Path(ordner)
        self._m: Any = None
        self._ausgaben: tempfile.TemporaryDirectory[str] | None = None

    def laden(self) -> Any:
        if not (self.ordner / MODELLDATEI).is_file():
            raise RuntimeError(f"Modell fehlt: {self.ordner / MODELLDATEI}")
        from mlx_audio_separator import Separator
        self._ausgaben = tempfile.TemporaryDirectory(prefix="klangwerk-stimme-")
        # normalization_threshold 1.0: die Stimme behält ihren Pegel, sonst stimmte der Rest nicht
        self._m = Separator(log_level=logging.WARNING, model_file_dir=str(self.ordner), output_dir=self._ausgaben.name, output_format="WAV",
                            output_single_stem="Vocals", normalization_threshold=1.0)
        self._m.load_model(MODELLDATEI)
        return self._m

    def stimme(self, datei: Path) -> np.ndarray:
        ausgaben = Path(self._ausgaben.name)  # type: ignore[union-attr]
        erzeugt = [ausgaben / Path(p).name for p in self._m.separate(str(datei))]
        try:
            treffer = next((p for p in erzeugt if "(vocals)" in p.name.lower()), None)
            if treffer is None:
                raise RuntimeError("Das Modell lieferte keine Stimmspur")
            ton, rate = sf.read(str(treffer), dtype="float32", always_2d=True)
            if rate != RATE:
                raise RuntimeError(f"unerwartete Abtastrate {rate}")
            return ton
        finally:
            wegraeumen(*erzeugt)

    def zerlegen(self, quelle: Path) -> tuple[np.ndarray, np.ndarray]:
        with tempfile.TemporaryDirectory(prefix="klangwerk-stimme-") as ordner:
            datei = Path(ordner) / "aufnahme.wav"
            original = stereo(quelle, datei)
            stimme = angleichen(self.stimme(datei), len(original))
        return stimme, original - stimme


def modelle(e: Einstellungen) -> list[str]:
    """Kein Repo im Zwischenspeicher: die Datei prüft der Dienst beim Laden selbst."""
    return []


def erstellen(einstellungen: Einstellungen | None = None, motor: Motor | None = None):
    e = einstellungen or Einstellungen()
    motor = motor or Motor(e.modell or VORGABE)
    rechner = Rechner("stimme-entfernen", "BS-RoFormer ep_317", e)
    app = anwendung("stimme-entfernen", rechner, motor.laden, "Stimme entfernen")
    abholen_anbieten(app, e.ergebnisse)

    @app.post("/stimme/entfernen")
    async def entfernen(file: UploadFile = File(...)) -> Zerlegt:
        rechner.bereit_pruefen()
        pfad = await datei_annehmen(file, e)
        beginn = time.monotonic()
        try:
            stimme, rest = await rechner.rechnen(motor.zerlegen, pfad)
        except ValueError as f:
            raise HTTPException(422, str(f)) from f
        except RuntimeError as f:
            raise HTTPException(500, str(f)) from f
        finally:
            wegraeumen(pfad)
        rechenzeit = round(time.monotonic() - beginn, 1)
        log.info("%.1f s Ton in %.1f s zerlegt", len(stimme) / RATE, rechenzeit)
        return Zerlegt(stimme=ablegen(stimme, RATE, e.ergebnisse, "stimme"), rest=ablegen(rest, RATE, e.ergebnisse, "rest"),
                       stimme_db=pegel_db(stimme, schwelle_db=-45), rest_db=pegel_db(rest, anteil=0.95),
                       rechenzeit_s=rechenzeit)

    return app
