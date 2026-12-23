"""Dienst klonen: Stimmklon mit Qwen3-TTS Base (bf16) aus Referenzaudio und Referenztext.

Das Modell hält keinen Zustand je Stimme; die Referenz geht bei jedem Aufruf mit. Schnittstelle wie beim bisherigen
Sprachdienst (`POST /tts/clone`, Formular mit Datei `ref_audio`; `GET /tts/audio/<datei>`). Laufender Ton mit demselben
Formular: `POST /tts/clone/strom`, dann `GET /tts/strom/<kennung>` (siehe `strom`).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi import Depends, File, Form, HTTPException, UploadFile

from .ausgabe import Audioergebnis, abholen_anbieten, ablegen
from .unterbau import Einstellungen, Rechner, anwendung, datei_annehmen, wegraeumen
from .laenge import hoechstens_token
from .strom import Stromangebot, Stromausgabe
from .synthese import mit_tempo, modell_audio, modell_strom

log = logging.getLogger("klangwerk.klonen")
PORT = 8782
VORGABE = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
VERSUCHE = 3
LEERE_REFERENZ = "Leere Referenz-Audio-Datei"


class Motor:
    def __init__(self, modell: str) -> None:
        self.modell = modell
        self.m: Any = None

    def laden(self) -> Any:
        from mlx_audio.tts.utils import load_model
        self.m = load_model(self.modell)
        return self.m

    @property
    def sample_rate(self) -> int:
        return int(self.m.sample_rate)

    def erzeugen(self, **kwargs: Any) -> np.ndarray | None:
        return modell_audio(self.m, **kwargs)

    def strom(self, stueck_s: float, **kwargs: Any) -> Iterator[np.ndarray]:
        return modell_strom(self.m, stueck_s, **kwargs)


@dataclass(frozen=True)
class Klonauftrag:
    text: str
    ref_audio: UploadFile
    ref_text: str | None              # None: nur der Stimmabdruck
    language: str
    speed: float


async def klonauftrag(text: str = Form(...), ref_audio: UploadFile = File(...), ref_text: str = Form(""),
                      language: str = Form("german"), speed: float = Form(1.0), modus: str = Form("auto")) -> Klonauftrag:
    """`modus`: "icl" klont mit Referenztext (übernimmt Klang, Sprache und Sprechweise der Probe), "abdruck" nur mit
    dem Stimmabdruck der Probe (Klang ohne Akzent der Probensprache), "auto" mit Text ICL, ohne Abdruck. Ein leerer
    Text darf nie ICL auslösen: das Modell klont dann mit einem falschen Prompt."""
    text = (text or "").strip()
    if not text:
        raise HTTPException(400, "Text darf nicht leer sein")
    if modus not in ("auto", "icl", "abdruck"):
        raise HTTPException(400, "Modus ist auto, icl oder abdruck")
    mit_text = (ref_text or "").strip()
    if modus == "icl" and not mit_text:
        raise HTTPException(400, "Für icl braucht es den Referenztext")
    if not 0.1 <= speed <= 4.0:
        raise HTTPException(400, "Speed muss zwischen 0.1 und 4.0 liegen")
    return Klonauftrag(text, ref_audio, mit_text if modus != "abdruck" and mit_text else None, language, speed)


def hauptmodell(e: Einstellungen) -> str:
    """Das Modell dieses Dienstes: KLANGWERK_MODELL der Dienstdatei, sonst die Vorgabe."""
    return e.modell or VORGABE


def modelle(e: Einstellungen) -> list[str]:
    """Die Repos, die der Dienst lädt (Modellprüfung ohne Laden, MR-11)."""
    return [hauptmodell(e)]


def erstellen(einstellungen: Einstellungen | None = None, motor: Motor | None = None):
    e = einstellungen or Einstellungen()
    modell = hauptmodell(e)
    motor = motor or Motor(modell)
    rechner = Rechner("klonen", modell, e)
    app = anwendung("klonen", rechner, motor.laden, "Stimmklon")
    abholen_anbieten(app, e.ergebnisse)
    laufend = Stromausgabe(rechner, motor)
    laufend.anbieten(app)

    @app.post("/tts/clone")
    async def klonen(a: Klonauftrag = Depends(klonauftrag)) -> Audioergebnis:
        referenz = await datei_annehmen(a.ref_audio, e, LEERE_REFERENZ)
        try:
            audio = None
            for versuch in range(VERSUCHE):
                audio = await rechner.rechnen(motor.erzeugen, text=a.text, ref_audio=str(referenz), ref_text=a.ref_text,
                                              language=a.language, speed=a.speed, max_tokens=hoechstens_token(a.text))
                if audio is not None:
                    break
                log.warning("Klon-Versuch %d: kein Audio, wiederhole", versuch + 1)
            if audio is None:
                raise HTTPException(500, "Kein Audio erzeugt")
            # Ein kurzer Sprechbeginn mit Pause kann ein gewolltes Wort sein. Keine Inhaltskorrektur nach Lautstärke.
            audio = await mit_tempo(audio, motor.sample_rate, a.speed)
            return ablegen(audio, motor.sample_rate, e.ergebnisse, "clone", language=a.language)
        finally:
            wegraeumen(referenz)

    @app.post("/tts/clone/strom")
    async def klonen_laufend(a: Klonauftrag = Depends(klonauftrag)) -> Stromangebot:
        referenz = await datei_annehmen(a.ref_audio, e, LEERE_REFERENZ)
        return laufend.annehmen(speed=a.speed, aufraeumen=lambda: wegraeumen(referenz), text=a.text, ref_audio=str(referenz),
                                ref_text=a.ref_text, language=a.language, max_tokens=hoechstens_token(a.text))

    return app
