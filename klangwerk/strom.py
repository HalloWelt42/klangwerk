"""Laufender Ton: Die Sprachausgabe geht hinaus, während das Modell noch rechnet (Sprechen und Stimmklon teilen das).

Zwei Aufrufe, wie bei den fertigen Dateien: Der erste (`POST /tts/strom` oder `/tts/clone/strom`) nimmt den Auftrag an und
nennt seine Kennung, der zweite (`GET /tts/strom/<kennung>`) rechnet und liefert dabei. So liegt die ganze Rechnung in einem
Auftrag der Leitstelle, und wer die Verbindung schließt, beendet sie. Ein Auftrag gilt einmal und verfällt nach FRIST_S.

Geliefert wird eine WAV (16 Bit, mono), deren Länge im Kopf offen ist. Stille am Anfang fällt weg, sonst käme das erste Wort
später als nötig. Das Tempo ändert erst die Tonverarbeitung am fertigen Ton, laufend gibt es deshalb nur Tempo 1.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import struct
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .unterbau import Rechner

log = logging.getLogger("klangwerk.strom")
FRIST_S = 60.0
VERSUCHE = 3
STILLE = 10 ** (-45 / 20)          # leiser ist Stille
RAND_S = 0.04                      # so viel bleibt vor dem ersten Laut stehen
OFFEN = 0x7FFFFFFF                 # Länge im Kopf, solange das Ende nicht feststeht


class Strommotor(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def strom(self, stueck_s: float, **parameter: Any) -> Iterator[np.ndarray]:
        """Der Ton in Stücken von etwa `stueck_s` Sekunden, sobald sie gerechnet sind."""
        ...


class Stromangebot(BaseModel):
    """Antwort auf einen angenommenen Auftrag; der Ton kommt mit GET /tts/strom/<strom>."""

    strom: str
    sample_rate: int


@dataclass
class Auftrag:
    parameter: dict[str, Any]
    aufraeumen: Callable[[], None]
    verfall: asyncio.TimerHandle | None = field(default=None)


def wav_kopf(rate: int) -> bytes:
    return (b"RIFF" + struct.pack("<I", OFFEN) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", OFFEN - 36))


def als_pcm(ton: np.ndarray) -> bytes:
    return (np.clip(ton, -1, 1) * 32767).astype("<i2").tobytes()


def ohne_anfangsstille(stuecke: Iterator[np.ndarray], rate: int) -> Iterator[np.ndarray]:
    wartet: np.ndarray | None = np.empty(0, dtype=np.float32)
    for s in stuecke:
        if wartet is None:
            yield s
            continue
        wartet = np.concatenate([wartet, s])
        laut = np.flatnonzero(np.abs(wartet) > STILLE)
        if laut.size:
            yield wartet[max(0, int(laut[0]) - int(RAND_S * rate)):]
            wartet = None


class Stromausgabe:
    def __init__(self, rechner: Rechner, motor: Strommotor) -> None:
        self._rechner, self._motor = rechner, motor
        self._offen: dict[str, Auftrag] = {}

    def annehmen(self, *, speed: float, aufraeumen: Callable[[], None] = lambda: None, **parameter: Any) -> Stromangebot:
        try:
            self._rechner.bereit_pruefen()
            if speed != 1.0:
                raise HTTPException(400, "Laufenden Ton gibt es nur mit Tempo 1.0")
        except HTTPException:
            aufraeumen()
            raise
        kennung = uuid.uuid4().hex
        auftrag = self._offen[kennung] = Auftrag(parameter, aufraeumen)
        auftrag.verfall = asyncio.get_running_loop().call_later(FRIST_S, self._verfallen, kennung)
        return Stromangebot(strom=kennung, sample_rate=self._motor.sample_rate)

    def _verfallen(self, kennung: str) -> None:
        if (a := self._offen.pop(kennung, None)) is not None:
            a.aufraeumen()

    def _rechnen(self, parameter: dict[str, Any]) -> Iterator[np.ndarray]:
        """Läuft im Rechenfaden. Bleibt das Modell stumm, versucht es dasselbe noch einmal."""
        for versuch in range(VERSUCHE):
            stumm = True
            with contextlib.closing(self._motor.strom(self._rechner.einstellungen.stueck_s, **parameter)) as roh:
                for ton in ohne_anfangsstille(roh, self._motor.sample_rate):
                    stumm = False
                    yield ton
            if not stumm:
                return
            log.warning("Strom-Versuch %d: kein Ton, wiederhole", versuch + 1)

    async def _liefern(self, erstes: np.ndarray, rest: AsyncIterator[np.ndarray]) -> AsyncIterator[bytes]:
        async with contextlib.aclosing(rest):
            yield wav_kopf(self._motor.sample_rate) + als_pcm(erstes)
            async for ton in rest:
                yield als_pcm(ton)

    def anbieten(self, app: FastAPI) -> None:
        @app.get("/tts/strom/{kennung}", response_class=StreamingResponse)
        async def strom(kennung: str) -> StreamingResponse:
            a = self._offen.pop(kennung, None)
            if a is None:
                raise HTTPException(404, "Diesen Auftrag gibt es nicht oder nicht mehr")
            if a.verfall is not None:
                a.verfall.cancel()
            stuecke = self._rechner.strom(self._rechnen, a.parameter, danach=a.aufraeumen)
            # Erst mit dem ersten Ton steht die Antwort fest: Was vorher scheitert, ist ein gewöhnlicher Fehler
            erstes = await anext(stuecke, None)
            if erstes is None:
                raise HTTPException(500, "Kein Audio erzeugt")
            return StreamingResponse(self._liefern(erstes, stuecke), media_type="audio/wav", headers={"Cache-Control": "no-store"})
