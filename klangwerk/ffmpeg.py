"""Dienst ffmpeg: jede ffmpeg-Arbeit der Apps auf dem Mac (MR-19); der Pi liefert nur Daten, der Mac rechnet.

Der Dienst schreibt nichts vor. Die App nennt ihre ffmpeg-Argumente, der Dienst reicht sie unverändert durch und setzt nur
Eingaben und Ausgaben ein. So läuft jede Option, jeder Kodierer und jeder Filter, den das ffmpeg des Macs kann, auch
künftige, ohne Änderung hier (Nutzer 20.12.2026: "lückenlos ... einfach parameter durchreicht").

Protokoll (über die Leitstelle: `/v1/dienste/ffmpeg/ffmpeg/...`):

- `POST /ffmpeg/auftrag` mit JSON `Auftrag`: `eingaben` (Name -> http(s)-Adresse; ffmpeg liest selbst und nur, was es
  braucht), `ausgaben` (Name -> Endung), `argumente` (alles hinter `ffmpeg`; `{name}` steht für eine Eingabe oder Ausgabe),
  optional `dauer_s` für den Anteil im Fortschritt (sonst misst ffprobe die erste Eingabe). Die Antwort ist ein Strom aus
  JSON-Zeilen (`Meldung`): `start`, laufend `fortschritt`, am Ende `fertig` mit den Ausgaben und dem Protokoll von ffmpeg
  oder `fehler`. Trennt die App die Verbindung, endet ffmpeg und alles Erzeugte ist weg.
- `GET /ffmpeg/ergebnis/<auftrag>/<datei>` liefert eine Ausgabe (mit Range), `DELETE /ffmpeg/ergebnis/<auftrag>` räumt den
  Auftrag weg. Was niemand wegräumt, verfällt nach `ffmpeg_frist_s`.

Argumente dürfen keine Pfade nennen, die aus dem Arbeitsordner des Auftrags herausführen (absolut, `..`, `~`, Adressen);
ffmpeg läuft in diesem Ordner. Mehrere Aufträge laufen nebeneinander, je einer ein eigener ffmpeg-Prozess; wie viele,
bestimmt die Leitstelle über die Plätze der Dienstdatei.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shutil
import subprocess
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .unterbau import Einstellungen, Rechner, anwendung

log = logging.getLogger("klangwerk.ffmpeg")

PORT = 8798   # nicht 8790: dort lauscht der Lesedienst des Trägers von Fundus
NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
ENDUNG = re.compile(r"^[a-z0-9]{1,8}$")
KENNUNG = re.compile(r"^[0-9a-f]{32}$")
DATEI = re.compile(r"^[a-z][a-z0-9_]{0,31}\.[a-z0-9]{1,8}$")
# Ein Pfad, der den Arbeitsordner verlässt: absolut oder ~ am Anfang eines Werts (auch hinter = : ' " , ; | [ oder
# Leerraum, wie in Filtern), eine Stufe .. oder eine Adresse mit Schema. Brüche (1/25, iw/2) und Filter bleiben frei.
AUSSERHALB = re.compile(r"""(?:^|[=:'",;|\s\[])[/~]|(?:^|[/=:'",;|\s])\.\.(?:/|$)|://""")
PROTOKOLL_ZEICHEN = 64 * 1024          # so viel vom Ende der ffmpeg-Meldungen geht in `fertig` und `fehler`
TAKT_S = 0.5                           # Fortschritt höchstens so oft


class Auftrag(BaseModel):
    """Eine ffmpeg-Arbeit: die Argumente der App, mit `{name}` für Eingaben und Ausgaben."""

    model_config = ConfigDict(extra="forbid")

    eingaben: dict[str, str] = Field(default_factory=dict, description="Name -> http(s)-Adresse, die ffmpeg selbst liest")
    ausgaben: dict[str, str] = Field(default_factory=dict, description="Name -> Endung der erzeugten Datei")
    argumente: list[str] = Field(min_length=1, description="alles hinter ffmpeg, mit {name} für Eingaben und Ausgaben")
    dauer_s: float | None = Field(default=None, gt=0, description="Länge der Ausgabe für den Anteil im Fortschritt; "
                                                                  "leer: ffprobe misst die erste Eingabe")

    @field_validator("eingaben")
    @classmethod
    def _eingaben(cls, werte: dict[str, str]) -> dict[str, str]:
        for name, adresse in werte.items():
            if not NAME.match(name):
                raise ValueError(f"Name der Eingabe {name!r}: Kleinbuchstaben, Ziffern und _, beginnt mit einem Buchstaben")
            if not re.match(r"^https?://[^\s]+$", adresse):
                raise ValueError(f"Eingabe {name}: nur http(s)-Adressen, nicht {adresse[:80]!r}")
        return werte

    @field_validator("ausgaben")
    @classmethod
    def _ausgaben(cls, werte: dict[str, str]) -> dict[str, str]:
        for name, endung in werte.items():
            if not NAME.match(name):
                raise ValueError(f"Name der Ausgabe {name!r}: Kleinbuchstaben, Ziffern und _, beginnt mit einem Buchstaben")
            if not ENDUNG.match(endung):
                raise ValueError(f"Ausgabe {name}: Endung aus Kleinbuchstaben und Ziffern, nicht {endung!r}")
        return werte

    @model_validator(mode="after")
    def _argumente(self) -> "Auftrag":
        doppelt = self.eingaben.keys() & self.ausgaben.keys()
        if doppelt:
            raise ValueError(f"{', '.join(sorted(doppelt))}: Name zugleich Eingabe und Ausgabe")
        for teil in self.argumente:
            if AUSSERHALB.search(teil):
                raise ValueError(f"Argument {teil[:120]!r} nennt einen Pfad außerhalb des Arbeitsordners; Eingaben als "
                                 f"eingaben mit {{name}}, Ausgaben als ausgaben mit {{name}}")
        alle = " ".join(self.argumente)
        fehlen = [n for n in [*self.eingaben, *self.ausgaben] if "{" + n + "}" not in alle]
        if fehlen:
            raise ValueError(f"{', '.join(fehlen)}: in den Argumenten nicht als {{name}} genannt")
        return self

    def dateiname(self, ausgabe: str) -> str:
        return f"{ausgabe}.{self.ausgaben[ausgabe]}"

    def befehl(self) -> list[str]:
        """Die Argumente mit eingesetzten Eingaben (Adressen) und Ausgaben (Dateien im Arbeitsordner)."""
        ersatz = {**self.eingaben, **{n: self.dateiname(n) for n in self.ausgaben}}
        muster = re.compile(r"\{(" + "|".join(re.escape(n) for n in ersatz) + r")\}") if ersatz else None
        return [muster.sub(lambda m: ersatz[m.group(1)], t) if muster else t for t in self.argumente]


class Ausgabe(BaseModel):
    datei: str                          # abholen unter /ffmpeg/ergebnis/<auftrag>/<datei>
    bytes: int


class Meldung(BaseModel):
    """Eine Zeile im Antwortstrom von `POST /ffmpeg/auftrag`."""

    art: Literal["start", "fortschritt", "fertig", "fehler"]
    auftrag: str
    dauer_s: float | None = None        # start: Länge, auf die sich der Anteil bezieht
    zeit_s: float | None = None         # fortschritt: so weit ist die Ausgabe
    anteil: float | None = None         # fortschritt: 0 bis 1, wenn die Länge bekannt ist
    tempo: float | None = None          # fortschritt: Vielfaches der Echtzeit
    rest_s: float | None = None         # fortschritt: geschätzte Restzeit
    bilder: int | None = None           # fortschritt: geschriebene Bilder
    ausgaben: dict[str, Ausgabe] = Field(default_factory=dict)   # fertig
    rechenzeit_s: float | None = None   # fertig, fehler
    protokoll: str = ""                 # fertig, fehler: Ende der Meldungen von ffmpeg (Messfilter schreiben dorthin)
    meldung: str = ""                   # fehler

    def zeile(self) -> bytes:
        return self.model_dump_json(exclude_none=True, exclude_defaults=True).encode() + b"\n"


def _zahl(text: str | None) -> float | None:
    try:
        return float(text) if text not in (None, "", "N/A") else None
    except ValueError:
        return None


def fortschritt(block: dict[str, str], auftrag: str, dauer_s: float | None) -> Meldung:
    """Eine Meldung aus einem Block von `-progress` (out_time_us, speed, frame ...)."""
    zeit = _zahl(block.get("out_time_us"))
    zeit_s = max(0.0, zeit / 1e6) if zeit is not None else None
    tempo = _zahl(block.get("speed", "").rstrip("x"))
    anteil = min(1.0, zeit_s / dauer_s) if zeit_s is not None and dauer_s else None
    rest = (dauer_s - zeit_s) / tempo if anteil is not None and tempo and zeit_s is not None else None
    bilder = _zahl(block.get("frame"))
    if block.get("progress") == "end" and dauer_s:
        anteil, rest = 1.0, 0.0
    return Meldung(art="fortschritt", auftrag=auftrag, zeit_s=None if zeit_s is None else round(zeit_s, 3),
                   anteil=None if anteil is None else round(anteil, 4), tempo=tempo,
                   rest_s=None if rest is None else round(max(0.0, rest), 1), bilder=None if bilder is None else int(bilder))


class Ffmpeg:
    """Führt Aufträge aus und hält ihre Ergebnisse bis zum Abholen."""

    def __init__(self, ablage: Path, frist_s: float, programm: str = "ffmpeg", messer: str = "ffprobe") -> None:
        self.ablage, self.frist_s, self.programm, self.messer = ablage, frist_s, programm, messer
        self.ablage.mkdir(parents=True, exist_ok=True)

    def verfallene_weg(self) -> None:
        grenze = time.time() - self.frist_s
        for ordner in self.ablage.iterdir():
            with contextlib.suppress(OSError):
                if ordner.is_dir() and ordner.stat().st_mtime < grenze:
                    shutil.rmtree(ordner, ignore_errors=True)

    async def dauer_messen(self, adresse: str) -> float | None:
        """Länge der Eingabe für den Anteil im Fortschritt; ohne Ergebnis bleibt der Anteil leer."""
        proc = await asyncio.create_subprocess_exec(
            self.messer, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", adresse,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            aus, _ = await asyncio.wait_for(proc.communicate(), 60)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            proc.kill()
            await proc.wait()
            raise
        wert = _zahl(aus.decode(errors="replace").strip().splitlines()[0] if aus.strip() else None)
        return wert if wert and wert > 0 else None

    async def ausfuehren(self, auftrag: Auftrag) -> AsyncIterator[bytes]:
        """Der Antwortstrom eines Auftrags; bricht der Aufrufer ab, endet ffmpeg und der Arbeitsordner ist weg."""
        self.verfallene_weg()
        kennung = uuid.uuid4().hex
        ordner = self.ablage / kennung
        ordner.mkdir()
        fertig = False
        beginn = time.monotonic()
        proc: asyncio.subprocess.Process | None = None
        try:
            dauer = auftrag.dauer_s
            if dauer is None and auftrag.eingaben:
                dauer = await self.dauer_messen(next(iter(auftrag.eingaben.values())))
            yield Meldung(art="start", auftrag=kennung, dauer_s=dauer).zeile()
            lesen, schreiben = os.pipe()
            try:
                proc = await asyncio.create_subprocess_exec(
                    self.programm, "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-nostats",
                    "-progress", f"pipe:{schreiben}", *auftrag.befehl(),
                    cwd=ordner, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE, pass_fds=(schreiben,))
            finally:
                os.close(schreiben)
            meldungen = bytearray()

            async def mitschreiben() -> None:
                assert proc is not None and proc.stderr is not None
                while stueck := await proc.stderr.read(8192):
                    meldungen.extend(stueck)
                    if len(meldungen) > 2 * PROTOKOLL_ZEICHEN:
                        del meldungen[:-PROTOKOLL_ZEICHEN]

            schreiber = asyncio.create_task(mitschreiben())
            leser = asyncio.StreamReader()
            schleife = asyncio.get_running_loop()
            transport, _ = await schleife.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(leser), os.fdopen(lesen, "rb"))
            try:
                block: dict[str, str] = {}
                zuletzt = 0.0
                while zeile := await leser.readline():
                    schluessel, _, wert = zeile.decode(errors="replace").strip().partition("=")
                    block[schluessel] = wert
                    if schluessel != "progress":
                        continue
                    if wert == "end" or time.monotonic() - zuletzt >= TAKT_S:
                        zuletzt = time.monotonic()
                        yield fortschritt(block, kennung, dauer).zeile()
                    block = {}
            finally:
                transport.close()
            code = await proc.wait()
            await schreiber
            protokoll = meldungen[-PROTOKOLL_ZEICHEN:].decode(errors="replace").strip()
            rechenzeit = round(time.monotonic() - beginn, 3)
            if code != 0:
                # die letzten Zeilen: ffmpeg nennt die Ursache oft eine Zeile vor der Folge ("Encoder not found")
                letzte = " | ".join(protokoll.splitlines()[-5:]) if protokoll else f"ffmpeg endete mit {code}"
                yield Meldung(art="fehler", auftrag=kennung, meldung=letzte[-500:], protokoll=protokoll, rechenzeit_s=rechenzeit).zeile()
                return
            ausgaben: dict[str, Ausgabe] = {}
            for name in auftrag.ausgaben:
                datei = ordner / auftrag.dateiname(name)
                if not datei.is_file():
                    yield Meldung(art="fehler", auftrag=kennung, meldung=f"ffmpeg hat die Ausgabe {name} nicht geschrieben",
                                  protokoll=protokoll, rechenzeit_s=rechenzeit).zeile()
                    return
                ausgaben[name] = Ausgabe(datei=datei.name, bytes=datei.stat().st_size)
            fertig = bool(ausgaben)
            yield Meldung(art="fertig", auftrag=kennung, ausgaben=ausgaben, protokoll=protokoll, rechenzeit_s=rechenzeit).zeile()
        finally:
            # erst alles ohne await: bricht der Server den Strom über anyio ab, wirft dort jedes await sofort wieder,
            # und was danach stünde, liefe nie (der Ordner blieb bis zum Verfall liegen)
            laeuft = proc is not None and proc.returncode is None
            if laeuft:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                log.info("ffmpeg: Auftrag %s abgebrochen", kennung)
            if not fertig:
                shutil.rmtree(ordner, ignore_errors=True)
            if laeuft:
                await asyncio.shield(proc.wait())

    def ergebnis(self, kennung: str, datei: str) -> Path | None:
        if not (KENNUNG.match(kennung) and DATEI.match(datei)):
            return None
        pfad = self.ablage / kennung / datei
        return pfad if pfad.is_file() else None

    def wegraeumen(self, kennung: str) -> bool:
        ordner = self.ablage / kennung
        if not KENNUNG.match(kennung) or not ordner.is_dir():
            return False
        shutil.rmtree(ordner, ignore_errors=True)
        return True


def fehler(code: int, grund: str, meldung: str) -> JSONResponse:
    return JSONResponse(status_code=code, content={"error": {"code": grund, "message": meldung}})


def routen(arbeit: Ffmpeg) -> APIRouter:
    r = APIRouter(prefix="/ffmpeg")

    @r.post("/auftrag", response_class=StreamingResponse,
            responses={200: {"content": {"application/x-ndjson": {}}, "description": "Strom aus Meldungen, eine je Zeile"}})
    async def auftrag(request: Request):
        try:
            a = Auftrag.model_validate_json(await request.body())
        except ValidationError as f:
            return fehler(422, "eingabe", "; ".join(e["msg"].removeprefix("Value error, ") for e in f.errors()))
        return StreamingResponse(arbeit.ausfuehren(a), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @r.get("/ergebnis/{kennung}/{datei}")
    async def ergebnis(kennung: str, datei: str):
        pfad = arbeit.ergebnis(kennung, datei)
        if pfad is None:
            return fehler(404, "unbekannt", "Kein solches Ergebnis (abgeholt, weggeräumt oder verfallen)")
        return FileResponse(pfad, filename=datei)

    @r.delete("/ergebnis/{kennung}")
    async def wegraeumen(kennung: str):
        if not arbeit.wegraeumen(kennung):
            return fehler(404, "unbekannt", "Kein solcher Auftrag")
        return {"weggeraeumt": kennung}

    return r


def modelle(_e: Einstellungen) -> list[str]:
    """Der ffmpeg-Dienst lädt kein Modell."""
    return []


def fassung(programm: str = "ffmpeg") -> str:
    """`ffmpeg 8.1` aus der ersten Zeile von `ffmpeg -version`."""
    zeile = subprocess.run([programm, "-hide_banner", "-version"], capture_output=True, text=True, timeout=10, check=True).stdout
    teile = zeile.split()
    return f"ffmpeg {teile[2]}" if len(teile) > 2 else "ffmpeg"


def erstellen(einstellungen: Einstellungen | None = None):
    e = einstellungen or Einstellungen()
    try:
        name = fassung()
    except (OSError, subprocess.SubprocessError):
        name = "ffmpeg"
    rechner = Rechner("ffmpeg", name, e)

    def lader() -> str:
        for programm in ("ffmpeg", "ffprobe"):
            if shutil.which(programm) is None:
                raise RuntimeError(f"{programm} fehlt (Homebrew: brew install ffmpeg)")
        return name

    app = anwendung("ffmpeg", rechner, lader, "ffmpeg")
    app.include_router(routen(Ffmpeg(e.ergebnisse / "ffmpeg", e.ffmpeg_frist_s)))
    return app

