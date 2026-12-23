"""Laufender Ton: das erste Stück kommt, bevor das letzte gerechnet ist; Anfangsstille, Fehler, Abbruch und Aufräumen."""

from __future__ import annotations

import asyncio
import io
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from klangwerk import klonen, laenge, sprechen, strom
from klangwerk.strom import RAND_S, ohne_anfangsstille, wav_kopf
from klangwerk.synthese import modell_strom
from test_dienste import bereit, einstellungen

RATE = 24000
FORM = {"data": {"text": "Hallo Welt", "ref_text": "Referenz"}, "files": {"ref_audio": ("stimme.wav", b"RIFF...", "audio/wav")}}


class Schein:
    """Liefert drei Stücke; vor dem dritten wartet es, bis der Test weiterwinkt."""
    sample_rate = RATE

    def __init__(self, stuecke=None) -> None:
        self.stuecke = stuecke or [[0.5] * 4800] * 3
        self.weiter = threading.Event()
        self.aufrufe: list[dict] = []
        self.geliefert = 0
        self.beendet = 0

    def laden(self):
        return True

    def erzeugen(self, **kw):
        return np.full(2400, 0.25, dtype=np.float32)

    def strom(self, stueck_s, **kw):
        self.aufrufe.append({"stueck_s": stueck_s, **kw})
        try:
            for i, s in enumerate(self.stuecke):
                if i == 2:
                    assert self.weiter.wait(10)
                self.geliefert += 1
                yield np.array(s, dtype=np.float32)
        finally:
            self.beendet += 1


def pcm(antwort: bytes) -> np.ndarray:
    assert antwort[:4] == b"RIFF" and struct.unpack("<I", antwort[24:28])[0] == RATE
    return np.frombuffer(antwort[44:], dtype="<i2") / 32767


def test_klon_laufend(tmp_path: Path):
    m = Schein()
    m.weiter.set()
    with TestClient(klonen.erstellen(einstellungen(tmp_path, stueck_s=0.2), m)) as c:
        bereit(c)
        a = c.post("/tts/clone/strom", **FORM).json()
        assert a["sample_rate"] == RATE and m.aufrufe == []                      # gerechnet wird erst beim Abholen
        r = c.get(f"/tts/strom/{a['strom']}")
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
        assert np.allclose(pcm(r.content), 0.5, atol=1e-3) and len(pcm(r.content)) == 3 * 4800
        auf = m.aufrufe[0]
        assert (auf["stueck_s"], auf["ref_text"], auf["language"]) == (0.2, "Referenz", "german")
        assert auf["max_tokens"] == laenge.hoechstens_token("Hallo Welt") and not Path(auf["ref_audio"]).exists()   # aufgeräumt
        assert c.get(f"/tts/strom/{a['strom']}").status_code == 404               # gilt einmal
        # dieselben Prüfungen wie beim fertigen Ton, dazu nur Tempo 1
        assert c.post("/tts/clone/strom", data={"text": " "}, files=FORM["files"]).status_code == 400
        assert c.post("/tts/clone/strom", data={"text": "x", "speed": "1.2"}, files=FORM["files"]).status_code == 400


def test_feste_stimme_laufend(tmp_path: Path):
    m = Schein()
    m.weiter.set()
    with TestClient(sprechen.erstellen(einstellungen(tmp_path), m)) as c:
        bereit(c)
        a = c.post("/tts/strom", json={"text": "Hallo", "voice": "serena"}).json()
        assert len(pcm(c.get(f"/tts/strom/{a['strom']}").content)) == 3 * 4800
        assert m.aufrufe[0]["voice"] == "serena" and "speed" not in m.aufrufe[0]


async def _app(tmp_path: Path, m: Schein):
    app = klonen.erstellen(einstellungen(tmp_path), m)
    await app.state.rechner.laden(m.laden)
    return app


class Hoerer:
    """Ein Kunde auf ASGI-Ebene: Der Testclient von httpx sammelt die Antwort, hier zählt aber, wann ein Stück kommt."""

    def __init__(self, app, pfad: str) -> None:
        self.stuecke: asyncio.Queue[bytes] = asyncio.Queue()
        self.weg = asyncio.Event()
        self.status = 0
        ziel = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1", "method": "GET", "path": pfad,
                "raw_path": pfad.encode(), "query_string": b"", "headers": [], "scheme": "http", "server": ("t", 80), "client": ("t", 1), "root_path": ""}
        self.aufgabe = asyncio.create_task(app(ziel, self._empfangen, self._senden))
        self._gefragt = False

    async def _empfangen(self):
        if not self._gefragt:
            self._gefragt = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await self.weg.wait()
        return {"type": "http.disconnect"}

    async def _senden(self, nachricht):
        if nachricht["type"] == "http.response.start":
            self.status = nachricht["status"]
        elif nachricht.get("body"):
            self.stuecke.put_nowait(nachricht["body"])


async def _annehmen(app) -> str:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        return (await c.post("/tts/clone/strom", **FORM)).json()["strom"]


async def test_erstes_stueck_vor_dem_ende(tmp_path: Path):
    m = Schein()
    app = await _app(tmp_path, m)
    h = Hoerer(app, f"/tts/strom/{await _annehmen(app)}")
    erstes = await asyncio.wait_for(h.stuecke.get(), 5)
    assert h.status == 200 and len(erstes) == 44 + 2 * 4800 and not m.weiter.is_set()
    await asyncio.wait_for(h.stuecke.get(), 5)
    assert m.beendet == 0
    m.weiter.set()
    await asyncio.wait_for(h.aufgabe, 5)
    assert m.beendet == 1


async def test_abbruch_beendet_die_rechnung_und_haelt_die_sperre(tmp_path: Path):
    m = Schein([[0.5] * 4800] * 50)
    app = await _app(tmp_path, m)
    h = Hoerer(app, f"/tts/strom/{await _annehmen(app)}")
    await asyncio.wait_for(h.stuecke.get(), 5)
    h.weg.set()
    await asyncio.wait_for(h.aufgabe, 5)
    naechste = asyncio.create_task(app.state.rechner.rechnen(lambda: m.beendet))
    await asyncio.sleep(0.05)
    assert not naechste.done()                                   # das Modell rechnet noch, niemand rechnet daneben
    m.weiter.set()
    assert await asyncio.wait_for(naechste, 5) == 1 and m.geliefert <= 4
    assert not Path(m.aufrufe[0]["ref_audio"]).exists()


def test_stumm_und_fehler(tmp_path: Path):
    stumm = Schein([[0.0] * 4800])
    with TestClient(klonen.erstellen(einstellungen(tmp_path), stumm)) as c:
        bereit(c)
        r = c.get(f"/tts/strom/{c.post('/tts/clone/strom', **FORM).json()['strom']}")
        assert r.status_code == 500 and len(stumm.aufrufe) == strom.VERSUCHE

    class Kaputt(Schein):
        def strom(self, stueck_s, **kw):
            raise RuntimeError("Metal")
            yield
    with TestClient(klonen.erstellen(einstellungen(tmp_path), Kaputt()), raise_server_exceptions=False) as c:
        bereit(c)
        r = c.get(f"/tts/strom/{c.post('/tts/clone/strom', **FORM).json()['strom']}")
        assert r.status_code == 500 and "Metal" in r.json()["message"]
        assert c.post("/tts/clone", **FORM).status_code == 200    # die Sperre ist wieder frei


def test_nicht_abgeholt_verfaellt(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(strom, "FRIST_S", 0.05)
    weg = []
    monkeypatch.setattr(klonen, "wegraeumen", lambda *p: weg.extend(p))
    with TestClient(klonen.erstellen(einstellungen(tmp_path), Schein())) as c:
        bereit(c)
        k = c.post("/tts/clone/strom", **FORM).json()["strom"]
        time.sleep(0.2)
        assert c.get(f"/tts/strom/{k}").status_code == 404 and len(weg) == 1
        Path(weg[0]).unlink()


@pytest.mark.parametrize("stille_s", [0.0, 0.03, 0.5])
def test_anfangsstille(stille_s):
    ton = np.concatenate([np.zeros(int(stille_s * RATE)), np.full(2400, 0.5), np.zeros(2400), np.full(2400, 0.5)]).astype(np.float32)
    stuecke = [ton[i:i + 1000] for i in range(0, len(ton), 1000)]
    aus = np.concatenate(list(ohne_anfangsstille(iter(stuecke), RATE)))
    assert np.array_equal(aus, ton[len(ton) - len(aus):])                         # nur vorn fehlt etwas, die Pause bleibt
    assert len(aus) == 7200 + int(min(stille_s, RAND_S) * RATE)
    assert list(ohne_anfangsstille(iter([np.zeros(500, dtype=np.float32)]), RATE)) == []


def test_modell_strom_raeumt_auch_nach_abbruch_auf():
    geleert = []
    modell = SimpleNamespace(speech_tokenizer=SimpleNamespace(decoder=SimpleNamespace(reset_streaming_state=lambda: geleert.append(1))))

    def generate(**kw):
        assert kw == {"text": "x", "lang_code": "german", "stream": True, "streaming_interval": 0.3}
        for _ in range(5):
            yield SimpleNamespace(audio=np.ones(3))
    modell.generate = generate
    s = modell_strom(modell, 0.3, text="x", language="german", speed=1.0)
    next(s)
    s.close()
    assert geleert == [1]


def test_kopf_ist_lesbar():
    import wave
    with wave.open(io.BytesIO(wav_kopf(RATE) + b"\0\0" * 10)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2)
