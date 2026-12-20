"""Der ffmpeg-Dienst (MR-19): Argumente durchgereicht, Eingaben über http gelesen, Fortschritt als Strom, Ergebnis
abholen und wegräumen, Pfade außerhalb des Arbeitsordners abgelehnt, Fehler von ffmpeg als Meldung."""

from __future__ import annotations

import functools
import json
import subprocess
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from klangwerk import ffmpeg
from klangwerk.unterbau import Einstellungen

pytestmark = pytest.mark.skipif(subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0,
                                reason="ffmpeg fehlt")


@pytest.fixture
def quelle(tmp_path: Path):
    """Ein Video von 3 s (H.264 und AAC) hinter einem einfachen HTTP-Server."""
    ordner = tmp_path / "netz"
    ordner.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=25", "-f", "lavfi",
                    "-i", "sine=duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
                    str(ordner / "quelle.mp4")], check=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_StillerHandler, directory=str(ordner)))
    faden = threading.Thread(target=server.serve_forever, daemon=True)
    faden.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/quelle.mp4"
    server.shutdown()


class _StillerHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(ffmpeg.erstellen(Einstellungen(ergebnisse=tmp_path / "ergebnisse"))) as c:
        for _ in range(100):
            if c.get("/gesundheit").status_code == 200:
                break
            time.sleep(0.02)
        yield c


def strom(c: TestClient, auftrag: dict) -> list[dict]:
    with c.stream("POST", "/ffmpeg/auftrag", json=auftrag) as r:
        assert r.status_code == 200, r.read()
        assert r.headers["content-type"].startswith("application/x-ndjson")
        return [json.loads(z) for z in r.iter_lines() if z.strip()]


def test_gesundheit_nennt_die_fassung(client):
    g = client.get("/gesundheit").json()
    assert g["zustand"] == "bereit" and g["modell"].startswith("ffmpeg ")


def test_umwandeln_mit_fortschritt_abholen_und_wegraeumen(client, quelle):
    meldungen = strom(client, {"eingaben": {"quelle": quelle}, "ausgaben": {"ziel": "mp4"},
                               "argumente": ["-i", "{quelle}", "-c:v", "libx264", "-preset", "ultrafast", "-vf", "scale=-2:'min(120,ih)'",
                                             "-c:a", "aac", "-movflags", "+faststart", "{ziel}"]})
    arten = [m["art"] for m in meldungen]
    assert arten[0] == "start" and arten[-1] == "fertig" and "fortschritt" in arten, meldungen
    assert abs(meldungen[0]["dauer_s"] - 3.0) < 0.1                     # von ffprobe gemessen
    letzter = [m for m in meldungen if m["art"] == "fortschritt"][-1]
    assert letzter["anteil"] == 1.0 and letzter["rest_s"] == 0.0
    fertig = meldungen[-1]
    ausgabe = fertig["ausgaben"]["ziel"]
    assert ausgabe["datei"] == "ziel.mp4" and ausgabe["bytes"] > 1000
    r = client.get(f"/ffmpeg/ergebnis/{fertig['auftrag']}/ziel.mp4")
    assert r.status_code == 200 and len(r.content) == ausgabe["bytes"]
    teil = client.get(f"/ffmpeg/ergebnis/{fertig['auftrag']}/ziel.mp4", headers={"Range": "bytes=0-99"})
    assert teil.status_code == 206 and len(teil.content) == 100
    assert client.delete(f"/ffmpeg/ergebnis/{fertig['auftrag']}").status_code == 200
    assert client.get(f"/ffmpeg/ergebnis/{fertig['auftrag']}/ziel.mp4").status_code == 404


def test_standbild_und_messfilter_im_protokoll(client, quelle):
    """Jede Option geht durch: ein Bild bei Sekunde 1 und die Lautstärke aus dem Protokoll von ffmpeg."""
    bild = strom(client, {"eingaben": {"film": quelle}, "ausgaben": {"bild": "jpg"}, "dauer_s": 0.04,
                          "argumente": ["-ss", "1", "-i", "{film}", "-frames:v", "1", "-q:v", "3", "{bild}"]})[-1]
    assert bild["art"] == "fertig" and bild["ausgaben"]["bild"]["bytes"] > 500
    messung = strom(client, {"eingaben": {"film": quelle}, "argumente": ["-loglevel", "info", "-i", "{film}", "-vn", "-af", "volumedetect",
                                                                         "-f", "null", "-"]})[-1]
    assert messung["art"] == "fertig" and "mean_volume" in messung["protokoll"]


def test_fehler_von_ffmpeg_als_meldung(client, quelle):
    meldungen = strom(client, {"eingaben": {"quelle": quelle}, "ausgaben": {"ziel": "mp4"},
                               "argumente": ["-i", "{quelle}", "-c:v", "gibtsnicht", "{ziel}"]})
    assert meldungen[-1]["art"] == "fehler" and "gibtsnicht" in meldungen[-1]["meldung"]
    assert list((client.app.state.rechner.einstellungen.ergebnisse / "ffmpeg").iterdir()) == []   # nichts bleibt liegen


@pytest.mark.parametrize("argumente", [
    ["-i", "/etc/passwd", "{ziel}"],
    ["-i", "{quelle}", "-vf", "subtitles=/Users/x/a.srt", "{ziel}"],
    ["-i", "{quelle}", "../ziel.mp4", "{ziel}"],
    ["-i", "{quelle}", "-i", "file:/etc/hosts", "{ziel}"],
    ["-i", "https://fremd.example/x.mp4", "{quelle}", "{ziel}"],
    ["-i", "{quelle}", "~/ziel.mp4", "{ziel}"],
])
def test_pfade_ausserhalb_abgelehnt(client, argumente):
    r = client.post("/ffmpeg/auftrag", json={"eingaben": {"quelle": "http://127.0.0.1:1/q.mp4"}, "ausgaben": {"ziel": "mp4"},
                                              "argumente": argumente})
    assert r.status_code == 422 and r.json()["error"]["code"] == "eingabe", r.text


def test_brueche_und_filter_bleiben_erlaubt():
    a = ffmpeg.Auftrag(eingaben={"q": "https://tube.example/v.mp4"}, ausgaben={"z": "mp4"},
                       argumente=["-i", "{q}", "-vf", "fps=30000/1001,crop=iw/2:ih/2,scale=-2:'min(1080,ih)'", "-map", "0:a:0?", "{z}"])
    assert a.befehl() == ["-i", "https://tube.example/v.mp4", "-vf", "fps=30000/1001,crop=iw/2:ih/2,scale=-2:'min(1080,ih)'",
                          "-map", "0:a:0?", "z.mp4"]


def test_ungenannte_namen_und_fremde_schemata_abgelehnt():
    with pytest.raises(ValueError, match="nicht als"):
        ffmpeg.Auftrag(eingaben={"q": "https://a/b"}, ausgaben={"z": "mp4"}, argumente=["-i", "{q}", "x.mp4"])
    with pytest.raises(ValueError, match="nur http"):
        ffmpeg.Auftrag(eingaben={"q": "file:///etc/passwd"}, argumente=["-i", "{q}"])


def test_ergebnis_nur_mit_gueltigen_namen(client):
    assert client.get("/ffmpeg/ergebnis/..%2F..%2Fetc/passwd").status_code == 404
    assert client.get("/ffmpeg/ergebnis/" + "a" * 32 + "/..").status_code == 404


def test_abbruch_wie_der_server_ihn_schickt_beendet_ffmpeg_und_raeumt_auf(tmp_path: Path):
    """Starlette bricht den Antwortstrom über anyio ab; dort wirft jedes weitere await sofort wieder. Trotzdem muss ffmpeg
    enden und der Arbeitsordner weg sein (MR-19: er blieb bis zum Verfall liegen)."""
    import anyio

    werk = ffmpeg.Ffmpeg(tmp_path / "ablage", frist_s=3600)
    auftrag = ffmpeg.Auftrag(eingaben={}, ausgaben={"ziel": "mp4"}, dauer_s=600,
                             argumente=["-f", "lavfi", "-i", "testsrc2=duration=600:size=640x360", "-c:v", "libx264", "{ziel}"])

    async def ablauf() -> None:
        async def lesen() -> None:
            async for _ in werk.ausfuehren(auftrag):
                pass

        async with anyio.create_task_group() as gruppe:
            gruppe.start_soon(lesen)
            for _ in range(200):     # bis ffmpeg seinen Ordner angelegt hat und läuft
                await anyio.sleep(0.02)
                if any(werk.ablage.iterdir()):
                    break
            await anyio.sleep(0.5)
            gruppe.cancel_scope.cancel()

    anyio.run(ablauf)
    assert list(werk.ablage.iterdir()) == []
    laeuft = subprocess.run(["pgrep", "-f", "testsrc2=duration=600:size=640x360"], capture_output=True, text=True).stdout
    assert laeuft.strip() == ""
