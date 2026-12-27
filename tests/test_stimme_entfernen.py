"""Stimme entfernen mit einem Schein-Modell: beide Spuren gleich lang wie die Aufnahme, zusammen wieder das Original."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from klangwerk import stimme_entfernen as se

from test_dienste import bereit, einstellungen


class ScheinMotor(se.Motor):
    """Nimmt die halbe Aufnahme als Stimme; `versatz` macht die Antwort des Modells länger oder kürzer."""

    def __init__(self, versatz: int = 0):
        super().__init__("schein")
        self.versatz = versatz

    def laden(self):
        return self

    def stimme(self, datei):
        ton, _ = sf.read(str(datei), dtype="float32", always_2d=True)
        return se.angleichen(ton * 0.5, len(ton) + self.versatz)


def aufnahme(sekunden: float = 0.5) -> tuple[np.ndarray, bytes]:
    t = np.arange(int(sekunden * se.RATE)) / se.RATE
    ton = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], axis=1).astype(np.float32) * 0.4
    puffer = io.BytesIO()
    sf.write(puffer, ton, se.RATE, format="WAV", subtype="FLOAT")
    return ton, puffer.getvalue()


@pytest.mark.parametrize("versatz", [0, 700, -700])
def test_beide_spuren_ergeben_das_original(tmp_path: Path, versatz: int):
    ton, wav = aufnahme()
    with TestClient(se.erstellen(einstellungen(tmp_path), ScheinMotor(versatz))) as c:
        bereit(c)
        antwort = c.post("/stimme/entfernen", files={"file": ("a.wav", wav)})
        assert antwort.status_code == 200, antwort.text
        spuren = [sf.read(io.BytesIO(c.get(f"/tts/audio/{antwort.json()[s]['filename']}").content), dtype="float32")[0] for s in ("stimme", "rest")]
    assert [len(s) for s in spuren] == [len(ton)] * 2
    assert np.abs(spuren[0] + spuren[1] - ton).max() < 1e-3


def test_unlesbare_aufnahme_wird_abgewiesen(tmp_path: Path):
    with TestClient(se.erstellen(einstellungen(tmp_path), ScheinMotor())) as c:
        bereit(c)
        assert c.post("/stimme/entfernen", files={"file": ("a.wav", b"kein ton")}).status_code == 422


def test_fehlendes_modell_meldet_sich(tmp_path: Path):
    with pytest.raises(RuntimeError, match="Modell fehlt"):
        se.Motor(str(tmp_path)).laden()


def test_pegel_beider_spuren(tmp_path: Path):
    ton, wav = aufnahme()
    with TestClient(se.erstellen(einstellungen(tmp_path), ScheinMotor())) as c:
        bereit(c)
        a = c.post("/stimme/entfernen", files={"file": ("a.wav", wav)}).json()
    assert -25 < a["stimme_db"] < -15 and -25 < a["rest_db"] < -10
    halb = np.concatenate([ton, np.zeros_like(ton)])
    assert se.pegel_db(halb, schwelle_db=-45) == pytest.approx(se.pegel_db(ton, schwelle_db=-45), abs=0.1)
    assert se.pegel_db(np.zeros_like(ton), schwelle_db=-45) is None and se.pegel_db(np.zeros_like(ton), anteil=0.95) is None
