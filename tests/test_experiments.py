import json
import sys

import pytest

from scripts import train


def test_training_rerun_preserves_all_existing_artifacts(tmp_path, monkeypatch):
    run = tmp_path / "none_s0"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(dict(condition="none", seed=0)))
    (run / "log.csv").write_text("update,steps\n1,41\n")
    (run / "model.pt").write_bytes(b"checkpoint")
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    monkeypatch.setattr(sys, "argv", ["train", "--condition", "none", "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        train.main()
    assert error.value.code == 2
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before
