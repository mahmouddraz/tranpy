from __future__ import annotations

import pytest

from tranpy.cli import main


def test_experiment_help_documents_yaml_schema(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["experiment", "--help"])
    out = capsys.readouterr().out
    for key in ("dataset:", "experiment:", "name:", "models:", "cv_folds:"):
        assert key in out
