"""The [scale] table maps onto the streaming budget and fails closed."""

from __future__ import annotations

import pytest

from leaklens.config import CONFIG_NAME, ConfigError, load_config
from leaklens.scale.budget import MIB, ResourceBudget


def _write(tmp_path, text):
    path = tmp_path / CONFIG_NAME
    path.write_text(text, encoding="utf-8")
    return path


def test_scale_defaults_match_the_budget_defaults(tmp_path):
    assert load_config(cwd=tmp_path).scale == ResourceBudget()
    assert load_config(cwd=tmp_path).scale_stream is None


def test_scale_table_is_parsed(tmp_path):
    config = load_config(
        _write(
            tmp_path,
            "[scale]\n"
            'stream = "always"\n'
            "chunk_rows = 5000\n"
            "max_bytes = 1048576\n"
            "max_total_mb = 128\n"
            "max_rows = 1000\n"
            "max_columns = 20\n"
            "memory_mb = 64\n"
            "temp_mb = 512\n"
            "timeout = 60\n"
            "progress = true\n"
            'temp_dir = "scratch"\n',
        )
    )
    assert config.scale_stream == "always"
    assert config.scale_progress is True
    assert config.scale.chunk_rows == 5000
    assert config.scale.max_bytes == MIB
    assert config.scale.max_total_bytes == 128 * MIB
    assert config.scale.max_rows == 1000
    assert config.scale.max_columns == 20
    assert config.scale.memory_bytes == 64 * MIB
    assert config.scale.temp_bytes == 512 * MIB
    assert config.scale.timeout_seconds == 60.0
    assert config.scale.temp_dir == (tmp_path / "scratch").resolve()


@pytest.mark.parametrize(
    "text, message",
    [
        ("[scale]\nunknown = 1\n", "unsupported scale keys: unknown"),
        (
            '[scale]\nstream = "sometimes"\n',
            "scale.stream must be auto, always or never",
        ),
        ("[scale]\nchunk_rows = 0\n", "chunk_rows must be >= 1"),
        ("[scale]\nmemory_mb = 4\n", "scale: memory_bytes must be at least 32 MiB"),
        ("[scale]\ntemp_mb = 1\n", "scale: temp_bytes must be at least 64 MiB"),
        ("[scale]\ntimeout = 0\n", "timeout must be between"),
        ('[scale]\nprogress = "yes"\n', "progress must be true or false"),
    ],
)
def test_invalid_scale_configuration_fails_closed(tmp_path, text, message):
    with pytest.raises(ConfigError) as exc:
        load_config(_write(tmp_path, text))
    assert message in str(exc.value)
