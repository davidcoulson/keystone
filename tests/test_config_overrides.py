import logging
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from keystone import cli
from keystone.config import load_config


def test_load_warns_with_yaml_key_paths_and_preserves_valid_settings(tmp_path, caplog):
    path = tmp_path / "config.yaml"
    path.write_text(
        r"""
unrecognized_section:
  token: synthetic-top-value
effective_aiport_bind_host: synthetic-property-value
"malicious\nkey\u001b": synthetic-escaped-key-value
acceleration:
  ffmpeg_transcod: synthetic-nested-value
  ffmpeg_transcode: none
  ffmpeg_transcode_qp: null
search:
  translation:
    ollama:
      mdl: null
cameras:
  fixture-camera:
    name: Front Gate
    hint: Driveway entrance
    hnit: synthetic-camera-value
vehicles:
  test-311: Fixture fleet
vision:
  extra_body:
    vendor:
      custom: [1, {option: enabled}]
notifier:
  webhook_headers:
    X-Custom-Header: fixture
"""
    )

    with caplog.at_level(logging.WARNING, logger="keystone.config"):
        cfg = load_config(path, use_env=False)

    assert [record.getMessage() for record in caplog.records] == [
        f"Ignoring unknown YAML key {key!r}"
        for key in (
            "unrecognized_section", "effective_aiport_bind_host", "malicious\nkey\x1b",
            "acceleration.ffmpeg_transcod", "search.translation.ollama.mdl", "cameras.fixture-camera.hnit",
        )
    ]
    assert all(record.levelno == logging.WARNING for record in caplog.records)
    assert "synthetic-" not in caplog.text
    assert cfg.effective_aiport_bind_host == "0.0.0.0"
    assert cfg.acceleration.ffmpeg_transcode == "none"
    assert cfg.acceleration.ffmpeg_transcode_qp == 26
    assert cfg.cameras["fixture-camera"].name == "Front Gate"
    assert cfg.cameras["fixture-camera"].hint == "Driveway entrance"
    assert cfg.vehicles == {"TEST311": "Fixture fleet"}
    assert cfg.vision.extra_body == {"vendor": {"custom": [1, {"option": "enabled"}]}}
    assert cfg.notifier.webhook_headers == {"X-Custom-Header": "fixture"}


@pytest.mark.parametrize("command", ["run", "announce"])
@pytest.mark.parametrize(("log_level", "warning_count"), [("INFO", 1), ("ERROR", 0)])
def test_cli_reports_yaml_warning_at_configured_log_level(tmp_path, command, log_level, warning_count):
    path = tmp_path / "config.yaml"
    path.write_text(f"log_level: {log_level}\nacceleration:\n  ffmpeg_transcod: synthetic-cli-value\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith("KEYSTONE_")}
    env["PYTHONPATH"] = str(Path(cli.__file__).resolve().parents[1])

    result = subprocess.run(
        [sys.executable, "-B", "-c", """\
import sys
from keystone import cli

async def stop_after_config(config):
    pass

cli._run_daemon = stop_after_config
raise SystemExit(cli.main(sys.argv[1:]))
""", command, "-c", str(path), *(["--port", "0"] if command == "announce" else [])],
        capture_output=True, text=True, env=env, timeout=30,
    )

    if command == "announce":
        assert result.returncode == 1
        assert "pass --port" in result.stderr
    else:
        assert result.returncode == 0
    assert result.stderr.count("acceleration.ffmpeg_transcod") == warning_count
    assert result.stderr.count("WARNING [keystone.config]") == warning_count
    assert "synthetic-cli-value" not in result.stderr


def test_run_reports_effective_environment_overrides(tmp_path, monkeypatch, caplog):
    path = tmp_path / "config.yaml"
    path.write_text(
        """
faces:
  enabled: true
lpr:
  enabled: false
acceleration:
  provider: auto
controller:
  api_key: hidden-old
device:
  password: hidden-old
  postgres_admin_url: postgresql://hidden-old@192.0.2.10/postgres
vision:
  base_url: https://alice:hidden-old@192.0.2.10/v1
stt:
  api_key: hidden-old
notifier:
  mqtt_password: hidden-old
  webhook_url: https://192.0.2.10/hidden-old
"""
    )
    secrets = {
        "CONTROLLER_API_KEY": "controller.api_key",
        "DEVICE_PASSWORD": "device.password",
        "DEVICE_POSTGRES_ADMIN_URL": "device.postgres_admin_url",
        "STT_API_KEY": "stt.api_key",
        "MQTT_PASSWORD": "notifier.mqtt_password",
        "WEBHOOK_URL": "notifier.webhook_url",
    }
    overrides = {
        **dict.fromkeys(secrets, "hidden-new|still-applied"),
        "LOG_LEVEL": "DEBUG",
        "FACES_ENABLED": "false",
        "LPR_ENABLED": "false",
        "VISION_API_KEY": "hidden-new",
        "VISION_BASE_URL": "https://bob:hidden-new@192.0.2.20/v1",
        "VISION_MODEL": "local|model",
        "AIPORT_ANIMAL_CLIP_POSITIVE_PROMPTS": '["wide|narrow"]',
        "STT_THREADS": "3",
    }
    for suffix, value in overrides.items():
        monkeypatch.setenv(f"KEYSTONE_{suffix}", value)

    caplog.set_level(logging.INFO)

    async def check_startup(cfg):
        assert cfg.faces.enabled is False
        assert cfg.notifier.mqtt_password == "hidden-new|still-applied"
        assert cfg.vision.model == "local|model"
        assert cfg.aiport.animal_clip_positive_prompts == ["wide|narrow"]
        assert asdict(cfg).keys() == asdict(load_config(path, use_env=False)).keys()

        info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        expected = {
            "log_level=DEBUG from KEYSTONE_LOG_LEVEL (default: INFO)",
            "faces.enabled=false from KEYSTONE_FACES_ENABLED (config.yaml: true)",
            "stt.threads=3 from KEYSTONE_STT_THREADS (default: 2)",
            "vision.api_key=*** from KEYSTONE_VISION_API_KEY (default: ***)",
            "vision.base_url=https://192.0.2.20/v1 from KEYSTONE_VISION_BASE_URL "
            "(config.yaml: https://192.0.2.10/v1)",
            "vision.model=local|model from KEYSTONE_VISION_MODEL (default: qwen3.5:9b)",
            *{
                f"{field}=*** from KEYSTONE_{suffix} (config.yaml: ***)"
                for suffix, field in secrets.items()
            },
        }
        prompt_logs = [line for line in info if line.startswith("aiport.animal_clip_positive_prompts=")]
        assert len(prompt_logs) == 1
        assert sorted(info) == sorted(expected | set(prompt_logs))
        assert "hidden-old" not in caplog.text and "hidden-new" not in caplog.text

    monkeypatch.setattr(cli, "_run_daemon", check_startup)
    assert cli.main(["run", "-c", str(path)]) == 0


def test_reporting_allows_an_environment_override_to_repair_invalid_yaml(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("acceleration:\n  provider: invalid\n")
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "cpu")
    messages = []
    cfg = load_config(path, env_messages=messages)
    assert cfg.acceleration.provider == "cpu"
    assert messages == [
        (logging.INFO, "acceleration.provider=cpu from KEYSTONE_ACCEL_PROVIDER (config.yaml: invalid)")
    ]


def test_reporting_names_nested_sections_set_from_the_environment(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("search:\n  translation:\n    backend: dictionary\n")
    monkeypatch.setenv("KEYSTONE_SEARCH_LANGUAGE", "nl")
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_ENABLED", "true")
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_BACKEND", "ollama")
    monkeypatch.setenv("KEYSTONE_SEARCH_TRANSLATION_OLLAMA_MODEL", "example-model")
    messages = []
    cfg = load_config(path, env_messages=messages)
    assert cfg.search.translation.enabled is True
    assert cfg.search.translation.ollama.model == "example-model"
    texts = [text for _, text in messages]
    assert "search.language=nl from KEYSTONE_SEARCH_LANGUAGE (default: en)" in texts
    assert (
        "search.translation.enabled=true from KEYSTONE_SEARCH_TRANSLATION_ENABLED (default: false)"
        in texts
    )
    assert (
        "search.translation.backend=ollama from KEYSTONE_SEARCH_TRANSLATION_BACKEND "
        "(config.yaml: dictionary)" in texts
    )
    assert any(text.startswith("search.translation.ollama.model=") for text in texts)
