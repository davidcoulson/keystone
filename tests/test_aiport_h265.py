"""H.265 passthrough: FFmpeg's Enhanced RTMP tags reach Protect in Ubiquiti's own FLV framing."""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from keystone import aiport, aiport_flv
from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import SmartDetectTracker
from keystone.aiport_flv import (
    FlvStreamRelay,
    MotionVideoBuffer,
    VaapiTranscode,
    build_flv_tag,
    encode_amf0_object,
    hevc_packet_type,
    hvcc_with_inband_parameter_sets,
    ubnt_hevc_config,
    ubnt_hevc_frame,
)
from keystone.config import Config, load_config

# HEVC NAL unit headers: the type is bits 1-6 of the first byte.
VPS = bytes([32 << 1, 1]) + b"vps-data"
SPS = bytes([33 << 1, 1]) + b"sps-data-longer"
PPS = bytes([34 << 1, 1]) + b"pps"
IDR = bytes([19 << 1, 1]) + b"idr-slice"
TRAIL = bytes([1 << 1, 1]) + b"p-slice"
UBNT_CONFIG = b"\x68\x01" + b"".join(len(nal).to_bytes(2, "big") + nal for nal in (VPS, SPS, PPS))
FLV_HEADER = b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"
HVC1_ID = float(int.from_bytes(b"hvc1", "big"))


def _hvcc(*nals: bytes) -> bytes:
    out = bytearray(b"\x01" + bytes(21)) + bytes([len(nals)])
    for nal in nals:
        out += bytes([0x80 | (nal[0] >> 1)]) + b"\x00\x01" + len(nal).to_bytes(2, "big") + nal
    return bytes(out)


def _nalus(*nals: bytes) -> bytes:
    return b"".join(len(nal).to_bytes(4, "big") + nal for nal in nals)


def _sequence(*nals: bytes) -> bytes:
    return b"\x90hvc1" + _hvcc(*nals)


def _frame(*nals: bytes, key: bool, cts: int | None = None) -> bytes:
    first = 0x80 | (0x10 if key else 0x20)
    if cts is None:
        return bytes([first | 3]) + b"hvc1" + _nalus(*nals)
    return bytes([first | 1]) + b"hvc1" + cts.to_bytes(3, "big") + _nalus(*nals)


def _tag(tag_type: int, data: bytes, ts_ms: int = 0) -> bytes:
    return build_flv_tag(tag_type, data, ts_ms, extended=False)


def _extended_tags(flv: bytes) -> list[tuple[int, bytes]]:
    if len(flv) < 13:
        return []
    assert flv[:4] == b"FLV\x01" and flv[4] & 0x02
    tags, offset = [], 13
    while offset + 11 <= len(flv):
        size = int.from_bytes(flv[offset + 1:offset + 4], "big")
        end = offset + 11 + size + 4 + aiport_flv._EXTENDED_TRAILER.size
        if end > len(flv):
            break
        tags.append((flv[offset], flv[offset + 11:offset + 11 + size]))
        offset = end
    return tags


def _fake_ffmpeg(monkeypatch, *outputs: bytes, stderr: bytes = b"") -> tuple[list[list[str]], list[asyncio.StreamReader]]:
    """Replace FFmpeg with processes that write ``outputs`` (one per start), then stay open."""
    commands: list[list[str]] = []
    readers: list[asyncio.StreamReader] = []

    async def launch(*args, **_kwargs):
        index = len(commands)
        commands.append(list(args))
        stdout, err = asyncio.StreamReader(), asyncio.StreamReader()
        readers.append(stdout)
        if index < len(outputs) and outputs[index]:
            stdout.feed_data(outputs[index])
        else:
            stdout.feed_eof()
        err.feed_data(stderr)
        err.feed_eof()
        return SimpleNamespace(stdout=stdout, stderr=err, returncode=0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    return commands, readers


def _relay(device_id: str, *, port: int = 9, **kwargs) -> FlvStreamRelay:
    kwargs.setdefault("h265_passthrough", True)
    return FlvStreamRelay(
        ffmpeg_path="ffmpeg", device_id=device_id, rtsp_url="rtsp://192.0.2.10/stream",
        destination=f"tcp://127.0.0.1:{port}", stream_name=f"{device_id}_0", include_audio=False, **kwargs,
    )


async def _capture_server() -> tuple[asyncio.Server, int, bytearray]:
    received = bytearray()

    async def capture(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while chunk := await reader.read(65536):
                received.extend(chunk)
        finally:
            writer.close()

    server = await asyncio.start_server(capture, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1], received


async def _until(condition, timeout: float = 3.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


def test_hevc_packet_type_only_matches_enhanced_hvc1_tags():
    assert hevc_packet_type(_sequence(VPS, SPS, PPS)) == 0
    assert hevc_packet_type(_frame(IDR, key=True, cts=0)) == 1
    assert hevc_packet_type(_frame(TRAIL, key=False)) == 3
    assert hevc_packet_type(b"\x17\x01\x00\x00\x00\x00\x00\x00\x01\x65") is None  # Legacy AVC
    assert hevc_packet_type(b"\x90av01" + bytes(8)) is None
    assert hevc_packet_type(b"\x90hvc") is None


def test_ubnt_hevc_config_needs_all_three_parameter_sets():
    assert ubnt_hevc_config(_hvcc(VPS, SPS, PPS)) == UBNT_CONFIG
    assert ubnt_hevc_config(_hvcc(PPS, VPS, SPS)) == UBNT_CONFIG  # Always VPS, SPS, PPS
    assert ubnt_hevc_config(_hvcc(SPS, PPS)) is None
    assert ubnt_hevc_config(_hvcc(VPS, SPS, PPS)[:-2]) is None
    assert ubnt_hevc_config(b"") is None


def test_ubnt_hevc_frame_keeps_frame_type_and_composition_time():
    assert ubnt_hevc_frame(_frame(IDR, key=True, cts=40), 1) == b"\x18\x01\x00\x00\x28" + _nalus(IDR)
    assert ubnt_hevc_frame(_frame(TRAIL, key=False), 3) == b"\x28\x01\x00\x00\x00" + _nalus(TRAIL)


def test_hvcc_takes_missing_parameter_sets_from_a_keyframe():
    hvcc = _hvcc(SPS, PPS)
    assert hvcc_with_inband_parameter_sets(hvcc, _nalus(IDR)) is None
    assert hvcc_with_inband_parameter_sets(hvcc, _nalus(VPS, SPS, PPS, IDR)) == _hvcc(VPS, SPS, PPS)
    # A keyframe's own sets replace the configuration's.
    newer_sps = bytes([33 << 1, 1]) + b"new"
    assert hvcc_with_inband_parameter_sets(hvcc, _nalus(VPS, newer_sps)) == _hvcc(VPS, newer_sps, PPS)


async def test_tag_reader_holds_an_incomplete_sequence_header_until_a_keyframe_completes_it():
    audio = _tag(8, b"\xaf\x01audio", 20)
    keyframe = _tag(9, _frame(VPS, SPS, PPS, IDR, key=True, cts=0), 80)
    inter = _tag(9, _frame(TRAIL, key=False), 120)
    complete = _tag(9, _sequence(VPS, SPS, PPS), 160)
    stream = asyncio.StreamReader()
    stream.feed_data(
        _tag(9, _sequence(SPS, PPS), 0)
        + _tag(9, _frame(TRAIL, key=False), 10)  # Undecodable before the first keyframe
        + audio
        + _tag(9, b"\x94hvc1" + b"colour-info", 30)  # Enhanced RTMP metadata packet
        + keyframe + inter + complete
    )
    stream.feed_eof()
    reader = aiport_flv._FlvTagReader(stream, hevc=True)
    # Each tag the reader drops or holds comes back as None, so the relay can recheck demand.
    tags = [b"".join(tag) if tag else None for tag in [await reader.read() for _ in range(8)]]
    assert tags == [None, None, audio, None, _tag(9, _sequence(VPS, SPS, PPS), 0), keyframe, inter, complete]
    with pytest.raises(asyncio.IncompleteReadError):
        await reader.read()


async def test_tag_reader_gives_up_on_a_stream_without_parameter_sets():
    stream = asyncio.StreamReader()
    stream.feed_data(_tag(9, _sequence(SPS, PPS)) + _tag(9, _frame(IDR, key=True, cts=0)) * 3)
    reader = aiport_flv._FlvTagReader(stream, hevc=True)
    assert [await reader.read() for _ in range(3)] == [None] * 3
    with pytest.raises(aiport_flv._HevcParameterSetsMissing, match="no VPS, SPS and PPS"):
        await reader.read()


@pytest.mark.parametrize("transcode", [None, VaapiTranscode("/dev/dri/renderD128", False, 26)])
async def test_relay_stops_copying_h265_that_never_sends_parameter_sets(monkeypatch, caplog, transcode):
    without_vps = FLV_HEADER + _tag(9, _sequence(SPS, PPS)) + _tag(9, _frame(IDR, key=True, cts=0)) * 3
    commands, _ = _fake_ffmpeg(monkeypatch, without_vps, without_vps, without_vps)
    relay = _relay("CAM_NO_VPS", vaapi_transcode=transcode)
    caplog.set_level("INFO", logger="keystone.aiport_flv")
    relay.start()
    try:
        if transcode is None:
            await _until(lambda: relay.avc_incompatible)
            assert relay.unavailable and len(commands) == 1
            assert "H.265 stream carries no VPS, SPS and PPS" in (relay.last_error or "")
            assert "main stream encoding to H.264" in (relay.last_error or "")
        else:
            await _until(lambda: len(commands) >= 2)
            assert relay.transcoding and "h264_vaapi" in commands[1] and "-tag:v" in commands[1]
            assert "H.265 stream carries no VPS, SPS and PPS" in caplog.text
    finally:
        await relay.stop()


async def test_relay_stops_reading_dropped_h265_frames_after_the_last_subscriber_closes(monkeypatch):
    inter = _tag(9, _frame(TRAIL, key=False), 40)
    commands, readers = _fake_ffmpeg(monkeypatch, FLV_HEADER + _tag(9, _sequence(SPS, PPS)) + inter)
    relay = _relay("CAM_IDLE")
    relay.remove_channel("video1")
    local = relay.subscribe_local()
    try:
        await _until(lambda: readers and not readers[0]._buffer)
        assert relay._proc is not None
        local.close()
        for _ in range(3):  # The relay notices on the next tag, as it does for frames it forwards.
            readers[0].feed_data(inter)
            await asyncio.sleep(0.05)
        await _until(lambda: relay._proc is None, timeout=1.0)
        assert len(commands) == 1
    finally:
        local.close()
        await relay.stop()


async def test_relay_passes_h265_to_protect_in_ubiquiti_framing_and_unchanged_to_local_decoders(monkeypatch):
    metadata = b"\x02\x00\x0aonMetaData" + encode_amf0_object(
        {"videocodecid": HVC1_ID, "width": 2560.0, "streamName": "placeholder"}
    )
    keyframe = _frame(VPS, SPS, PPS, IDR, key=True, cts=0)
    inter = _frame(TRAIL, key=False)
    commands, readers = _fake_ffmpeg(
        monkeypatch,
        FLV_HEADER + _tag(18, metadata) + _tag(9, _sequence(SPS, PPS)) + _tag(9, keyframe, 40),
    )
    server, port, received = await _capture_server()
    relay = _relay("CAM_HEVC", port=port)
    local = relay.subscribe_local()
    try:
        bootstrap = await asyncio.wait_for(local.read(), timeout=3)
        assert bootstrap is not None and _sequence(VPS, SPS, PPS) in bootstrap and keyframe in bootstrap
        await _until(lambda: relay._sinks["video1"].writer is not None)
        readers[0].feed_data(_tag(9, inter, 80))
        await _until(lambda: len(_extended_tags(bytes(received))) >= 5)
    finally:
        local.close()
        await relay.stop()
        server.close()
        await server.wait_closed()

    command = commands[0]
    assert command[command.index("-c:v") + 1] == "copy" and "-tag:v" not in command
    script, config, _clock_sync, first, second = _extended_tags(bytes(received))[:5]
    assert script[0] == 18 and b"videocodecid\x00" + struct.pack(">d", 8.0) in script[1]
    assert b"CAM_HEVC_0" in script[1] and b"placeholder" not in script[1]
    assert config == (9, UBNT_CONFIG)
    assert first == (9, b"\x18\x01\x00\x00\x00" + _nalus(VPS, SPS, PPS, IDR))
    assert second == (9, b"\x28\x01\x00\x00\x00" + _nalus(TRAIL))


async def test_relay_keeps_the_avc_tag_for_h264_cameras_unless_passthrough_is_on(monkeypatch):
    commands, _ = _fake_ffmpeg(monkeypatch, b"", b"")
    for passthrough in (False, True):
        relay = _relay("CAM", h265_passthrough=passthrough)
        relay.start()
        await _until(lambda: len(commands) > passthrough)  # noqa: B023
        await relay.stop()
    assert "-tag:v" in commands[0] and "-tag:v" not in commands[1]


@pytest.mark.parametrize("transcode", [None, VaapiTranscode("/dev/dri/renderD128", False, 26)])
@pytest.mark.parametrize("source", ["other-codec-tag", "ffmpeg-cannot-mux", "ffmpeg-flv-specification"])
async def test_relay_falls_back_when_the_source_is_not_h264_or_h265(monkeypatch, source, transcode):
    first = FLV_HEADER + _tag(9, b"\x90vp09" + bytes(8)) if source == "other-codec-tag" else b""
    stderr = {
        "other-codec-tag": b"",
        "ffmpeg-cannot-mux": b"[flv @ 0x1] Video codec hevc not compatible with flv\n",
        "ffmpeg-flv-specification": (
            b"[flv @ 0x1] Codec mpeg4 is not supported in the official FLV specification,\n"
            b"[out#0/flv @ 0x2] Could not write header (incorrect codec parameters ?): Invalid argument\n"
        ),
    }[source]
    commands, _ = _fake_ffmpeg(monkeypatch, first, b"", stderr=stderr)
    relay = _relay("CAM_VP9", vaapi_transcode=transcode)
    relay.start()
    try:
        if transcode is None:
            await _until(lambda: relay.avc_incompatible)
            assert "H.264 (AVC) or H.265 (HEVC)" in (relay.last_error or "")
            assert len(commands) == 1
        else:
            await _until(lambda: len(commands) >= 2)
            assert relay.transcoding and "h264_vaapi" in commands[1] and "-tag:v" in commands[1]
    finally:
        await relay.stop()


def test_h265_passthrough_config(tmp_path: Path, monkeypatch):
    assert Config(state_dir=tmp_path).aiport.h265_passthrough is False
    path = tmp_path / "config.yaml"
    path.write_text('aiport:\n  h265_passthrough: "yes"\n')
    assert load_config(path).aiport.h265_passthrough is True
    monkeypatch.setenv("KEYSTONE_AIPORT_H265_PASSTHROUGH", "false")
    assert load_config(path).aiport.h265_passthrough is False
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.h265_passthrough = 1  # type: ignore[assignment]
    with pytest.raises(ValueError, match=r"aiport\.h265_passthrough must be a boolean"):
        cfg.resolve_defaults()


async def test_service_passes_the_option_to_paired_and_source_relays(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(FlvStreamRelay, "start", lambda self: None)
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.enabled = True
    cfg.aiport.h265_passthrough = True
    cfg.resolve_defaults()
    service = AiPortService(cfg, expected_fingerprint="0" * 64, detector=SimpleNamespace(provider="CPUExecutionProvider"))  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="00005E005301", stream_url="rtsp://192.0.2.10/main")
    assert service._create_camera_relay(cam)._h265_passthrough
    assert service._create_camera_relay(cam, "rtsp://192.0.2.10/sub")._h265_passthrough


AVC_SEQUENCE = b"\x17\x00\x00\x00\x00\x01\x64\x00\x1f\xff\xe1\x00\x04\x67\x64\x00\x1f\x01\x00\x02\x68\xee"


def _motion_camera(tmp_path: Path, monkeypatch, notices: asyncio.Queue) -> tuple[AiPortService, PairedCameraState]:
    """An ONVIF camera on ``camera_motion_events: auto`` whose motion listener replays ``notices``."""

    async def listen(_endpoint, observed, *, on_status, **_kwargs):
        on_status("subscribed")
        while True:
            active, done = await notices.get()
            await observed(active, None)
            done.set()

    monkeypatch.setattr(aiport, "listen_motion", listen)
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.enabled = True
    cfg.aiport.h265_passthrough = True
    cfg.aiport.camera_motion_events = "auto"
    cfg.resolve_defaults()
    service = AiPortService(cfg, expected_fingerprint="0" * 64, detector=SimpleNamespace(provider="CPUExecutionProvider"))  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="00005E005301", stream_url="rtsp://192.0.2.10/main")
    cam.tracker = SmartDetectTracker(device_id=cam.device_id, snapshots=service.snapshots)
    cam.motion_uses_relay_clock = True
    cam.motion_video = MotionVideoBuffer()
    service._cameras[cam.device_id] = cam
    return service, cam


@pytest.mark.parametrize("saved", [False, True], ids=["first-alarm", "saved-alarm"])
@pytest.mark.parametrize("codec", ["h265", "h264"])
async def test_camera_alarm_leaves_an_h265_relay_on_frame_detection(tmp_path: Path, monkeypatch, codec, saved):
    notices: asyncio.Queue = asyncio.Queue()

    async def alarm(active: bool) -> None:
        done = asyncio.Event()
        notices.put_nowait((active, done))
        await asyncio.wait_for(done.wait(), 3)

    service, cam = _motion_camera(tmp_path, monkeypatch, notices)
    video = cam.motion_video
    assert video is not None
    if saved:
        service.store.set_motion_source(cam.device_id, True)
        cam.camera_motion_selected = video.enabled = True
    sequence = _sequence(VPS, SPS, PPS) if codec == "h265" else AVC_SEQUENCE
    _fake_ffmpeg(monkeypatch, FLV_HEADER + _tag(9, sequence))
    service._start_motion_listener(cam)
    relay = cam.relay = service._create_camera_relay(cam)
    local = None
    try:
        if saved:
            # The saved alarm is in charge until the relay has seen the camera's codec.
            await alarm(False)
            assert cam.waiting_for_motion
        local = relay.subscribe_local()
        await _until(lambda: relay._avc_sequence is not None)
        assert relay.hevc == (codec == "h265")
        if saved:
            assert cam.waiting_for_motion == (codec == "h264")
        await alarm(True)
        await alarm(False)
        if codec == "h264":
            assert cam.camera_motion_selected and video.enabled
            assert service.store.state["motion_alarm_cameras"] == [cam.device_id]
        else:
            assert not cam.camera_motion_selected and not video.enabled and not cam.waiting_for_motion
            assert service.status()["pairedCameras"][0]["motionSource"] == "frames"
            # A saved selection is kept for when the camera sends H.264 again.
            assert service.store.state.get("motion_alarm_cameras", []) == ([cam.device_id] if saved else [])
    finally:
        if local is not None:
            local.close()
        await service._stop_motion_listener(cam)
        await relay.stop()


async def test_stream_control_keeps_a_saved_alarm_off_a_running_h265_relay(tmp_path: Path, monkeypatch):
    service, cam = _motion_camera(tmp_path, monkeypatch, asyncio.Queue())
    monkeypatch.setattr(FlvStreamRelay, "start", lambda self: None)
    monkeypatch.setattr(service, "_analyze_camera_loop", lambda _: asyncio.Event().wait())
    monkeypatch.setattr(service, "_emit_camera_ready", AsyncMock())
    service.store.set_motion_source(cam.device_id, True)
    request = {"deviceID": cam.device_id, "streamUrl": cam.stream_url, "streaming": True}
    try:
        for hevc in (False, True, False):
            if cam.relay is not None:
                cam.relay.hevc = hevc
            await service._dispatch_rpc("OnvifStreamControl", request)
            assert cam.relay is not None and service._cameras[cam.device_id] is cam
            assert cam.camera_motion_selected == (not hevc)
            assert cam.motion_video is not None and cam.motion_video.enabled == (not hevc)
    finally:
        await service._dispatch_rpc("OnvifStreamControl", {"deviceID": cam.device_id, "streaming": False})
