"""Discover a paired ONVIF camera's stream profiles (codec, resolution, frame rate, RTSP URI).

Protect pairs an ONVIF camera with a single ``streamUrl`` and its per-channel requests carry only
destinations, so the camera's other streams are found the way any ONVIF client finds them:
WS-Discovery probe of the stream host, then Media ``GetProfiles`` / ``GetStreamUri``. Only
unauthenticated devices and H.264 profiles (what the FLV relay copies) are used; anything missing,
malformed, slow or ambiguous returns ``None`` so the caller keeps relaying the pairing ``streamUrl``.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import uuid
import xml.etree.ElementTree as ET
import xml.parsers.expat
from dataclasses import dataclass
from urllib.parse import SplitResult, urlsplit, urlunsplit
from xml.sax.saxutils import escape

import aiohttp

LOG = logging.getLogger(__name__)

WS_DISCOVERY_PORT = 3702
MAX_RESPONSE_BYTES = 256 * 1024
MAX_PROFILES = 16
DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322}
# Nominal size of Protect's Medium and Low channels
CHANNEL_LIMITS = {"video2": (1280, 720), "video3": (640, 360)}


@dataclass(frozen=True)
class StreamProfile:
    url: str
    width: int
    height: int
    fps: int


_PROBE = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"'
    ' xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"'
    ' xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"'
    ' xmlns:dn="http://www.onvif.org/ver10/network/wsdl">'
    "<e:Header><w:MessageID>uuid:{id}</w:MessageID>"
    "<w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>"
    "<w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action></e:Header>"
    "<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body></e:Envelope>"
)
_SOAP = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body>{body}</s:Body></s:Envelope>'
)
_MEDIA = "http://www.onvif.org/ver10/media/wsdl"


def _refuse_dtd(*_args: object) -> None:
    raise ValueError("XML with a DTD")


def _xml(data: bytes | str) -> ET.Element:
    """Parse a bounded SOAP response; DTDs and entity declarations are refused outright.

    A first expat pass, in whatever encoding the document declares, stops at any DTD before
    an entity can expand; only then is the tree built.
    """
    raw = data.encode() if isinstance(data, str) else data
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("oversized XML")
    check = xml.parsers.expat.ParserCreate()
    check.StartDoctypeDeclHandler = _refuse_dtd
    check.EntityDeclHandler = _refuse_dtd
    try:
        check.Parse(raw, True)
    except xml.parsers.expat.ExpatError as exc:
        raise ValueError("malformed XML") from exc
    return ET.fromstring(raw)


def _local(el: ET.Element) -> str:
    return el.tag.rpartition("}")[2]


def _find(root: ET.Element, name: str) -> ET.Element | None:
    return next((el for el in root.iter() if _local(el) == name), None)


def _text(root: ET.Element, name: str) -> str:
    el = _find(root, name)
    return (el.text or "").strip() if el is not None else ""


def _split(url: str) -> SplitResult | None:
    """Parsed URL with a valid host and port, or None."""
    try:
        parts = urlsplit(url)
        _ = parts.port
    except ValueError:
        return None
    return parts if parts.hostname else None


def _identity(parts: SplitResult) -> tuple[str, str, int | None, str, str]:
    scheme = parts.scheme.lower()
    port = parts.port or DEFAULT_PORTS.get(scheme)
    return (scheme, (parts.hostname or "").lower(), port, parts.path, parts.query)


def _with_userinfo_of(parts: SplitResult, source: SplitResult) -> str:
    """A same-host profile URI with the credentials Protect paired the camera with, if any."""
    userinfo = source.netloc.rpartition("@")[0]
    netloc = f"{userinfo}@{parts.netloc}" if userinfo else parts.netloc
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _probe_device_service(host: str, timeout: float) -> str:
    """Unicast WS-Discovery probe of a literal IP; returns the first device service XAddr on ``host``."""
    family = socket.AF_INET6 if ipaddress.ip_address(host).version == 6 else socket.AF_INET
    with socket.socket(family, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        sock.sendto(_PROBE.format(id=uuid.uuid4()).encode(), (host, WS_DISCOVERY_PORT))
        data, _ = sock.recvfrom(65536)
    for addr in _text(_xml(data), "XAddrs").split():
        parts = _split(addr)
        if parts and parts.scheme == "http" and parts.hostname == host:
            return addr
    return ""


def parse_profiles(xml: bytes | str | ET.Element) -> list[tuple[str, int, int, int]]:
    """(token, width, height, fps) of each H.264 video profile in a GetProfiles response.

    fps is 0 when the profile has no FrameRateLimit.
    """
    root = xml if isinstance(xml, ET.Element) else _xml(xml)
    profiles = []
    for prof in (el for el in root.iter() if _local(el) == "Profiles"):
        token = prof.get("token")
        encoder = _find(prof, "VideoEncoderConfiguration")
        if not token or encoder is None or _text(encoder, "Encoding").upper() != "H264":
            continue
        try:
            width, height = int(_text(encoder, "Width")), int(_text(encoder, "Height"))
            fps = int(_text(encoder, "FrameRateLimit") or 0)
        except ValueError:
            continue
        if width > 0 and height > 0:
            profiles.append((token, width, height, fps))
    return profiles[:MAX_PROFILES]


async def _discover(stream_url: str, host: str, timeout: float) -> list[StreamProfile] | None:
    device = await asyncio.to_thread(_probe_device_service, host, timeout)
    if not device:
        return None
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:

        async def call(url: str, body: str) -> ET.Element:
            async with session.post(
                url,
                data=_SOAP.format(body=body),
                headers={"Content-Type": "application/soap+xml"},
                allow_redirects=False,
            ) as resp:
                resp.raise_for_status()
                body = bytearray()
                async for chunk in resp.content.iter_chunked(65536):
                    body += chunk
                    if len(body) > MAX_RESPONSE_BYTES:
                        raise ValueError("oversized ONVIF response")
                return _xml(bytes(body))

        caps = await call(
            device,
            '<GetCapabilities xmlns="http://www.onvif.org/ver10/device/wsdl"><Category>Media</Category></GetCapabilities>',
        )
        media_el = _find(caps, "Media")
        media = _text(media_el, "XAddr") if media_el is not None else ""
        media_parts = _split(media)
        if not media_parts or media_parts.scheme != "http" or media_parts.hostname != host:
            return None
        profiles_xml = await call(media, f'<GetProfiles xmlns="{_MEDIA}"/>')
        profiles = []
        for token, width, height, fps in parse_profiles(profiles_xml):
            uri_el = await call(
                media,
                f'<GetStreamUri xmlns="{_MEDIA}"><StreamSetup>'
                '<Stream xmlns="http://www.onvif.org/ver10/schema">RTP-Unicast</Stream>'
                '<Transport xmlns="http://www.onvif.org/ver10/schema"><Protocol>RTSP</Protocol></Transport>'
                f"</StreamSetup><ProfileToken>{escape(token)}</ProfileToken></GetStreamUri>",
            )
            parts = _split(_text(uri_el, "Uri"))
            if parts and parts.scheme in ("rtsp", "rtsps") and parts.hostname == host and "@" not in parts.netloc:
                profiles.append((parts, width, height, fps))
    paired = _split(stream_url)
    if paired is None or not any(_identity(p) == _identity(paired) for p, *_ in profiles):
        return None
    return [
        StreamProfile(stream_url if _identity(p) == _identity(paired) else _with_userinfo_of(p, paired), w, h, fps)
        for p, w, h, fps in profiles
    ]


async def discover_stream_profiles(stream_url: str, *, timeout: float = 2.0, deadline: float = 5.0) -> list[StreamProfile] | None:
    """H.264 profiles of the ONVIF device serving ``stream_url``, or None when unavailable.

    One profile must be ``stream_url`` itself (scheme, host, port, path and query, ignoring
    credentials), proving it is the paired camera; it keeps Protect's exact URL. Other profiles inherit
    Protect's credentials for that same host. Profile URIs carrying their own credentials are
    rejected. The whole exchange is bounded by ``deadline`` seconds.
    """
    parts = _split(stream_url)
    try:
        ipaddress.ip_address(parts.hostname if parts else "")
    except ValueError:
        return None  # Literal IP hosts only: no DNS resolution inside discovery
    assert parts is not None and parts.hostname
    try:
        return await asyncio.wait_for(_discover(stream_url, parts.hostname, timeout), deadline)
    except (OSError, TimeoutError, aiohttp.ClientError, ET.ParseError, ValueError):
        return None


def assign_channel_sources(profiles: list[StreamProfile], stream_url: str) -> dict[str, StreamProfile]:
    """Medium and Low sources: the largest profile within the channel's nominal size, else the smallest.

    High always carries the paired ``stream_url`` and is not assigned here.
    """
    assigned: dict[str, StreamProfile] = {}
    if not profiles:
        return assigned
    smallest = min(profiles, key=lambda p: (p.width * p.height, p.url != stream_url))
    for channel, (max_w, max_h) in CHANNEL_LIMITS.items():
        fitting = [p for p in profiles if p.width <= max_w and p.height <= max_h]
        assigned[channel] = max(fitting, key=lambda p: (p.width * p.height, p.url == stream_url)) if fitting else smallest
    return assigned
