"""Discover a paired ONVIF camera's stream profiles (codec, resolution, frame rate, RTSP URI).

Protect pairs an ONVIF camera with a single ``streamUrl`` and its per-channel requests carry only
destinations, so the camera's other streams are found the way any ONVIF client finds them:
WS-Discovery probe of the stream host, then Media ``GetProfiles`` / ``GetStreamUri``. Only
unauthenticated devices and H.264 profiles (what the FLV relay copies) are used; anything missing,
malformed, slow or ambiguous returns ``None`` so the caller keeps relaying the pairing ``streamUrl``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import logging
import os
import re
import socket
import uuid
import xml.etree.ElementTree as ET
import xml.parsers.expat
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import SplitResult, unquote, urlsplit, urlunsplit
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
    '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">{header}<s:Body>{body}</s:Body></s:Envelope>'
)
_WSSE = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-"
_SECURITY = (
    '<s:Header><Security s:mustUnderstand="1" xmlns="' + _WSSE + 'wssecurity-secext-1.0.xsd">'
    "<UsernameToken><Username>{user}</Username>"
    '<Password Type="' + _WSSE + 'username-token-profile-1.0#PasswordDigest">{digest}</Password>'
    '<Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0'
    '#Base64Binary">{nonce}</Nonce>'
    '<Created xmlns="' + _WSSE + 'wssecurity-utility-1.0.xsd">{created}</Created>'
    "</UsernameToken></Security></s:Header>"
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


def security_header(username: str, password: str, clock_offset: timedelta = timedelta(0)) -> str:
    """ONVIF WS-Security UsernameToken (password digest); most cameras require it for GetProfiles.

    `clock_offset` (camera UTC minus ours) stamps it in the camera's time, since cameras reject
    a token whose creation time is far from their own clock.
    """
    if not username:
        return ""
    nonce = os.urandom(16)
    created = (datetime.now(UTC) + clock_offset).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    digest = hashlib.sha1(nonce + created.encode() + password.encode()).digest()
    return _SECURITY.format(
        user=escape(username),
        digest=base64.b64encode(digest).decode(),
        nonce=base64.b64encode(nonce).decode(),
        created=created,
    )


_DIGEST_PARAM_RE = re.compile(r'(\w+)\s*=\s*(?:"([^"]*)"|([^,\s]+))')


def digest_authorization(
    challenges: list[str], *, method: str, uri: str, username: str, password: str, nc: int = 1
) -> str | None:
    """RFC 7616 Digest Authorization for the first usable WWW-Authenticate challenge (from upstream #294).

    For cameras that refuse WS-Security and want HTTP Digest instead. Basic is never sent over plain HTTP.
    """
    for challenge in challenges:
        if not challenge.strip().lower().startswith("digest "):
            continue
        params = {
            m.group(1).lower(): m.group(2) if m.group(2) is not None else m.group(3)
            for m in _DIGEST_PARAM_RE.finditer(challenge.strip()[7:])
        }
        realm, nonce = params.get("realm"), params.get("nonce")
        algo = params.get("algorithm", "MD5").upper()
        hasher = {"MD5": hashlib.md5, "MD5-SESS": hashlib.md5, "SHA-256": hashlib.sha256,
                  "SHA-256-SESS": hashlib.sha256}.get(algo)
        if realm is None or nonce is None or hasher is None:
            continue

        def h(value: str, _hasher=hasher) -> str:
            return _hasher(value.encode()).hexdigest()

        cnonce = os.urandom(8).hex()
        ha1 = h(f"{username}:{realm}:{password}")
        if algo.endswith("-SESS"):
            ha1 = h(f"{ha1}:{nonce}:{cnonce}")
        ha2 = h(f"{method}:{uri}")
        qops = [q.strip() for q in params.get("qop", "").split(",") if q.strip()]
        if "auth" in qops:
            response = h(f"{ha1}:{nonce}:{nc:08x}:{cnonce}:auth:{ha2}")
            qop_part = f', qop=auth, nc={nc:08x}, cnonce="{cnonce}"'
        elif not qops:
            response, qop_part = h(f"{ha1}:{nonce}:{ha2}"), ""
        else:
            continue
        opaque = f', opaque="{params["opaque"]}"' if params.get("opaque") else ""
        algo_part = f", algorithm={algo}" if "algorithm" in params else ""
        return (
            f'Digest username="{username}", realm="{realm}", nonce="{nonce}", '
            f'uri="{uri}", response="{response}"{qop_part}{opaque}{algo_part}'
        )
    return None


def parse_device_time(root: ET.Element) -> datetime | None:
    """The UTC time in a GetSystemDateAndTime response, or None."""
    utc = _find(root, "UTCDateTime")
    if utc is None:
        return None
    try:
        date_el, time_el = _find(utc, "Date"), _find(utc, "Time")
        if date_el is None or time_el is None:
            return None
        y, mo, d = (int(_text(date_el, k)) for k in ("Year", "Month", "Day"))
        h, mi, sec = (int(_text(time_el, k)) for k in ("Hour", "Minute", "Second"))
        return datetime(y, mo, d, h, mi, sec, tzinfo=UTC)
    except ValueError:
        return None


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
    # Sign with the credentials Protect paired the camera with (the ONVIF login on most cameras)
    paired_parts = urlsplit(stream_url)
    username, password = unquote(paired_parts.username or ""), unquote(paired_parts.password or "")
    clock_offset = timedelta(0)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:

        nonce_count = 0

        async def post(url: str, data: str, authorization: str = "") -> tuple[int, list[str], bytes]:
            headers = {"Content-Type": "application/soap+xml"}
            if authorization:
                headers["Authorization"] = authorization
            async with session.post(url, data=data, headers=headers, allow_redirects=False) as resp:
                content = bytearray()
                async for chunk in resp.content.iter_chunked(65536):
                    content += chunk
                    if len(content) > MAX_RESPONSE_BYTES:
                        raise ValueError("oversized ONVIF response")
                return resp.status, resp.headers.getall("WWW-Authenticate", []), bytes(content)

        async def call(url: str, body: str, *, signed: bool = True) -> ET.Element:
            nonlocal nonce_count
            header = security_header(username, password, clock_offset) if signed else ""
            status, _, content = await post(url, _SOAP.format(header=header, body=body))
            if status in (400, 401, 403, 500) and signed and username:
                # Some cameras refuse WS-Security and want HTTP Digest: fetch the challenge, answer it.
                plain = _SOAP.format(header="", body=body)
                status, challenges, content = await post(url, plain)
                parts = urlsplit(url)
                nonce_count += 1
                authorization = digest_authorization(
                    challenges, method="POST", uri=parts.path + (f"?{parts.query}" if parts.query else ""),
                    username=username, password=password, nc=nonce_count,
                ) if status == 401 else None
                if authorization:
                    status, _, content = await post(url, plain, authorization)
            if status >= 400:
                raise ValueError(f"ONVIF request failed with HTTP {status}")
            return _xml(content)

        if username:
            try:
                device_time = parse_device_time(
                    await call(device, '<GetSystemDateAndTime xmlns="http://www.onvif.org/ver10/device/wsdl"/>', signed=False)
                )
            except (OSError, TimeoutError, aiohttp.ClientError, ET.ParseError, ValueError):
                device_time = None
            if device_time is not None:
                clock_offset = device_time - datetime.now(UTC)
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
