"""RTSP Camera Connectivity & Path Diagnostic Tool.

Reads the target RTSP URL from the RTSP_URL environment variable, or prompts
interactively for the password without hardcoding or logging credentials.
"""

import getpass
import hashlib
import os
import re
import socket
import subprocess
import sys
import time
from urllib.parse import quote, unquote, urlparse

DEFAULT_HOST = "192.168.1.81"
DEFAULT_PORT = 554
DEFAULT_USER = "admin"
DEFAULT_PATH = "/video/live?channel=1&subtype=0&unicast=true&proto=Onvif"

COMMON_PATHS = [
    "/video/live?channel=1&subtype=0&unicast=true&proto=Onvif",
    "/video/live?channel=1&subtype=1&unicast=true&proto=Onvif",
    "/cam/realmonitor?channel=1&subtype=0",
    "/cam/realmonitor?channel=1&subtype=1",
    "/Streaming/Channels/101",
    "/Streaming/Channels/102",
    "/stream1",
    "/live",
    "/h264/ch1/main/av_stream",
]

TIMEOUT_SECONDS = 10


def encode_rtsp_url(raw_url: str) -> str:
    """URL-encode special characters in the RTSP username/password userinfo."""
    if not raw_url or "://" not in raw_url:
        return raw_url
    scheme, rest = raw_url.split("://", 1)
    if "/" in rest:
        authority, path_part = rest.split("/", 1)
        path_part = "/" + path_part
    else:
        authority, path_part = rest, ""
    if "@" not in authority:
        return raw_url
    userinfo, hostport = authority.rsplit("@", 1)
    if ":" in userinfo:
        username, password = userinfo.split(":", 1)
        return (
            f"{scheme}://{quote(unquote(username), safe='')}:"
            f"{quote(unquote(password), safe='')}@{hostport}{path_part}"
        )
    return f"{scheme}://{quote(unquote(userinfo), safe='')}@{hostport}{path_part}"


def parse_rtsp_components(raw_url: str) -> tuple[str, int, str, str, str]:
    """Extract (host, port, username, password, path_and_query) from an RTSP URL."""
    if "://" not in raw_url:
        return DEFAULT_HOST, DEFAULT_PORT, DEFAULT_USER, "", DEFAULT_PATH
    _, rest = raw_url.split("://", 1)
    if "/" in rest:
        authority, path_part = rest.split("/", 1)
        path_and_query = "/" + path_part
    else:
        authority, path_and_query = rest, DEFAULT_PATH

    username = DEFAULT_USER
    password = ""
    hostport = authority
    if "@" in authority:
        userinfo, hostport = authority.rsplit("@", 1)
        if ":" in userinfo:
            u, p = userinfo.split(":", 1)
            username = unquote(u) or DEFAULT_USER
            password = unquote(p)
        else:
            username = unquote(userinfo) or DEFAULT_USER

    parsed = urlparse(f"rtsp://{hostport}")
    host = parsed.hostname or DEFAULT_HOST
    port = parsed.port or DEFAULT_PORT
    return host, port, username, password, path_and_query


def build_rtsp_url(host: str, port: int, username: str, password: str, path: str) -> str:
    enc_user = quote(username, safe="")
    if password:
        enc_pass = quote(password, safe="")
        auth = f"{enc_user}:{enc_pass}@"
    else:
        auth = f"{enc_user}@" if enc_user else ""
    if not path.startswith("/"):
        path = "/" + path
    return f"rtsp://{auth}{host}:{port}{path}"


def mask_secrets(text: str, secrets: list[str]) -> str:
    """Replace any password variants and RTSP password substrings with ****."""
    masked = text
    for sec in secrets:
        if sec:
            masked = masked.replace(sec, "****")
    masked = re.sub(r"(rtsp://[^:/\s@]+:)([^@\s]+)(@)", r"\1****\3", masked)
    return masked


def check_tcp_port(host: str, port: int, timeout: float = 4.0) -> tuple[bool, str]:
    """Test TCP connectivity to host:port and return (reachable, detail)."""
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            ms = int((time.perf_counter() - t0) * 1000)
            return True, f"OPEN (connected in {ms} ms)"
    except socket.timeout:
        return False, f"TIMEOUT after {timeout:.0f}s (host unreachable, wrong IP, firewall, or camera off)"
    except ConnectionRefusedError:
        return False, "CLOSED / REFUSED (host responded, but nothing listening on this port)"
    except OSError as exc:
        return False, f"ERROR ({exc.__class__.__name__}: {exc})"


def probe_rtsp_protocol(
    host: str, port: int, username: str, password: str, path: str, timeout: float = 4.0
) -> tuple[str | None, str]:
    """Send raw RTSP OPTIONS and DESCRIBE to inspect exact RTSP status codes."""
    url = f"rtsp://{host}:{port}{path}"
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)

            def send_req(method: str, cseq: int, auth_header: str = "") -> str:
                req = f"{method} {url} RTSP/1.0\r\nCSeq: {cseq}\r\nUser-Agent: camera_test\r\n"
                if auth_header:
                    req += f"Authorization: {auth_header}\r\n"
                req += "\r\n"
                sock.sendall(req.encode("ascii"))
                chunks: list[bytes] = []
                while True:
                    data = sock.recv(4096)
                    if not data:
                        break
                    chunks.append(data)
                    joined = b"".join(chunks).decode("utf-8", errors="replace")
                    if "\r\n\r\n" in joined:
                        return joined
                return b"".join(chunks).decode("utf-8", errors="replace")

            opt_resp = send_req("OPTIONS", 1)
            opt_line = opt_resp.splitlines()[0] if opt_resp.splitlines() else "No RTSP response"

            desc_resp = send_req("DESCRIBE", 2)
            desc_line = desc_resp.splitlines()[0] if desc_resp.splitlines() else "No DESCRIBE response"

            if "401 " in desc_line and password:
                # Attempt Digest auth if challenged
                m_realm = re.search(r'realm="([^"]+)"', desc_resp, re.IGNORECASE)
                m_nonce = re.search(r'nonce="([^"]+)"', desc_resp, re.IGNORECASE)
                if m_realm and m_nonce:
                    realm = m_realm.group(1)
                    nonce = m_nonce.group(1)
                    ha1 = hashlib.md5(f"{username}:{realm}:{password}".encode()).hexdigest()
                    ha2 = hashlib.md5(f"DESCRIBE:{url}".encode()).hexdigest()
                    resp_hash = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()
                    auth = (
                        f'Digest username="{username}", realm="{realm}", '
                        f'nonce="{nonce}", uri="{url}", response="{resp_hash}"'
                    )
                    desc_resp = send_req("DESCRIBE", 3, auth)
                    desc_line = (
                        desc_resp.splitlines()[0] if desc_resp.splitlines() else "No DESCRIBE response"
                    )
                elif "Basic" in desc_resp:
                    import base64

                    tok = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
                    desc_resp = send_req("DESCRIBE", 3, f"Basic {tok}")
                    desc_line = (
                        desc_resp.splitlines()[0] if desc_resp.splitlines() else "No DESCRIBE response"
                    )

            return desc_line, f"OPTIONS -> {opt_line} | DESCRIBE -> {desc_line}"
    except Exception as exc:
        return None, f"RTSP handshake probe failed: {exc.__class__.__name__}: {exc}"


def probe_opencv_stream(
    rtsp_url: str, transport: str, secrets: list[str], timeout_sec: int = TIMEOUT_SECONDS
) -> dict[str, object]:
    """Run an isolated OpenCV CAP_FFMPEG probe so transport env and stderr are clean."""
    child_code = """
import os, sys, time
transport = sys.argv[1]
url = sys.argv[2]
timeout_ms = int(sys.argv[3]) * 1000
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}"
os.environ["OPENCV_FFMPEG_DEBUG"] = "1"
import cv2

params = []
if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
    params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms])
if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
    params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms])

t0 = time.perf_counter()
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(url, cv2.CAP_FFMPEG)
opened = bool(cap.isOpened())
frame_read = False
shape_str = ""
if opened:
    ret, frame = cap.read()
    if ret and frame is not None and frame.size > 0:
        frame_read = True
        h, w = frame.shape[:2]
        shape_str = f"{w}x{h}"
cap.release()
elapsed = time.perf_counter() - t0
print(f"RESULT|{int(opened)}|{int(frame_read)}|{shape_str}|{elapsed:.2f}")
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", child_code, transport, rtsp_url, str(timeout_sec)],
            capture_output=True,
            text=True,
            timeout=timeout_sec + 8,
        )
    except subprocess.TimeoutExpired:
        return {
            "opened": False,
            "frame_read": False,
            "shape": "",
            "elapsed": float(timeout_sec),
            "error": f"Hard timeout after {timeout_sec}s",
        }

    opened = False
    frame_read = False
    shape = ""
    elapsed = 0.0
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT|"):
            parts = line.split("|")
            opened = parts[1] == "1"
            frame_read = parts[2] == "1"
            shape = parts[3]
            elapsed = float(parts[4])

    stderr_lines = [
        mask_secrets(ln.strip(), secrets)
        for ln in proc.stderr.splitlines()
        if ln.strip()
    ]
    error_reason = " | ".join(stderr_lines[-3:]) if stderr_lines else ""
    if not frame_read and not error_reason:
        error_reason = "Opened stream but failed to decode a frame" if opened else "Failed to open RTSP stream"

    return {
        "opened": opened,
        "frame_read": frame_read,
        "shape": shape,
        "elapsed": elapsed,
        "error": error_reason,
    }


def main() -> int:
    print("=" * 72)
    print("RTSP Camera Connection Diagnostic")
    print("=" * 72)

    raw_env_url = os.environ.get("RTSP_URL", "").strip()
    if raw_env_url:
        host, port, username, password, initial_path = parse_rtsp_components(raw_env_url)
        source_desc = "RTSP_URL environment variable"
    else:
        host, port, username, password, initial_path = (
            DEFAULT_HOST,
            DEFAULT_PORT,
            DEFAULT_USER,
            "",
            DEFAULT_PATH,
        )
        source_desc = "default target (RTSP_URL not set)"

    print(f"Target host: {host} (RTSP port {port}, user '{username}', source: {source_desc})")

    # 1. TCP Connectivity tests (ports 554 and 80)
    print("\n[1] TCP Connectivity Check")
    p554_ok, p554_msg = check_tcp_port(host, 554, timeout=4.0)
    p80_ok, p80_msg = check_tcp_port(host, 80, timeout=4.0)
    print(f"  - {host}:554 (RTSP) -> {p554_msg}")
    print(f"  - {host}:80  (HTTP) -> {p80_msg}")

    if port != 554:
        custom_ok, custom_msg = check_tcp_port(host, port, timeout=4.0)
        print(f"  - {host}:{port} (Custom RTSP) -> {custom_msg}")
    else:
        custom_ok = p554_ok

    if not custom_ok:
        print("\n" + "=" * 72)
        print("SUMMARY")
        print("=" * 72)
        if "REFUSED" in p554_msg:
            print(f"Diagnosis: PORT CLOSED — {host} is reachable, but port {port} refused the connection.")
            print("Check that RTSP / ONVIF is enabled in the camera's web/app settings and uses port 554.")
        else:
            print(f"Diagnosis: NETWORK UNREACHABLE — cannot reach {host}:{port}.")
            print("Likely causes: wrong camera IP, PC and camera are on different WiFi/subnets/VLANs,")
            print("camera is powered off, or Windows/router firewall is blocking the connection.")
        return 2

    # Prompt for password interactively if not supplied via RTSP_URL
    if not password:
        if sys.stdin.isatty():
            print()
            password = getpass.getpass(
                f"Enter camera password for {username}@{host} (leave blank to skip auth tests): "
            )
        else:
            print(
                "\n[!] RTSP_URL is not set and no interactive terminal is available for password input."
            )
            print(
                "    Set RTSP_URL in your environment or run `python camera_test.py` in a terminal to enter the password."
            )
            _, probe_msg = probe_rtsp_protocol(host, port, username, "", initial_path)
            print(f"    Unauthenticated RTSP probe: {probe_msg}")
            print("\n" + "=" * 72)
            print("SUMMARY")
            print("=" * 72)
            print(
                f"TCP port {port} on {host} is OPEN, but credentials are required to test RTSP streams."
            )
            print("Run again with RTSP_URL set or enter the password at the interactive prompt.")
            return 1

    secrets = [password, quote(password, safe="")]
    initial_url = build_rtsp_url(host, port, username, password, initial_path)

    # 2. Transport tests (TCP vs UDP) on configured URL
    print(f"\n[2] OpenCV CAP_FFMPEG Transport Check on {mask_secrets(initial_url, secrets)}")
    _, rtsp_probe_msg = probe_rtsp_protocol(host, port, username, password, initial_path)
    print(f"  - RTSP protocol probe: {rtsp_probe_msg}")

    working_url: str | None = None
    working_transport: str | None = None
    working_shape: str = ""
    saw_auth_error = "401" in rtsp_probe_msg

    for transport in ("tcp", "udp"):
        res = probe_opencv_stream(initial_url, transport, secrets, TIMEOUT_SECONDS)
        status = (
            f"SUCCESS (opened={res['opened']}, frame_read={res['frame_read']}, size={res['shape']}, {res['elapsed']:.2f}s)"
            if res["frame_read"]
            else f"FAILED (opened={res['opened']}, frame_read={res['frame_read']}, {res['elapsed']:.2f}s) -> {res['error']}"
        )
        print(f"  - rtsp_transport;{transport}: {status}")
        if "401" in str(res["error"]) or "Unauthorized" in str(res["error"]):
            saw_auth_error = True
        if res["frame_read"] and working_url is None:
            working_url = initial_url
            working_transport = transport
            working_shape = str(res["shape"])

    # 3. Common RTSP path scan
    print("\n[3] Testing Common RTSP Paths")
    paths_to_test = list(COMMON_PATHS)
    if initial_path not in paths_to_test:
        paths_to_test.insert(0, initial_path)

    path_results: list[tuple[str, str, bool, str]] = []
    for path in paths_to_test:
        test_url = build_rtsp_url(host, port, username, password, path)
        masked_u = mask_secrets(test_url, secrets)
        matched_this_path = False
        for transport in ("tcp", "udp"):
            res = probe_opencv_stream(test_url, transport, secrets, TIMEOUT_SECONDS)
            if "401" in str(res["error"]) or "Unauthorized" in str(res["error"]):
                saw_auth_error = True
            if res["frame_read"]:
                print(
                    f"  [OK]   {path} (transport={transport}, opened=True, frame_read=True, size={res['shape']}, {res['elapsed']:.2f}s)"
                )
                path_results.append((path, transport, True, str(res["shape"])))
                matched_this_path = True
                if working_url is None:
                    working_url = test_url
                    working_transport = transport
                    working_shape = str(res["shape"])
                break
            else:
                print(
                    f"  [FAIL] {path} ({transport}) -> opened={res['opened']}, frame_read=False | {res['error']}"
                )
        if not matched_this_path:
            path_results.append((path, "tcp/udp", False, ""))

    # 4. Summary
    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"Port 554: {p554_msg}")
    print(f"Port 80:  {p80_msg}")
    if working_url and working_transport:
        print(f"WORKING STREAM FOUND:")
        print(f"  URL:       {mask_secrets(working_url, secrets)}")
        print(f"  Transport: rtsp_transport;{working_transport}")
        print(f"  Size:      {working_shape}")
    else:
        if saw_auth_error:
            print("Most likely reason: WRONG CREDENTIALS (camera returned 401 Unauthorized).")
            print("Double-check username/password and ensure special characters are valid.")
        else:
            print("Most likely reason: WRONG PATH or STREAM CODEC/PROTOCOL MISMATCH.")
            print(
                "Port 554 is open, so the camera is reachable, but none of the common RTSP paths returned a video frame."
            )
            print("Check the camera's web UI or ONVIF Device Manager for its exact RTSP URI.")
    return 0 if working_url else 1


if __name__ == "__main__":
    raise SystemExit(main())
