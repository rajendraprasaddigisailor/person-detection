"""Standalone Telegram Bot API connectivity, text, and snapshot photo verification script."""

import glob
import os
import re
import sys

import requests
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")
SNAPSHOTS_DIR = os.path.join(BASE_DIR, "snapshots")

EXPECTED_TEST_TEXT = (
    "\u2705 OFFICE SECURITY SYSTEM\n"
    "Telegram connection successful!\n"
    "Bot: @prasad4563_bot\n"
    "Status: TEST SUCCESSFUL"
)


def mask_sensitive(text: str, token: str = "", chat_id: str = "") -> str:
    """Redact bot tokens, API URLs, and chat IDs from console output."""
    out = str(text or "")
    if token:
        out = out.replace(token, "***")
    if chat_id:
        out = out.replace(chat_id, "***")
    return re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot***", out)


def is_valid_token(token: str) -> bool:
    if not token:
        return False
    upper = token.strip().upper()
    if upper in ("YOUR_NEW_BOT_TOKEN", "YOUR_BOT_TOKEN", "REPLACE_ME") or upper.startswith("YOUR_"):
        return False
    return True


def find_latest_snapshot() -> str | None:
    if not os.path.isdir(SNAPSHOTS_DIR):
        return None
    patterns = [
        os.path.join(SNAPSHOTS_DIR, "alert_*.jpg"),
        os.path.join(SNAPSHOTS_DIR, "*.jpg"),
        os.path.join(SNAPSHOTS_DIR, "*.jpeg"),
        os.path.join(SNAPSHOTS_DIR, "*.png"),
    ]
    candidates: list[str] = []
    for pat in patterns:
        candidates.extend(glob.glob(pat))
    candidates = [p for p in set(candidates) if os.path.isfile(p)]
    if not candidates:
        return None
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def main() -> int:
    load_dotenv(ENV_PATH)

    token = (
        os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        or os.environ.get("TELEGRAM_TOKEN", "").strip()
    )
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    print("=== Office Security Telegram Verification ===")
    print(f".env present: {os.path.isfile(ENV_PATH)}")
    print(f"TELEGRAM_CHAT_ID configured: {bool(chat_id)}")

    if not is_valid_token(token):
        print(
            "FAIL: TELEGRAM_BOT_TOKEN is missing or still a placeholder in .env.\n"
            "Save TELEGRAM_BOT_TOKEN=<your_bot_token> and TELEGRAM_CHAT_ID=<your_chat_id> in .env, "
            "then re-run telegram_test.py."
        )
        return 1

    if not chat_id:
        print("FAIL: TELEGRAM_CHAT_ID is missing in .env.")
        return 1

    api_base = f"https://api.telegram.org/bot{token}"

    # 1. Connectivity check (getMe)
    try:
        r_me = requests.get(f"{api_base}/getMe", timeout=15)
        me_json = r_me.json() if r_me.content else {}
    except Exception as exc:
        print(f"FAIL: Telegram getMe network error: {mask_sensitive(str(exc), token, chat_id)}")
        return 1

    if not (r_me.ok and isinstance(me_json, dict) and me_json.get("ok") is True):
        desc = me_json.get("description", f"HTTP {r_me.status_code}") if isinstance(me_json, dict) else f"HTTP {r_me.status_code}"
        print(f"FAIL: Telegram getMe failed: {mask_sensitive(str(desc), token, chat_id)}")
        return 1

    bot_info = me_json.get("result") or {}
    bot_username = bot_info.get("username", "unknown")
    print(f"OK: API Connected (bot=@{bot_username})")

    # 2. Send test text message
    text_ok = False
    try:
        r_txt = requests.post(
            f"{api_base}/sendMessage",
            data={"chat_id": chat_id, "text": EXPECTED_TEST_TEXT},
            timeout=15,
        )
        txt_json = r_txt.json() if r_txt.content else {}
        if r_txt.ok and isinstance(txt_json, dict) and txt_json.get("ok") is True:
            msg_id = (txt_json.get("result") or {}).get("message_id")
            print(f"OK: Text message delivered (message_id={msg_id})")
            text_ok = True
        else:
            desc = txt_json.get("description", f"HTTP {r_txt.status_code}") if isinstance(txt_json, dict) else f"HTTP {r_txt.status_code}"
            print(f"FAIL: Text message failed: {mask_sensitive(str(desc), token, chat_id)}")
    except Exception as exc:
        print(f"FAIL: Text message network error: {mask_sensitive(str(exc), token, chat_id)}")

    # 3. Send existing snapshot photo if available
    photo_ok = False
    snap_path = find_latest_snapshot()
    if snap_path is None:
        print("SKIP: No existing snapshot found in snapshots/ to test photo delivery.")
        return 0 if text_ok else 1

    print(f"Using snapshot file: {os.path.basename(snap_path)}")
    photo_caption = (
        "\U0001F4F7 OFFICE SECURITY SYSTEM - SNAPSHOT TEST\n"
        f"Bot: @{bot_username}\n"
        "Status: PHOTO TEST SUCCESSFUL"
    )
    try:
        with open(snap_path, "rb") as photo_file:
            r_photo = requests.post(
                f"{api_base}/sendPhoto",
                data={"chat_id": chat_id, "caption": photo_caption},
                files={"photo": (os.path.basename(snap_path), photo_file, "image/jpeg")},
                timeout=15,
            )
        photo_json = r_photo.json() if r_photo.content else {}
        if r_photo.ok and isinstance(photo_json, dict) and photo_json.get("ok") is True:
            msg_id = (photo_json.get("result") or {}).get("message_id")
            print(f"OK: Snapshot photo delivered (message_id={msg_id})")
            photo_ok = True
        else:
            desc = photo_json.get("description", f"HTTP {r_photo.status_code}") if isinstance(photo_json, dict) else f"HTTP {r_photo.status_code}"
            print(f"FAIL: Snapshot photo failed: {mask_sensitive(str(desc), token, chat_id)}")
    except Exception as exc:
        print(f"FAIL: Snapshot photo network error: {mask_sensitive(str(exc), token, chat_id)}")

    print("=== Summary ===")
    print(f"Connectivity: OK (@{bot_username})")
    print(f"Text Delivery: {'SUCCEEDED' if text_ok else 'FAILED'}")
    print(f"Photo Delivery: {'SUCCEEDED' if photo_ok else 'FAILED'}")
    return 0 if (text_ok and photo_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
