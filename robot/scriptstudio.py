"""Read-only client for the Script Studio MCP server (film scripts, shots, start frames)."""
import json
import time
from pathlib import Path

import requests

URL = "https://scripts.verybyte.com/mcp"
_cache: dict = {}


def _key():
    for line in (Path(__file__).parent.parent / ".env").read_text().splitlines():
        if line.strip().startswith("SCRIPTSTUDIO_API_KEY"):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("SCRIPTSTUDIO_API_KEY not found in .env")


def call(tool, **args):
    r = requests.post(URL, timeout=60,
                      headers={"Authorization": f"Bearer {_key()}", "Accept": "application/json, text/event-stream"},
                      json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}})
    r.raise_for_status()
    text = r.text
    if text.lstrip().startswith(("event:", "data:")):
        text = [l[5:] for l in text.splitlines() if l.startswith("data:")][-1]
    d = json.loads(text)
    if "error" in d:
        raise RuntimeError(str(d["error"])[:300])
    c = d["result"].get("structuredContent") or d["result"]["content"][0]["text"]
    return json.loads(c) if isinstance(c, str) else c


def film(story: str):
    """Title, logline and shot list (with signed start-frame links) of one short. Cached for 30 minutes."""
    hit = _cache.get(story)
    if hit and time.time() - hit[0] < 1800:
        return hit[1]
    full = call("get_script", kind="short", id=story, part="full")["script"]
    takes = [t for t in call("list_takes", story=story)["takes"] if t.get("status") == "ready"]
    frames = {t["shot"]: t["url"] for t in takes if t["kind"] == "start_frame"}
    ends = {t["shot"]: t["url"] for t in takes if t["kind"] == "end_frame"}
    meta = full.get("meta", {})
    out = {"story": story, "title": meta.get("title"), "logline": meta.get("logline"), "shots": []}
    for n, s in enumerate(full["shots"]):
        cam = s.get("camera") or {}
        out["shots"].append({
            "id": s["id"], "scene": s.get("scene"), "shot_type": s.get("shot_type"), "duration_s": s.get("duration_s"),
            "action": s.get("action"), "qc": s.get("qc") or [], "risk": (s.get("generation") or {}).get("risk"),
            "camera": ", ".join(str(cam[k]) for k in ("angle", "movement", "blocking") if cam.get(k)),
            "characters": [c.get("character") for c in s.get("characters") or []],
            "start_frame": frames.get(s["id"]), "end_frame": ends.get(s["id"]), "n": n,
            "location": s.get("location")})
    _cache[story] = (time.time(), out)
    return out
