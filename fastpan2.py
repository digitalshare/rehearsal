"""Minimal FastPAN2 client (Reactor Generations API).

    python fastpan2.py "prompt" [--seconds 5] [--seed 42] [--image start.png] [--out runs/name]
"""
import argparse
import json
import mimetypes
import os
import time
from pathlib import Path

import requests

BASE = "https://api.reactor.inc"
MODEL = "reactor/fast-pan2"


def _headers():
    return {"Authorization": f"Bearer {os.environ['REACTOR_API_KEY']}"}


def upload(path):
    """Upload a still image, return its file_id."""
    path = Path(path)
    data = path.read_bytes()
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    r = requests.post(f"{BASE}/files", headers=_headers(),
                      json={"name": path.name, "size": len(data), "mime_type": mime}, timeout=30)
    r.raise_for_status()
    f = r.json()
    requests.put(f["presigned_url"], headers={"Content-Type": mime}, data=data, timeout=120).raise_for_status()
    return f["file_id"]


def submit(prompt, seconds=5, seed=1000, starting_frame=None, prompt_mode=None):
    """Start a generation. starting_frame is a file_id from upload()."""
    inp = {"prompt": prompt, "seconds": seconds, "seed": seed}
    if starting_frame:
        inp["starting_frame"] = starting_frame
    if prompt_mode:
        inp["prompt_mode"] = prompt_mode
    body = {"model": MODEL, "input": inp}
    for _ in range(12):  # 429 = rate limit (10/min, shared by every project on this key) or no capacity
        r = requests.post(f"{BASE}/generations", headers=_headers(), json=body, timeout=60)
        if r.status_code != 429:
            break
        time.sleep(float(r.headers.get("Retry-After", 10)))
    if not r.ok:
        raise RuntimeError(f"create {r.status_code}: {r.text}")
    return r.json()


def wait_for(gen, on_status=None):
    retry = 5.0
    while gen["status"] in ("queued", "running"):
        time.sleep(retry)
        r = requests.get(f"{BASE}/generations/{gen['id']}", headers=_headers(), timeout=30)
        retry = float(r.headers.get("Retry-After", 5))
        if r.status_code in (429, 503):
            continue
        r.raise_for_status()
        gen = r.json()
        if on_status:
            on_status(gen["status"])
    if gen["status"] != "succeeded":
        raise RuntimeError(f"generation {gen['id']} {gen['status']}: {gen.get('error')}")
    return gen


def download(gen, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for f in gen["files"]:
        r = requests.get(f["url"], timeout=300)
        r.raise_for_status()
        (folder / f["name"]).write_bytes(r.content)
    return folder


def read_clip(folder):
    result = json.loads((Path(folder) / "result.json").read_text())
    return next(m for m in result["messages"] if m["type"] == "clip_generated")["data"]["clip"]


def frames(mp4, n=6, width=768):
    """Extract n evenly spaced JPEG frames (bytes) from a clip, for a vision model. Needs ffmpeg."""
    import subprocess
    import tempfile
    dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)]))
    out = []
    with tempfile.TemporaryDirectory() as d:
        for i in range(n):
            t = dur * i / (n - 1) * 0.98 if n > 1 else 0
            f = f"{d}/{i}.jpg"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(mp4),
                            "-frames:v", "1", "-vf", f"scale={width}:-1", f], check=True)
            out.append(Path(f).read_bytes())
    return out


def generate(prompt, out, seconds=5, seed=1000, image=None, prompt_mode=None):
    """Upload (optional) image, generate one clip, download it. Returns (folder, timings)."""
    t0 = time.time()
    fid = upload(image) if image else None
    gen = submit(prompt, seconds, seed, fid, prompt_mode)
    print("generation id:", gen["id"], flush=True)
    t1 = time.time()
    seen = {}
    gen = wait_for(gen, lambda s: seen.setdefault(s, time.time() - t1))
    t2 = time.time()
    folder = download(gen, out)
    (folder / "generation.json").write_text(json.dumps(gen, indent=1))
    return folder, {"submit_s": round(t1 - t0, 1), "generate_s": round(t2 - t1, 1),
                    "download_s": round(time.time() - t2, 1), "first_seen": seen}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--seconds", type=int, default=5)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--image")
    p.add_argument("--mode", choices=["rewrite", "raw"])
    p.add_argument("--out", default="runs/test")
    a = p.parse_args()
    folder, timings = generate(a.prompt, a.out, a.seconds, a.seed, a.image, a.mode)
    clip = read_clip(folder)
    print("timings:", timings)
    print("rewrite_status:", clip.get("rewrite_status"), "| frames:", clip.get("frames"))
    print("caption:", clip.get("caption"))
    print("saved to", folder)
