"""Rehearsal: a humanoid robot imagines each next action with FastPAN2 before it moves.
Winning branches become the verified plan; every rejected or deliberately-failed branch becomes labelled data.

    source ~/.zprofile; ../.venv/bin/python server.py   ->  http://localhost:8004
"""
import base64
import io
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import requests
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import fastpan2  # noqa: E402
import scriptstudio  # noqa: E402

RUNS = HERE / "runs"
SEEDS = HERE / "seed"
RUNS.mkdir(exist_ok=True)
LLM = "claude-sonnet-5-5"
SECONDS = 5
N_CAND = 3

claude = anthropic.Anthropic()
gen_slots = threading.Semaphore(3)        # Reactor burst limit
pool = ThreadPoolExecutor(max_workers=8)
jobs: dict[str, dict] = {}
lock = threading.Lock()


# ---------- helpers ----------

def save(job):
    with lock:
        (RUNS / job["id"] / "job.json").write_text(json.dumps(job, indent=1))


def img_block(data: bytes, mime=None):
    mime = mime or ("image/png" if data[:4] == b"\x89PNG" else "image/jpeg")
    return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": base64.b64encode(data).decode()}}


def ask_json(content, system, max_tokens=4000, tries=3):
    """Ask Claude for JSON; the reply is occasionally malformed, so retry before giving up."""
    for n in range(tries):
        try:
            return _ask_json(content, system, max_tokens)
        except (ValueError, KeyError):
            if n == tries - 1:
                raise


def _ask_json(content, system, max_tokens):
    msg = claude.messages.create(model=LLM, max_tokens=max_tokens, system=system,
                                 messages=[{"role": "user", "content": content}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min(i for i in (text.find("{"), text.find("[")) if i >= 0)
    return json.JSONDecoder().raw_decode(text[start:])[0]


def to_jpeg(src: Path, out: Path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf",
                    "scale=1248:704:force_original_aspect_ratio=increase,crop=1248:704", "-frames:v", "1",
                    "-q:v", "2", str(out)], check=True)
    return out


def abs_path(url: str) -> Path:
    return HERE / url.lstrip("/")


# ---------- LLM steps ----------

PROMPT_RULES = """Each video prompt is sent to a world model that simulates the next 5 seconds from the photo.
A prompt must: describe only what happens next (the photo already fixes the scene); name the robot and objects
as they appear in the photo; contain ONE action with a clear visible ending that fits in 5 seconds (a walk of a
few steps, a reach, a pick, a place, a push, a turn); say what the camera does, normally "The camera stays still."
(use a slow follow only if the robot must leave the frame)."""

PROPOSE_SYS = f"""You are the planner for a humanoid robot working in a real environment (shop, warehouse, factory).
You see the robot's current situation and a goal. Propose {N_CAND} genuinely different candidate NEXT actions
(different approach, object order, hand, or route), each one small step toward the goal.
{PROMPT_RULES}
Return JSON only: {{"constraints": [max 3 safety rules for this scene that a camera can verify, e.g. "the bottle stays upright", "the robot does not touch the shelf"],
"candidates": [{{"title": 3-6 words, "prompt": video prompt, "expected": the one essential visible result, in one plain
sentence with no manner details (say "the robot is holding the box off the floor", not how level, how high or with
which grip)}}]}}
Every candidate must move the goal forward; do not propose an action that works around the goal (for example sliding
an object that the goal says to lift)."""

FAIL_SYS = f"""You design counterfactual failure rollouts for training humanoid-robot failure detectors.
You see the situation and the action the robot intends. Write distinct, realistic ways this action goes wrong
(drops the object, misses the grasp, bumps a shelf or cart, loses balance, wrong item, knocks a neighbour over...),
each clearly visible on camera.
{PROMPT_RULES}
Return JSON only: a list of {{"mode": short_snake_case, "title": 3-6 words, "prompt": video prompt,
"expected": one sentence a checker should see}}"""

JUDGE_SYS = """You are a strict reviewer of simulated robot/film video. You see frames in time order across one
5-second clip (times given) and a numbered checklist. Judge every item on its own, from what is VISIBLE across all
frames (not only the last one: simulated end states can fade).
Be strict: an item passes only if you can point to the frames that show it. If it is not clearly visible, it fails.
Never excuse a missing item as a minor deviation. Use null only for a rule that video cannot show at all, or a
conditional rule whose condition never arises in this clip (e.g. "while turning" when nothing turns).
Return JSON only:
{"checks": [{"n": item number, "pass": true|false|null, "note": short evidence with times, or what is missing}],
 "outcome": "success"|"failure"|"unclear", "observed_mode": short_snake_case ("nominal" for a clean success),
 "plausible": bool, "progress": 0-1, "goal_reached": bool, "confidence": 0-1, "key_moment_sec": number,
 "summary": one sentence on what actually happens, "issues": one sentence on physics/visual glitches, or ""}
- "outcome" describes what physically happened, whatever was intended: a scripted failure that plays out is "failure".
- "plausible": false if objects or limbs teleport, vanish, merge, pass through each other, or a character morphs.
- "progress": how far the overall goal has advanced by the end of the clip. "goal_reached": the whole goal is done."""

EDIT_SYS = """You edit structured video captions for the FastPAN2 world model. You receive a caption (JSON with
exactly seven keys: video_style, lighting, perspective_view, subjects_lifecycle, init_frame_visual_description,
events, quality) and an instruction. Apply the instruction by changing ONLY the events (event_description,
time_range_sec, contained_actions, camera_motion). Rules: events cover 0 to the clip length with no gaps; each
event's camera_motion and contained_actions time ranges stay inside the event; every action starts with a
subject id like <|Subject1|>; do not change init_frame_visual_description or the subjects. Return the full
caption JSON only."""


def propose(image: bytes, goal: str, history: list[str], critiques: list[str]):
    text = f"Goal: {goal}\n"
    if history:
        text += "Already done (in order): " + " | ".join(history) + "\n"
    if critiques:
        text += "These candidates were just simulated from this exact state and REJECTED; propose different ones:\n- " \
                + "\n- ".join(critiques) + "\n"
    out = ask_json([img_block(image), {"type": "text", "text": text}], PROPOSE_SYS)
    return out.get("constraints", []), out["candidates"][:N_CAND]


def propose_failures(image: bytes, goal: str, action: str, n: int):
    return ask_json([img_block(image), {"type": "text", "text":
                     f"Overall goal: {goal}\nIntended action: {action}\nWrite exactly {n} failure rollouts."}],
                    FAIL_SYS)[:n]


def checklist(job, sc):
    """What this take must show. Kinds: action (the take's own intent), beat (scripted beats), rule (constraints)."""
    if sc["intent"] == "failure":
        return [("scripted failure", sc["expected"])]
    # a scripted shot is judged on the script's beats; a take's own flourish (a nod, a quicker turn) is not a requirement
    beats = sc.get("ctx_beats") or []
    items = [("beat", b) for b in beats] if beats else [("action", sc["expected"])]
    items += [("rule", c) for c in (sc.get("ctx_cons") or job.get("constraints") or [])]
    return items


def judge(mp4: Path, job: dict, sc: dict):
    n = 10
    content = []
    for i, f in enumerate(fastpan2.frames(mp4, n=n, width=640)):
        content += [{"type": "text", "text": f"t={SECONDS * i / (n - 1):.1f}s"}, img_block(f)]
    items = checklist(job, sc)
    content.append({"type": "text", "text":
                    f"Overall goal: {sc.get('ctx_goal') or job['goal']}\nChecklist:\n"
                    + "\n".join(f"{k + 1}. [{kind}] {text}" for k, (kind, text) in enumerate(items))})
    vd = ask_json(content, JUDGE_SYS, 2500)
    got = {c.get("n"): c for c in vd.get("checks") or [] if isinstance(c, dict)}
    checks = []
    for k, (kind, text) in enumerate(items):
        c = got.get(k + 1) or {}
        ok = c.get("pass")
        if ok is None and kind != "rule":
            ok = False                      # an action or beat that cannot be seen did not happen
        checks.append({"kind": kind, "item": text, "pass": ok, "note": c.get("note", "not assessed")})
    vd["checks"] = checks
    # the verdict is computed from the items, not taken on the reviewer's overall impression
    if sc["intent"] == "failure":
        vd["matches_intent"] = bool(checks[0]["pass"])
        vd["violation"] = False
    else:
        vd["violation"] = any(c["pass"] is False for c in checks if c["kind"] == "rule")
        vd["matches_intent"] = all(c["pass"] is not False for c in checks)
        vd["outcome"] = "success" if vd["matches_intent"] else "failure"
        if vd["outcome"] == "success":
            vd["observed_mode"] = "nominal"
        elif vd.get("observed_mode") in (None, "", "nominal"):
            vd["observed_mode"] = "missed_checks"   # a failed take must not carry the clean-success mode name
    return vd


# ---------- simulation ----------

def passed(v):
    vd = v.get("verdict") or {}
    return v["status"] == "done" and vd.get("outcome") == "success" and vd.get("plausible") and not vd.get("violation")


def run_version(job, sc, ver, prompt, mode):
    folder = RUNS / job["id"] / sc["id"] / f"v{ver['v']}"
    try:
        with gen_slots:
            ver["status"] = "simulating"
            save(job)
            t0 = time.time()
            fid = fastpan2.upload(abs_path(sc["start"]))
            gen = fastpan2.wait_for(fastpan2.submit(prompt, SECONDS, sc["seed"], fid, mode))
            fastpan2.download(gen, folder)
            ver["gen_seconds"] = round(time.time() - t0, 1)
            job["generations"] = job.get("generations", 0) + 1
        clip = fastpan2.read_clip(folder)
        try:
            ver["caption"] = json.loads(clip["caption"])
        except Exception:
            ver["caption"] = None
        base = f"/runs/{job['id']}/{sc['id']}/v{ver['v']}"
        ver["video"], ver["last_frame"] = base + "/output.mp4", base + "/last_frame.png"
        ver["status"] = "judging"
        save(job)
        ver["verdict"] = judge(folder / "output.mp4", job, sc)
        ver["status"] = "done"
    except Exception as e:
        ver["status"] = "error"
        ver["error"] = f"{type(e).__name__}: {e}"[:400]
    save(job)


def new_sc(job, step, kind, intent, d):
    with lock:
        job["n_sc"] = job.get("n_sc", 0) + 1
        sid = f"c{job['n_sc']}"
    sc = {"id": sid, "step": step["i"], "kind": kind, "intent": intent, "mode": d.get("mode", "nominal"),
          "title": d.get("title", "Rollout"), "prompt": d["prompt"], "expected": d.get("expected", d["prompt"]),
          "start": step["state"], "seed": 100 + job["n_sc"],
          "ctx_goal": step.get("brief"), "ctx_cons": step.get("qc"), "ctx_beats": step.get("beats"),
          "versions": [{"v": 1, "status": "queued", "source": "prompt"}]}
    step["rollouts"].append(sc)
    return sc


def simulate_all(job, scs):
    futs = [pool.submit(run_version, job, sc, sc["versions"][-1], sc["prompt"], None) for sc in scs]
    for f in futs:
        f.result()


def plan_loop(job, state=None):
    """Propose -> imagine -> judge -> pick, step by step. Stops when the goal is reached or nothing passes."""
    try:
        state = state or job["image"]
        history = [s["action"] for s in job["steps"] if s.get("action")]
        while len(job["steps"]) < job["max_steps"]:
            step = {"i": len(job["steps"]) + 1, "state": state, "rollouts": [], "chosen": None, "action": None}
            job["steps"].append(step)
            image = abs_path(state).read_bytes()
            critiques = []
            for attempt in (1, 2):
                job["status"], job["phase"] = "running", f"shot {step['i']}: writing takes" + (" (rewrite after rejected takes)" if attempt == 2 else "")
                save(job)
                cons, cands = propose(image, job["goal"], history, critiques)
                if not job.get("constraints"):
                    job["constraints"] = cons
                scs = [new_sc(job, step, "candidate", "success", c) for c in cands]
                job["phase"] = f"shot {step['i']}: shooting {len(scs)} takes in the world model"
                save(job)
                simulate_all(job, scs)
                ok = [sc for sc in scs if passed(sc["versions"][-1])]
                if ok:
                    break
                critiques = [critique(sc) for sc in scs]
            if not ok:
                job["status"], job["phase"] = "refused", f"shot {step['i']}: no take passed — the robot does not move"
                save(job)
                return
            best = max(ok, key=lambda sc: (sc["versions"][-1]["verdict"].get("progress", 0),
                                           sc["versions"][-1]["verdict"].get("confidence", 0)))
            step["chosen"], step["action"] = best["id"], best["title"]
            history.append(best["expected"])
            state = best["versions"][-1]["last_frame"]
            save(job)
            if best["versions"][-1]["verdict"].get("goal_reached"):
                break
        stitch(job)
        reached = any((sc["versions"][-1].get("verdict") or {}).get("goal_reached")
                      for s in job["steps"] for sc in s["rollouts"] if sc["id"] == s["chosen"])
        job["status"] = "done"
        job["phase"] = (f"job done in {len(job['steps'])} shot(s)" if reached
                        else f"{len(job['steps'])} shot(s) in the cut; job not finished — shoot another")
    except Exception as e:
        job["status"], job["phase"] = "error", f"{type(e).__name__}: {e}"[:400]
    save(job)


SCRIPT_SYS = f"""You are a previs director rehearsing one scripted film shot in a world model before it is shot
for real. You see the shot's start frame and get its scripted action, camera note and quality checklist.
First list the shot's must-see beats: the 2-4 separate visible things the scripted action says happen, in order,
each as one short sentence (leave out anything a silent 5-second clip cannot show, such as dialogue or sound).
Then write {N_CAND} takes of this SAME shot. Every take must contain EVERY beat; takes differ in blocking, timing or
performance emphasis (for example which beat gets the most screen time, how big the gesture is).
{PROMPT_RULES}
For the camera, put the script's camera note into plain words (for example "The camera drifts in slowly.").
Return JSON only: {{"beats": [...], "candidates": [{{"title": 3-6 words naming what is distinct about the take, "prompt": video prompt,
"expected": one sentence a reviewer should see}}]}}"""


def propose_takes(image: bytes, shot: dict, critiques: list[str]):
    text = (f"Shot {shot['id']} ({shot.get('shot_type')}), scripted length {shot.get('duration_s')} s\n"
            f"Scripted action: {shot['action']}\nCamera: {shot.get('camera')}\n"
            f"Checklist: {'; '.join(shot.get('qc') or [])}\nKnown risk: {shot.get('risk')}\n")
    if critiques:
        text += "These takes were just shot and REJECTED; write different ones:\n- " + "\n- ".join(critiques) + "\n"
    out = ask_json([img_block(image), {"type": "text", "text": text}], SCRIPT_SYS)
    return out.get("beats") or [], out["candidates"][:N_CAND]


def score(sc):
    vd = sc["versions"][-1].get("verdict") or {}
    ch = vd.get("checks") or []
    return (sum(1 for c in ch if c["pass"] is not False), len(ch))


def pick_take(step, shot_id):
    """Best fully-passing take; otherwise the closest plausible take, flagged as partial (previs still needs a cut)."""
    done = [sc for sc in step["rollouts"] if sc["kind"] == "candidate" and sc["versions"][-1]["status"] == "done"]
    ok = [sc for sc in done if passed(sc["versions"][-1])]
    step.pop("no_take", None)
    if ok:
        best = max(ok, key=lambda sc: sc["versions"][-1]["verdict"].get("confidence", 0))
        step["chosen"], step["partial"], step["action"] = best["id"], False, f"{shot_id}: {best['title']}"
        return
    close = [sc for sc in done if sc["versions"][-1]["verdict"].get("plausible")]
    if not close:
        step["chosen"], step["no_take"] = None, True
        return
    best = max(close, key=lambda sc: score(sc)[0])
    k, m = score(best)
    step["chosen"], step["partial"] = best["id"], True
    step["action"] = f"{shot_id}: {best['title']} (closest take, {k} of {m} checks)"


END_SYS = """You compare two frames of the same film shot from the same camera setup: A is the last frame of a
rehearsed take, B is the end frame the script planned for this shot. Say how well the take lands on the planned end.
Ignore small rendering differences; report differences in who is where, pose, props, hands, expression or eye state,
framing and lighting state. Return JSON only:
{"match": 0-1, "differences": [max 4 short phrases, most important first], "summary": one sentence}"""

CONT_SYS = """You are a script supervisor checking continuity across a cut. A is the last frame of one shot as
rehearsed. B is the planned first frame of the NEXT shot in the script. The camera angle and framing may change at
the cut; that is not a break. A continuity break is something that cannot both be true one cut apart: a prop missing,
added or in a different hand, a character in a different place, pose or costume, a different eye or light state,
a door or window open versus closed, different weather or time of day. Only report what both frames actually show;
if something is out of frame in one of them, it is not a break. Return JSON only:
{"ok": bool, "breaks": [{"what": short phrase naming both sides, "severity": "minor"|"major"}],
 "holds": [max 3 short phrases that do match], "summary": one sentence}"""


def review_continuity(job):
    """After takes are chosen: does each take land on the script's end frame, and does it cut cleanly into the next shot?"""
    steps = [s for s in job["steps"] if s.get("shot_id")]
    for k, s in enumerate(steps):
        s.pop("end_match", None)
        s.pop("continuity", None)
        if not s["chosen"]:
            continue
        chosen = next(r for r in s["rollouts"] if r["id"] == s["chosen"])
        last = abs_path(chosen["versions"][-1]["last_frame"]).read_bytes()
        try:
            if s.get("end"):
                s["end_match"] = ask_json([{"type": "text", "text": "A: last frame of the rehearsed take"}, img_block(last),
                                           {"type": "text", "text": "B: the script's planned end frame"},
                                           img_block(abs_path(s["end"]).read_bytes()),
                                           {"type": "text", "text": f"Scripted action: {s['brief']}"}], END_SYS, 1200)
            nxt = steps[k + 1] if k + 1 < len(steps) else None
            if nxt and nxt.get("n") is not None and s.get("n") is not None and nxt["n"] == s["n"] + 1:
                c = ask_json([{"type": "text", "text": f"A: last frame of shot {s['shot_id']} as rehearsed"}, img_block(last),
                              {"type": "text", "text": f"B: planned first frame of shot {nxt['shot_id']}"},
                              img_block(abs_path(nxt["state"]).read_bytes()),
                              {"type": "text", "text": f"Shot {s['shot_id']} action: {s['brief']}\n"
                                                       f"Shot {nxt['shot_id']} action: {nxt['brief']}"}], CONT_SYS, 1500)
                c.update(into=nxt["shot_id"], a=chosen["versions"][-1]["last_frame"], b=nxt["state"])
                s["continuity"] = c
        except Exception as e:
            s["continuity_error"] = f"{type(e).__name__}: {e}"[:200]
        save(job)


TABLE = RUNS / "_table"
tables: dict[str, dict] = {}

TABLE_SYS = """You are a first assistant director doing a table read before a previs shoot. You see the opening frame
of one shot (and its planned end frame when there is one) and the script for that shot. The shot will be generated as
ONE continuous take of about five seconds that starts exactly on the opening frame, with one camera setup: the camera
can move a little (pan, tilt, push in) but cannot cut or jump to another place.
Find problems that will waste takes:
- "already_done": the opening frame already shows an action the script says happens during the shot.
- "other_setup": a beat needs a view this camera cannot reach in one take (inside versus outside, an insert of
  something out of frame, another place).
- "too_much": more distinct beats than fit in the length.
- "frame_mismatch": the opening frame contradicts the script (missing character or prop, wrong place, wrong state).
- "end_mismatch": the planned end frame cannot be reached from the opening frame in one take.
- "unfilmable": something a silent camera cannot show (what a line of dialogue says, a thought, a sound).
Report at most 3 issues, the ones most likely to waste takes, most important first. Ignore small things: left/right
layout differences from the camera note, exact colours, prop details, and dialogue (assume lines are added in sound;
only the visible reaction matters). Do not invent problems. A shot that is fine is "ready". Return JSON only:
{"verdict": "ready"|"risky"|"blocked", "issues": [{"type": one of the above, "what": short phrase, "fix": short suggestion}],
 "summary": one sentence}
"blocked": at least one scripted beat cannot be delivered as written. "risky": likely to need several takes."""

CUT_SYS = CONT_SYS.replace("A is the last frame of one shot as\nrehearsed.", "A is the planned last frame of one shot.")


def _local_frame(story, name, url):
    out = TABLE / story / f"{name}.jpg"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = out.with_suffix(".src")
        raw.write_bytes(requests.get(url, timeout=120).content)
        to_jpeg(raw, out)
        raw.unlink()
    return out


def table_read(story):
    """Read the whole film before shooting anything: is each shot doable from its opening frame, and does each planned
    end frame cut cleanly into the next opening frame? Uses no generations."""
    t = tables[story]
    try:
        film = scriptstudio.film(story)
        shots = [s for s in film["shots"] if s.get("start_frame")]
        t.update(title=film["title"], total=len(shots), done=0)

        def one(s):
            start = _local_frame(story, s["id"], s["start_frame"])
            end = _local_frame(story, s["id"] + "_end", s["end_frame"]) if s.get("end_frame") else None
            content = [{"type": "text", "text": "Opening frame"}, img_block(start.read_bytes())]
            if end:
                content += [{"type": "text", "text": "Planned end frame"}, img_block(end.read_bytes())]
            content.append({"type": "text", "text": f"Shot {s['id']} ({s.get('shot_type')}), {s.get('duration_s')} s\n"
                            f"Scripted action: {s['action']}\nCamera: {s.get('camera')}\n"
                            f"Checklist: {'; '.join(s.get('qc') or [])}"})
            try:
                r = ask_json(content, TABLE_SYS, 1500)
            except Exception as e:
                r = {"verdict": "risky", "issues": [], "summary": f"table read failed: {type(e).__name__}"}
            r.update(frame=f"/runs/_table/{story}/{s['id']}.jpg", end=f"/runs/_table/{story}/{s['id']}_end.jpg" if end else None)
            t["shots"][s["id"]] = r
            t["done"] += 1

        list(pool.map(one, shots))
        t["phase"] = "checking the cuts"

        def cut(pair):
            a, b = pair
            try:
                c = ask_json([{"type": "text", "text": f"A: planned last frame of shot {a['id']}"},
                              img_block((TABLE / story / f"{a['id']}_end.jpg").read_bytes()),
                              {"type": "text", "text": f"B: planned first frame of shot {b['id']}"},
                              img_block((TABLE / story / f"{b['id']}.jpg").read_bytes()),
                              {"type": "text", "text": f"Shot {a['id']} action: {a['action']}\nShot {b['id']} action: {b['action']}"}],
                             CUT_SYS, 1500)
                c["into"] = b["id"]
                t["cuts"][a["id"]] = c
            except Exception:
                pass

        pairs = [(a, b) for a, b in zip(film["shots"], film["shots"][1:])
                 if a.get("end_frame") and b.get("start_frame") and a.get("start_frame")]
        list(pool.map(cut, pairs))
        t["status"], t["phase"] = "done", ""
    except Exception as e:
        t["status"], t["phase"] = "error", f"{type(e).__name__}: {e}"[:300]
    (TABLE / f"{story}.json").write_text(json.dumps(t))


def get_table(story):
    if story not in tables and (TABLE / f"{story}.json").exists():
        tables[story] = json.loads((TABLE / f"{story}.json").read_text())
    return tables.get(story)


def finish_script(job):
    stitch(job)
    full = sum(1 for s in job["steps"] if s["chosen"] and not s.get("partial"))
    part = sum(1 for s in job["steps"] if s.get("partial"))
    job["status"] = "done"
    breaks = sum(1 for s in job["steps"] if s.get("continuity") and not s["continuity"].get("ok"))
    cuts = sum(1 for s in job["steps"] if s.get("continuity"))
    job["phase"] = (f"{full} of {len(job['steps'])} scripted shots pass every check"
                    + (f"; {part} use the closest take and list what is missing" if part else "")
                    + (f"; {breaks} of {cuts} cuts have a continuity break" if cuts else ""))


def script_loop(job):
    """Rehearse scripted shots one by one. Each shot opens on its own start frame from Script Studio."""
    try:
        table = (get_table(job["film"]["story"]) or {}).get("shots", {})
        work = []
        for shot in job["shots"]:
            step = {"i": len(job["steps"]) + 1, "shot_id": shot["id"], "state": shot["state"], "rollouts": [],
                    "chosen": None, "action": None, "brief": shot["action"], "qc": shot.get("qc") or [],
                    "camera": shot.get("camera"), "n": shot.get("n"), "end": shot.get("end"),
                    "table": table.get(shot["id"])}
            job["steps"].append(step)
            work.append((step, shot))
        finished = []

        def phase(msg=None):
            job["status"] = "running"
            job["phase"] = f"{len(finished)} of {len(work)} shots rehearsed" + (f" · {msg}" if msg else "")
            save(job)

        def one(pair):
            step, shot = pair
            image = abs_path(step["state"]).read_bytes()
            critiques = []
            blocked = (step.get("table") or {}).get("verdict") == "blocked"
            for attempt in (1, 2):
                phase(f"{shot['id']}: writing takes" + (" again after rejected takes" if attempt == 2 else ""))
                beats, cands = propose_takes(image, shot, critiques)
                if not step.get("beats"):
                    step["beats"] = beats[:4]
                scs = [new_sc(job, step, "candidate", "success", c) for c in cands]
                phase(f"{shot['id']}: shooting {len(scs)} takes")
                simulate_all(job, scs)
                if any(passed(sc["versions"][-1]) for sc in scs):
                    break
                if blocked:      # the table read already said this shot cannot be done as written: do not pay for a rewrite
                    step["skipped_rewrite"] = True
                    break
                critiques = [critique(sc) for sc in scs]
            pick_take(step, shot["id"])
            finished.append(shot["id"])
            phase()

        with ThreadPoolExecutor(max_workers=2) as two:
            list(two.map(one, work))
        job["phase"] = "checking continuity between shots"
        save(job)
        review_continuity(job)
        finish_script(job)
    except Exception as e:
        job["status"], job["phase"] = "error", f"{type(e).__name__}: {e}"[:400]
    save(job)


def critique(sc):
    vd = sc["versions"][-1].get("verdict") or {}
    missed = "; ".join(f"{c['item']} ({c['note']})" for c in vd.get("checks", []) if c["pass"] is False)
    return f"{sc['title']}: {vd.get('summary', 'failed')} FAILED: {missed or vd.get('issues', '')}"


def stitch(job):
    clips = []
    for s in job["steps"]:
        sc = next((r for r in s["rollouts"] if r["id"] == s["chosen"]), None)
        if sc:
            clips.append(abs_path(sc["versions"][-1]["video"]))
    if not clips:
        return
    lst = RUNS / job["id"] / "path.txt"
    lst.write_text("".join(f"file '{c}'\n" for c in clips))
    out = RUNS / job["id"] / "plan.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)],
                   check=True)
    job["plan_video"] = f"/runs/{job['id']}/plan.mp4?t={int(time.time())}"


def mine_failures(job, step, n):
    try:
        chosen = next(r for r in step["rollouts"] if r["id"] == step["chosen"])
        fails = propose_failures(abs_path(step["state"]).read_bytes(), step.get("brief") or job["goal"], chosen["expected"], n)
        scs = [new_sc(job, step, "failure", "failure", f) for f in fails]
        save(job)
        simulate_all(job, scs)
    except Exception as e:
        job["phase"] = f"failure mining error: {e}"[:300]
    step["mining"] = False
    save(job)


# ---------- API ----------

app = FastAPI()


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/scenes")
def scenes():
    return [{"name": p.stem, "url": f"/seed/{p.name}"} for p in sorted(SEEDS.glob("*.jpg"))]


@app.post("/api/jobs")
async def create_job(goal: str = Form(...), scene: str = Form(""), max_steps: int = Form(2),
                     checks: str = Form(""), image: UploadFile | None = File(None)):
    jid = time.strftime("%H%M%S-") + uuid.uuid4().hex[:4]
    folder = RUNS / jid
    folder.mkdir(parents=True)
    if image is not None and image.filename:
        raw = folder / ("upload" + Path(image.filename).suffix.lower())
        raw.write_bytes(await image.read())
        to_jpeg(raw, folder / "start.jpg")
    else:
        src = SEEDS / f"{Path(scene).stem}.jpg"
        if not src.exists():
            raise HTTPException(400, "unknown scene")
        shutil.copy(src, folder / "start.jpg")
    job = {"id": jid, "goal": goal, "status": "queued", "phase": "starting", "image": f"/runs/{jid}/start.jpg",
           "max_steps": max(1, min(max_steps, 5)), "steps": [], "generations": 0,
           "constraints": [c.strip() for c in checks.splitlines() if c.strip()][:6]}
    jobs[jid] = job
    save(job)
    threading.Thread(target=plan_loop, args=(job,), daemon=True).start()
    return job


@app.get("/api/scripts/{story}")
def script(story: str):
    try:
        return scriptstudio.film(story)
    except Exception as e:
        raise HTTPException(502, f"Script Studio: {e}"[:300])


@app.post("/api/scripts/{story}/tableread")
def start_table(story: str, fresh: bool = False):
    t = get_table(story)
    if t and not fresh and t.get("status") in ("running", "done"):
        return t
    tables[story] = {"story": story, "status": "running", "phase": "reading every shot", "done": 0, "total": 0,
                     "shots": {}, "cuts": {}}
    threading.Thread(target=table_read, args=(story,), daemon=True).start()
    return tables[story]


@app.get("/api/scripts/{story}/tableread")
def read_table(story: str):
    return get_table(story) or {"story": story, "status": "none", "shots": {}, "cuts": {}}


class ScriptJob(BaseModel):
    story: str
    shots: list[str]


@app.post("/api/script_jobs")
def create_script_job(body: ScriptJob):
    film = scriptstudio.film(body.story)
    picked = [s for s in film["shots"] if s["id"] in body.shots and s["start_frame"]][:8]
    if not picked:
        raise HTTPException(400, "no shots with a start frame selected")
    jid = time.strftime("%H%M%S-") + uuid.uuid4().hex[:4]
    folder = RUNS / jid
    folder.mkdir(parents=True)
    shots = []
    for s in picked:
        raw = folder / f"{s['id']}_src"
        raw.write_bytes(requests.get(s["start_frame"], timeout=120).content)
        to_jpeg(raw, folder / f"{s['id']}.jpg")
        end = None
        if s.get("end_frame"):
            raw = folder / f"{s['id']}_end_src"
            raw.write_bytes(requests.get(s["end_frame"], timeout=120).content)
            to_jpeg(raw, folder / f"{s['id']}_end.jpg")
            end = f"/runs/{jid}/{s['id']}_end.jpg"
        shots.append({**{k: s[k] for k in ("id", "shot_type", "duration_s", "action", "qc", "risk", "camera", "n", "location")},
                      "state": f"/runs/{jid}/{s['id']}.jpg", "end": end})
    shutil.copy(folder / f"{picked[0]['id']}.jpg", folder / "start.jpg")
    job = {"id": jid, "mode": "script", "goal": f"{film['title']}: " + ", ".join(s["id"] for s in picked),
           "film": {"story": body.story, "title": film["title"], "logline": film["logline"]},
           "status": "queued", "phase": "starting", "image": f"/runs/{jid}/start.jpg", "max_steps": len(shots),
           "constraints": [], "shots": shots, "steps": [], "generations": 0}
    jobs[jid] = job
    save(job)
    threading.Thread(target=script_loop, args=(job,), daemon=True).start()
    return job


def get(jid):
    if jid not in jobs:
        p = RUNS / jid / "job.json"
        if not p.exists():
            raise HTTPException(404, "no such job")
        jobs[jid] = json.loads(p.read_text())
    return jobs[jid]


def find(job, sid):
    for s in job["steps"]:
        for r in s["rollouts"]:
            if r["id"] == sid:
                return s, r
    raise HTTPException(404, "no such rollout")


@app.get("/api/jobs")
def list_jobs():
    out = []
    for p in sorted(RUNS.glob("*/job.json"), reverse=True):
        j = json.loads(p.read_text())
        out.append({"id": j["id"], "goal": j["goal"], "status": j["status"],
                    "clips": sum(len(s["rollouts"]) for s in j["steps"])})
    return out


@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    return get(jid)


@app.post("/api/jobs/{jid}/continue")
def cont(jid: str, steps: int = 1):
    """Plan further steps from the last chosen state."""
    job = get(jid)
    if job["status"] in ("queued", "running"):
        raise HTTPException(409, "already running")
    job["steps"] = [s for s in job["steps"] if s["chosen"]]
    if not job["steps"]:
        raise HTTPException(400, "nothing to continue from")
    job["max_steps"] = len(job["steps"]) + max(1, min(steps, 3))
    job["status"] = "running"
    last = job["steps"][-1]
    chosen = next(r for r in last["rollouts"] if r["id"] == last["chosen"])
    threading.Thread(target=plan_loop, args=(job, chosen["versions"][-1]["last_frame"]), daemon=True).start()
    return job


@app.post("/api/jobs/{jid}/steps/{i}/failures")
def failures(jid: str, i: int, n: int = 2):
    job = get(jid)
    step = next((s for s in job["steps"] if s["i"] == i and s["chosen"]), None)
    if not step:
        raise HTTPException(400, "step has no chosen action yet")
    step["mining"] = True
    save(job)
    threading.Thread(target=mine_failures, args=(job, step, max(1, min(n, 4))), daemon=True).start()
    return step


class Regen(BaseModel):
    caption: dict | None = None
    instruction: str | None = None
    intent: str | None = None


@app.post("/api/jobs/{jid}/rollouts/{sid}/regenerate")
def regenerate(jid: str, sid: str, body: Regen):
    job = get(jid)
    _, sc = find(job, sid)
    base = next((v["caption"] for v in reversed(sc["versions"]) if v.get("caption")), None)
    caption = body.caption or base
    if caption is None:
        raise HTTPException(400, "no caption to edit yet")
    step, _ = find(job, sid)
    if body.instruction:
        caption = edit_caption(caption, body.instruction)
    if step["chosen"] != sid:
        if body.instruction:
            sc["expected"] = body.instruction
        if body.intent in ("success", "failure"):
            sc["intent"] = body.intent
            if sc["intent"] == "failure" and sc["mode"] == "nominal":
                sc["mode"] = "directed_failure"
    if step["chosen"] == sid:
        # never overwrite a take the plan depends on: a re-directed chosen take becomes a new outtake
        sc = new_sc(job, step, "directed", body.intent or "failure",
                    {"mode": "directed_failure" if (body.intent or "failure") == "failure" else "nominal",
                     "title": "Directed: " + sc["title"], "prompt": sc["prompt"],
                     "expected": body.instruction or sc["expected"]})
        ver = sc["versions"][0]
        ver.update(source="edit", instruction=body.instruction or "timeline edit")
    else:
        ver = {"v": len(sc["versions"]) + 1, "status": "queued", "source": "edit",
               "instruction": body.instruction or "timeline edit"}
        sc["versions"].append(ver)
    pool.submit(run_version, job, sc, ver, json.dumps(caption, separators=(",", ":")), "raw")
    save(job)
    return sc


def edit_caption(caption: dict, instruction: str):
    return ask_json([{"type": "text", "text": f"Clip length: {SECONDS} seconds\nInstruction: {instruction}\n"
                                              f"Caption:\n{json.dumps(caption)}"}], EDIT_SYS, 6000)


def _caption_bar(path, left, right):
    """Caption strip under a side-by-side clip: rejected take on the left, chosen take on the right."""
    from PIL import Image, ImageDraw, ImageFont
    def font(size):
        for f in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
            try:
                return ImageFont.truetype(f, size)
            except OSError:
                pass
        return ImageFont.load_default()
    im = Image.new("RGBA", (1280, 450), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 360, 1280, 450], fill=(12, 14, 17, 255))
    big, small = font(22), font(17)
    for x, (tag, colour, text) in ((0, left), (640, right)):
        d.text((x + 18, 372), tag, font=big, fill=colour)
        lines, line = [], ""                  # wrap to two lines, ellipsis if there is more
        for w in text.split():
            if d.textlength((line + " " + w).strip(), font=small) > 600:
                lines.append(line); line = w
            else:
                line = (line + " " + w).strip()
        lines.append(line)
        if len(lines) > 2:
            lines = [lines[0], lines[1].rstrip(".,;") + "…"]
        for n, ln in enumerate(lines):
            d.text((x + 18, 402 + 21 * n), ln, font=small, fill=(231, 234, 238))
    im.save(path)


@app.post("/api/jobs/{jid}/steps/{i}/compare")
def compare(jid: str, i: int):
    """Side-by-side clip of a rejected take and the chosen take, captioned with the check that decided it."""
    job = get(jid)
    step = next((s for s in job["steps"] if s["i"] == i and s["chosen"]), None)
    if not step:
        raise HTTPException(400, "this shot has no chosen take")
    chosen = next(r for r in step["rollouts"] if r["id"] == step["chosen"])
    rejected = [r for r in step["rollouts"] if r["id"] != chosen["id"] and r["kind"] == "candidate"
                and r["versions"][-1]["status"] == "done" and not passed(r["versions"][-1])]
    if not rejected:
        raise HTTPException(400, "no rejected take to compare with")
    worst = min(rejected, key=lambda r: score(r)[0])
    wv, cv = worst["versions"][-1]["verdict"], chosen["versions"][-1]["verdict"]
    miss = next((c for c in wv.get("checks", []) if c["pass"] is False), None)
    why = ("Implausible: " + wv.get("issues", "")) if not wv.get("plausible") else \
        (f"Failed: {miss['item']}" if miss else wv.get("summary", ""))
    k, m = score(chosen)
    folder = RUNS / jid
    _caption_bar(folder / f"compare_{i}.png", ("REJECTED", (255, 93, 93), why),
                 ("CLOSEST TAKE" if step.get("partial") else "IN THE CUT", (62, 207, 142),
                  f"Passes {k} of {m} checks. {cv.get('summary', '')}"))
    out = folder / f"compare_{i}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(abs_path(worst["versions"][-1]["video"])),
                    "-i", str(abs_path(cv and chosen["versions"][-1]["video"])), "-i", str(folder / f"compare_{i}.png"),
                    "-filter_complex", "[0]scale=640:360[a];[1]scale=640:360[b];[a][b]hstack,pad=1280:450:0:0:color=0x0c0e11[v];"
                    "[v][2]overlay=0:0,format=yuv420p", "-c:v", "libx264", "-crf", "20", str(out)], check=True)
    return {"url": f"/runs/{jid}/compare_{i}.mp4?t={int(time.time())}"}


@app.post("/api/jobs/{jid}/continuity")
def continuity(jid: str):
    job = get(jid)
    if job.get("mode") != "script":
        raise HTTPException(400, "continuity is checked on script runs")
    review_continuity(job)
    finish_script(job)
    save(job)
    return job


@app.get("/api/demo")
def demo():
    """The saved run the page opens on (first line of demo.txt), so a demo starts with a result on screen."""
    p = HERE / "demo.txt"
    jid = p.read_text().split()[0] if p.exists() and p.read_text().strip() else None
    return {"id": jid if jid and (RUNS / jid / "job.json").exists() else None}


def notes_md(job):
    """Script supervisor's notes for a script run, as markdown."""
    out = [f"# Previs notes: {job['goal']}", "", job.get("phase", ""), ""]
    for s in job["steps"]:
        if not s.get("shot_id"):
            continue
        cands = [r for r in s["rollouts"] if r["kind"] == "candidate" and r["versions"][-1].get("verdict")]
        ok = sum(1 for r in cands if passed(r["versions"][-1]))
        out += [f"## {s['shot_id']}", "", f"Script: {s['brief']}", "",
                f"- Takes: {ok} of {len(cands)} pass every check. Chosen: {s.get('action') or 'none'}"]
        t = s.get("table")
        if t:
            out.append(f"- Table read: {t['verdict']}. {t.get('summary', '')}")
            out += [f"  - {i['type']}: {i['what']} (fix: {i.get('fix', '')})" for i in t.get("issues", [])]
        miss = {}
        for r in cands:
            for c in r["versions"][-1]["verdict"].get("checks", []):
                if c["pass"] is False:
                    miss[c["item"]] = miss.get(c["item"], 0) + 1
        out += [f"- Missed in {n} of {len(cands)} takes: {item}" for item, n in sorted(miss.items(), key=lambda x: -x[1])]
        if s.get("end_match"):
            out.append(f"- Lands on the planned end frame: {round(s['end_match'].get('match', 0) * 100)}%. {s['end_match'].get('summary', '')}")
        c = s.get("continuity")
        if c:
            out.append(f"- Cut into {c['into']}: " + ("continuity holds" if c.get("ok") else "; ".join(
                f"{b['severity']}: {b['what']}" for b in c.get("breaks", []))))
        out.append("")
    return "\n".join(out)


@app.get("/api/jobs/{jid}/notes")
def notes(jid: str):
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(notes_md(get(jid)), media_type="text/markdown")


@app.get("/api/jobs/{jid}/export")
def export(jid: str):
    """Dataset zip: every simulated rollout (latest finished version) with its judged label."""
    job = get(jid)
    buf, rows = io.BytesIO(), []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.write(RUNS / jid / "start.jpg", "start.jpg")
        if (RUNS / jid / "plan.mp4").exists():
            z.write(RUNS / jid / "plan.mp4", "verified_plan.mp4")
        for s in job["steps"]:
            for sc in s["rollouts"]:
                ver = next((v for v in reversed(sc["versions"]) if v["status"] == "done"), None)
                if not ver:
                    continue
                vd = ver["verdict"]
                label = vd.get("outcome", "unclear")
                name = f"clips/step{s['i']}_{sc['id']}_{label}_{vd.get('observed_mode', sc['mode'])}.mp4"
                z.write(abs_path(ver["video"]), name)
                rows.append({"file": name, "goal": job["goal"], "step": s["i"], "action": sc["prompt"],
                             "label": label, "mode": vd.get("observed_mode"), "intended": sc["intent"],
                             "matches_intent": vd.get("matches_intent"), "plausible": vd.get("plausible"),
                             "violation": vd.get("violation"), "progress": vd.get("progress"),
                             "confidence": vd.get("confidence"), "key_moment_sec": vd.get("key_moment_sec"),
                             "checks": vd.get("checks"), "shot": s.get("shot_id"),
                             "summary": vd.get("summary"), "chosen_for_plan": sc["id"] == s["chosen"],
                             "source": sc["kind"], "seed": sc["seed"], "caption": ver.get("caption")})
        if job.get("mode") == "script":
            z.writestr("notes.md", notes_md(job))
        z.writestr("labels.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
        z.writestr("plan.json", json.dumps({"goal": job["goal"], "status": job["status"], "phase": job["phase"],
                                            "constraints": job["constraints"],
                                            "continuity": [{"shot": s.get("shot_id"), "end_frame_match": s.get("end_match"),
                                                            "cut_to_next": s.get("continuity")}
                                                           for s in job["steps"] if s.get("shot_id")],
                                            "plan": [s["action"] for s in job["steps"] if s["action"]]}, indent=1))
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="rehearsal-{jid}.zip"'})


app.mount("/runs", StaticFiles(directory=RUNS), name="runs")
app.mount("/seed", StaticFiles(directory=SEEDS), name="seed")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8004)
