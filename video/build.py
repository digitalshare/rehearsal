"""Build the demo video: slides, clips from saved runs, narration (macOS `say`) and burned-in subtitles.

    .venv/bin/python video/build.py          # writes docs/rehearsal-demo.mp4 and docs/rehearsal-demo.srt

Needs macOS (`say`), ffmpeg and Pillow. Everything is drawn with Pillow, so ffmpeg needs no text filters.
"""
import subprocess
import textwrap
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "robot" / "runs"
OUT = ROOT / "video" / "build"
OUT.mkdir(parents=True, exist_ok=True)
W, H, FPS = 1280, 720, 30
VOICE = "Ava (Premium)"
GAP, TAIL = 0.28, 0.45

BG, PANEL, LINE, TEXT, DIM = (12, 14, 17), (22, 26, 32), (44, 52, 64), (232, 236, 241), (139, 150, 165)
OK, BAD, WARN, BLUE = (52, 199, 132), (240, 82, 82), (240, 180, 60), (90, 160, 255)
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def f(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def canvas(alpha=False):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0) if alpha else BG + (255,))
    return im, ImageDraw.Draw(im)


def wrap(d, text, font, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur] if cur else lines


def para(d, xy, text, font, width, fill=TEXT, gap=8):
    x, y = xy
    for ln in wrap(d, text, font, width):
        d.text((x, y), ln, font=font, fill=fill)
        y += font.size + gap
    return y


def header(d, kicker, title):
    d.text((40, 26), kicker.upper(), font=f(17, True), fill=BLUE)
    d.text((40, 50), title, font=f(34, True), fill=TEXT)


def mark(d, x, y, ok, r=20):
    d.ellipse((x - r, y - r, x + r, y + r), fill=OK if ok else BAD)
    if ok:
        d.line((x - 9, y, x - 2, y + 8, x + 10, y - 8), fill=BG, width=5)
    else:
        d.line((x - 8, y - 8, x + 8, y + 8), fill=BG, width=5)
        d.line((x - 8, y + 8, x + 8, y - 8), fill=BG, width=5)


def tag(d, x, y, text, fill=(12, 14, 17, 205), color=TEXT, font=None):
    font = font or f(17, True)
    w = d.textlength(text, font=font)
    d.rounded_rectangle((x, y, x + w + 20, y + font.size + 12), 8, fill=fill)
    d.text((x + 10, y + 5), text, font=font, fill=color)
    return x + w + 20


def fit(path, size):
    im = Image.open(path).convert("RGB")
    s = max(size[0] / im.width, size[1] / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    x, y = (im.width - size[0]) // 2, (im.height - size[1]) // 2
    return im.crop((x, y, x + size[0], y + size[1]))


def rounded(im, r=12):
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, im.width, im.height), r, fill=255)
    im = im.convert("RGBA")
    im.putalpha(m)
    return im


# ------------------------------------------------------------------ slides

def slide_title():
    im, d = canvas()
    hero = fit(ROOT / "robot/seed/kesar_shop.jpg", (W, H)).convert("RGBA")
    im.alpha_composite(hero)
    shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shade)
    for x in range(W):
        sd.line((x, 0, x, H), fill=(8, 10, 13, int(245 - 150 * min(1, x / 900))))
    im.alpha_composite(shade)
    d = ImageDraw.Draw(im)
    d.text((70, 150), "REHEARSAL", font=f(92, True), fill=TEXT)
    d.text((74, 262), "Previs for robots", font=f(40), fill=BLUE)
    para(d, (74, 330), "Rehearse a robot's job like a film shoot, inside the FastPAN2 world model, before it moves.",
         f(24), 560, fill=(214, 220, 228))
    d.line((74, 440, 300, 440), fill=LINE, width=2)
    d.text((74, 458), "Cody Wang", font=f(30, True), fill=TEXT)
    d.text((74, 498), "wjing63@gmail.com", font=f(22), fill=(214, 220, 228))
    d.text((74, 548), "IFM PAN 2 World Model Build Day · San Francisco · 13 December 2026", font=f(17), fill=DIM)
    return im


def slide_problem():
    im, d = canvas()
    header(d, "Why", "Films get a rehearsal. Robots don't.")
    cols = [("FILM", "A crew never shoots an expensive scene cold. They previsualise it: try the shot, watch it, fix it, then film.", OK,
             ROOT / "robot/runs/164107-d277/S19.jpg"),
            ("ROBOTS", "A humanoid in a shop or a factory tries a new job for the first time in the real world, where a mistake breaks things.", BAD,
             ROOT / "robot/seed/factory.jpg")]
    for k, (name, body, col, img) in enumerate(cols):
        x = 40 + k * 610
        d.rounded_rectangle((x, 120, x + 590, 500), 14, fill=PANEL, outline=LINE)
        im.alpha_composite(rounded(fit(img, (550, 210))), (x + 20, 140))
        d = ImageDraw.Draw(im)
        d.text((x + 24, 366), name, font=f(18, True), fill=col)
        para(d, (x + 24, 396), body, f(21), 540, fill=(214, 220, 228), gap=6)
    d.rounded_rectangle((40, 520, 1240, 590), 14, fill=(20, 34, 56), outline=BLUE)
    d.text((64, 540), "Rehearsal gives the robot a film set inside a world model.", font=f(27, True), fill=TEXT)
    return im


def slide_how():
    im, d = canvas()
    header(d, "How it works", "One photo, one job, five-second takes")
    steps = [("1", "Scene + job", "One photo and a job in plain words", None),
             ("2", "Planner", "Writes 3 candidate actions (Claude)", None),
             ("3", "FastPAN2", "Shoots each as a 5 s take from the same frame", BLUE),
             ("4", "Reviewer", "Checks frames against an itemised checklist", None),
             ("5", "Final cut", "Best passing take joins the plan", OK)]
    x, y, w, h = 40, 130, 222, 250
    for n, name, body, col in steps:
        d.rounded_rectangle((x, y, x + w, y + h), 14, fill=PANEL, outline=col or LINE, width=3 if col else 1)
        d.ellipse((x + 18, y + 18, x + 58, y + 58), fill=col or LINE)
        d.text((x + 31, y + 24), n, font=f(22, True), fill=BG if col else TEXT)
        d.text((x + 18, y + 78), name, font=f(25, True), fill=TEXT)
        para(d, (x + 18, y + 120), body, f(19), w - 34, fill=(200, 207, 217), gap=6)
        if n != "5":
            d.polygon((x + w + 6, y + 112, x + w + 6, y + 132, x + w + 18, y + 122), fill=DIM)
        x += w + 22
    d.arc((880, 330, 1220, 470), 0, 180, fill=OK, width=3)
    d.arc((60, 330, 400, 470), 0, 180, fill=OK, width=3)
    d.line((230, 470, 1050, 470), fill=OK, width=3)
    d.polygon((60, 392, 50, 412, 72, 412), fill=OK)
    d.rounded_rectangle((400, 448, 880, 494), 22, fill=BG, outline=OK)
    d.text((424, 459), "last frame becomes the start of the next shot", font=f(20, True), fill=OK)
    uses = [("Branch", "same frame, different actions"), ("Chain", "last frame starts the next shot"),
            ("Steer", "edit the timed caption, reshoot"), ("Refuse", "no passing take, no motion")]
    x = 40
    for name, body in uses:
        d.text((x, 528), name, font=f(21, True), fill=BLUE)
        d.text((x, 556), body, font=f(17), fill=DIM)
        x += 305
    return im


def slide_close():
    im, d = canvas()
    header(d, "What you get", "A world model as safety check, planner and data source")
    cols = [("SAFETY CHECK", "The robot does not move unless a take passes every rule.", "refused: 6 of 6 takes broke the keep-out rule", BAD),
            ("PLAN", "The final cut is the plan: chosen takes chained from last frame to first.", "4 shots planned from one photo", OK),
            ("TRAINING DATA", "Outtakes and scripted failures export as labelled clips with itemised checks.", "20 labelled clips from one script run", WARN)]
    for k, (name, body, stat, col) in enumerate(cols):
        x = 40 + k * 405
        d.rounded_rectangle((x, 120, x + 390, 400), 14, fill=PANEL, outline=LINE)
        d.rectangle((x, 134, x + 5, 386), fill=col)
        d.text((x + 26, 142), name, font=f(19, True), fill=col)
        yy = para(d, (x + 26, 180), body, f(23), 340, gap=8)
        para(d, (x + 26, max(yy + 18, 318)), stat, f(17), 340, fill=DIM, gap=5)
    d.text((40, 430), "BUILT WITH", font=f(16, True), fill=DIM)
    x = 40
    for t in ["FastPAN2 on Reactor: every take", "Claude: planner and reviewer", "Script Studio: screenplay and characters"]:
        x = tag(d, x, 458, t, fill=(34, 42, 53, 255), font=f(19)) + 12
    d.text((40, 526), "github.com/digitalshare/rehearsal", font=f(26, True), fill=BLUE)
    d.text((40, 564), "Cody Wang · wjing63@gmail.com", font=f(20), fill=(214, 220, 228))
    return im


# ------------------------------------------------------------------ demo scenes: (background, [(clip, x, y, w, h, speed)], top layer)

def clip(run, cid, v=1):
    return RUNS / run / cid / f"v{v}" / "output.mp4"


def scene_ui():
    im, d = canvas()
    im.alpha_composite(fit(ROOT / "docs/screenshot-job.jpg", (W, H)).convert("RGBA"))
    top, t = canvas(True)
    tag(t, 40, 560, "Demo 1 · a job in the shop", fill=(20, 34, 56, 240), font=f(24, True))
    return im, [(RUNS / "163443-480d/plan.mp4", 285, 110, 418, 236, 1)], top


def scene_takes():
    im, d = canvas()
    header(d, "Demo 1 · shot 2 of 4", "Three takes from the same frame")
    top, t = canvas(True)
    vids = []
    for k, (cid, name, ok, why) in enumerate([("c4", "Take A · lift with both hands", True, "3 of 3 checks"),
                                               ("c5", "Take B · slide box to the ledge", False, "never lifts the box"),
                                               ("c6", "Take C · lift and turn to shelf", True, "3 of 3 checks · in the cut")]):
        x = 30 + k * 415
        vids.append((clip("163443-480d", cid), x, 150, 400, 226, 1))
        d.rounded_rectangle((x - 4, 146, x + 404, 470), 12, fill=PANEL, outline=OK if cid == "c6" else LINE, width=3 if cid == "c6" else 1)
        d.text((x + 12, 392), name, font=f(20, True), fill=TEXT)
        d.text((x + 12, 424), why, font=f(18), fill=OK if ok else BAD)
        mark(t, x + 372, 178, ok)
    d.text((34, 500), "RULES", font=f(15, True), fill=DIM)
    x = 100
    for r in ["The jars and bottles on the shelves stay in place", "The box is never dropped"]:
        x = tag(d, x, 492, r, fill=(34, 42, 53, 255), font=f(18)) + 10
    return im, vids, top


def scene_plan():
    im, d = canvas()
    header(d, "Demo 1 · final cut", "The plan: chosen takes, chained")
    d.rounded_rectangle((196, 106, 1084, 606), 14, fill=PANEL, outline=OK, width=3)
    top, t = canvas(True)
    tag(t, 214, 122, "1 grip   ·   2 lift and turn   ·   3 carry to the ledge   ·   4 set down", font=f(19, True))
    return im, [(RUNS / "163443-480d/plan.mp4", 200, 110, 880, 496, 2.6)], top


def scene_refuse():
    im, d = canvas()
    header(d, "Demo 2 · a rule it cannot keep", "Keep-out zone around the box")
    top, t = canvas(True)
    vids = []
    for k in range(6):
        x, y = 232 + (k % 3) * 275, 112 + (k // 3) * 162
        vids.append((clip("163647-3517", f"c{k + 1}"), x, y, 264, 149, 1))
        mark(t, x + 240, y + 24, False, 15)
    d.rounded_rectangle((40, 430, 1240, 600), 14, fill=(46, 18, 20), outline=BAD, width=2)
    d.text((64, 442), "REFUSED", font=f(44, True), fill=BAD)
    d.text((290, 446), "0 of 6 takes passed", font=f(24, True), fill=TEXT)
    d.text((290, 480), "The robot does not move.", font=f(22), fill=(214, 220, 228))
    d.text((64, 520), "Rule: the robot never enters the right half of the shop floor, where the box and the window are",
           font=f(17), fill=DIM)
    return im, vids, top


def scene_outtake():
    im, d = canvas()
    header(d, "Demo 3 · outtakes are data", "A director's note reshoots the failure")
    top, t = canvas(True)
    items = [(clip("155057-a2ee", "c5"), "THE TAKE IN THE CUT", "Lift box and turn to shelf", OK, True),
             (clip("155057-a2ee", "c9"), "DIRECTOR'S NOTE", "“At 3 seconds the box slips from its hands”", WARN, False)]
    vids = []
    for k, (p, kick, name, col, ok) in enumerate(items):
        x = 30 + k * 625
        d.rounded_rectangle((x - 4, 136, x + 599, 590), 12, fill=PANEL, outline=col, width=2)
        vids.append((p, x, 140, 595, 336, 1))
        d.text((x + 14, 490), kick, font=f(16, True), fill=col)
        d.text((x + 14, 516), name, font=f(21, True), fill=TEXT)
        d.text((x + 14, 550), "label: success" if ok else "label: failure · exported with its caption and checks", font=f(17), fill=DIM)
        mark(t, x + 562, 174, ok)
    return im, vids, top


def scene_actor():
    im, d = canvas()
    header(d, "Demo 4 · script to robot", "“Last Bus Home”, shot S19: Marlowe answers the radio")
    d.rounded_rectangle((36, 116, 848, 580), 12, fill=PANEL, outline=OK, width=3)
    d.rounded_rectangle((868, 116, 1244, 580), 12, fill=PANEL, outline=LINE)
    d.text((888, 132), "6 of 6 checks", font=f(26, True), fill=OK)
    y = 180
    for kind, item in [("beat", "The DISPATCH radio crackles"), ("beat", "Marlowe turns its head toward the radio"),
                       ("beat", "Its amber eyes brighten, playful"), ("beat", "Leans in to answer, hands on the wheel"),
                       ("rule", "Eyes soft amber, never menacing"), ("rule", "Radio plate reads DISPATCH")]:
        d.ellipse((888, y + 3, 906, y + 21), fill=OK)
        d.text((918, y - 14), kind.upper(), font=f(12, True), fill=DIM)
        yy = para(d, (918, y + 2), item, f(18), 310, gap=4)
        y = yy + 22
    top, t = canvas(True)
    mark(t, 806, 156, True)
    tag(t, 54, 132, "Take D · screenplay and start frame from Script Studio", font=f(17, True))
    return im, [(clip("164107-d277", "c16"), 40, 120, 804, 454, 1)], top


def scene_script_review():
    im, d = canvas()
    header(d, "Demo 4 · the rehearsal reviews the script", "Problems found before anything is filmed")
    board = Image.open(ROOT / "docs/scoreboard-s18.jpg").convert("RGB")
    bw = 760
    board = board.resize((bw, round(board.height * bw / board.width)), Image.LANCZOS)
    d.text((40, 112), "SHOT S18 · NO TAKE CAN DELIVER THREE OF ITS BEATS", font=f(15, True), fill=WARN)
    im.alpha_composite(rounded(board, 10), (40, 138))
    d = ImageDraw.Draw(im)
    yb = 138 + board.height + 24
    d.text((40, yb), "CUT FROM S17 INTO S18", font=f(15, True), fill=WARN)
    a = rounded(fit(RUNS / "164107-d277/c1/v1/last_frame.png", (300, 169)), 10)
    b = rounded(fit(RUNS / "164107-d277/S18.jpg", (300, 169)), 10)
    im.alpha_composite(a, (40, yb + 26))
    im.alpha_composite(b, (392, yb + 26))
    d = ImageDraw.Draw(im)
    d.text((349, yb + 98), "cut", font=f(18, True), fill=WARN)
    d.text((48, yb + 200), "S17 ends (rehearsed)", font=f(15), fill=DIM)
    d.text((400, yb + 200), "S18 opens (script)", font=f(15), fill=DIM)
    d.rounded_rectangle((830, 138, 1244, 590), 12, fill=PANEL, outline=WARN)
    d.text((856, 152), "4", font=f(76, True), fill=WARN)
    d.text((916, 176), "continuity", font=f(24, True), fill=TEXT)
    d.text((916, 206), "breaks", font=f(24, True), fill=TEXT)
    y = 262
    for sev, what in [("major", "Bus interior differs: tan seat and wood panels, then black leather"),
                      ("minor", "Marlowe's eyes dim, then bright"), ("minor", "Ines's pointing hand is back in her lap"),
                      ("minor", "Her umbrella is gone")]:
        col = BAD if sev == "major" else WARN
        d.text((856, y), sev.upper(), font=f(13, True), fill=col)
        y = para(d, (856, y + 18), what, f(19), 366, gap=4) + 16
    return im, [], canvas(True)[0]


# ------------------------------------------------------------------ the script: (visual, [(subtitle, spoken or None)])

SCENES = [
    (slide_title, [("This is Rehearsal: previs for robots.", "This is Rehearsal: pre-viz for robots."),
                   ("I'm Cody Wang. I built it today on FastPAN2, the PAN 2 world model served by Reactor.",
                    "I'm Cody Wang. I built it today on Fast Pan 2, the Pan 2 world model, served by Reactor.")]),
    (slide_problem, [("A film crew never shoots an expensive scene cold. They previsualise it first.",
                      "A film crew never shoots an expensive scene cold. They pre-visualize it first."),
                     ("Robots don't get that.", None),
                     ("A humanoid in a shop or a factory tries a new job for the first time in the real world, where a mistake breaks things.", None),
                     ("Rehearsal gives the robot a film set inside a world model.", None)]),
    (slide_how, [("You give it one photo of the scene and a job in plain words.", None),
                 ("A planner writes three candidate actions.", None),
                 ("FastPAN2 shoots each one as a five-second take, all from the same starting frame.",
                  "Fast Pan 2 shoots each one as a five second take, all from the same starting frame."),
                 ("A reviewer checks every take against a checklist.", None),
                 ("The best passing take joins the cut, and its last frame starts the next shot.", None)]),
    (scene_ui, [("Demo one. Kesar, a robot character from my own film project, has to put a box on a shelf.",
                 "Demo one. Kay-sar, a robot character from my own film project, has to put a box on a shelf."),
                ("Two rules: the jars stay in place, and the box is never dropped.", None)]),
    (scene_takes, [("For every shot, FastPAN2 imagines three takes from the same frame.",
                    "For every shot, Fast Pan 2 imagines three takes from the same frame."),
                   ("The reviewer rejects the take where the robot slides the box instead of lifting it.", None)]),
    (scene_plan, [("The chosen takes, chained together, are the final cut:", "The chosen takes, chained together, are the final cut."),
                  ("a plan the robot has watched before it moves.", "A plan the robot has watched, before it moves.")]),
    (scene_refuse, [("Demo two. The same job, but now the box sits inside a keep-out zone.", None),
                    ("Six takes, and every one breaks the rule.", None),
                    ("So Rehearsal refuses. No take passed, and the robot does not move.", None)]),
    (scene_outtake, [("Demo three. Failures are data too.", None),
                     ("Give a director's note: at three seconds, the box slips.", None),
                     ("FastPAN2 reshoots the same shot with that failure, and it is exported as labelled training data.",
                      "Fast Pan 2 reshoots the same shot with that failure, and it is exported as labelled training data.")]),
    (scene_actor, [("Demo four. The robot becomes an actor.", None),
                   ("Rehearsal reads a real screenplay from Script Studio and rehearses it shot by shot.", None),
                   ("Marlowe, the bus driver, answers the radio. This take passes all six checks.", None)]),
    (scene_script_review, [("The rehearsal also reviews the script.", None),
                           ("It finds a shot that no take can deliver, and a continuity break between two shots,", None),
                           ("before anything is filmed.", None)]),
    (slide_close, [("Rehearsal turns a world model into a safety check, a planner and a data source.", None),
                   ("The final cut is the robot's plan. The outtakes are its training data.", None),
                   ("Built on FastPAN2. Thank you.", "Built on Fast Pan 2. Thank you.")]),
]


def run(*cmd):
    subprocess.run([str(c) for c in cmd], check=True, capture_output=True)


def speak(text, path):
    run("say", "-v", VOICE, "-o", path, "--data-format=LEI16@44100", text)
    with wave.open(str(path)) as w:
        return w.readframes(w.getnframes())


def subtitle_png(text, path):
    im, d = canvas(True)
    if text:
        font = f(30, True)
        lines = wrap(d, text, font, 1080)
        if len(lines) > 2:
            lines = textwrap.wrap(text, width=(len(text) + 1) // 2 + 6)[:2]
        widths = [d.textlength(ln, font=font) for ln in lines]
        bw, bh = max(widths) + 44, len(lines) * 40 + 20
        y0 = H - 22 - bh
        d.rounded_rectangle(((W - bw) / 2, y0, (W + bw) / 2, y0 + bh), 12, fill=(0, 0, 0, 200))
        for k, ln in enumerate(lines):
            d.text(((W - widths[k]) / 2, y0 + 10 + k * 40), ln, font=font, fill=(255, 255, 255, 255))
    im.save(path)


def stamp(t):
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def main():
    silence = lambda s: b"\x00\x00" * round(44100 * s)
    audio, subs, parts, t = b"", [], [], 0.0
    blank = OUT / "sub_blank.png"
    subtitle_png("", blank)
    for i, (visual, lines) in enumerate(SCENES):
        start = t
        lead = 0.5 if i == 0 else 0.2
        audio += silence(lead)
        t += lead
        for k, (shown, spoken) in enumerate(lines):
            pcm = speak(spoken or shown, OUT / f"say_{i}_{k}.wav")
            dur = len(pcm) / 2 / 44100
            png = OUT / f"sub_{i}_{k}.png"
            subtitle_png(shown, png)
            subs.append((t, t + dur + GAP * 0.6, shown, png))
            audio += pcm + silence(GAP)
            t += dur + GAP
        audio += silence(TAIL)
        t += TAIL
        dur = t - start
        made = visual()
        bg, vids, top = made if isinstance(made, tuple) else (made, [], None)
        bg.convert("RGB").save(OUT / f"bg_{i}.png")
        cmd = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", FPS, "-i", OUT / f"bg_{i}.png"]
        chain, last = [], "0:v"
        for n, (p, x, y, w, h, speed) in enumerate(vids):
            cmd += ["-stream_loop", "-1", "-i", p]
            chain.append(f"[{n + 1}:v]setpts=PTS/{speed},fps={FPS},scale={w}:{h}[v{n}];[{last}][v{n}]overlay={x}:{y}[o{n}]")
            last = f"o{n}"
        if top is not None:
            top.save(OUT / f"top_{i}.png")
            cmd += ["-loop", "1", "-framerate", FPS, "-i", OUT / f"top_{i}.png"]
            chain.append(f"[{last}][{len(vids) + 1}:v]overlay=0:0[ot]")
            last = "ot"
        fade = f"fade=t=in:st=0:d=0.3,fade=t=out:st={dur - 0.3:.3f}:d=0.3"
        chain.append(f"[{last}]{fade},format=yuv420p[out]")
        part = OUT / f"part_{i}.mp4"
        run(*cmd, "-filter_complex", ";".join(chain), "-map", "[out]", "-t", f"{dur:.3f}", "-r", FPS,
            "-c:v", "libx264", "-crf", "17", "-preset", "medium", part)
        parts.append(part)
        print(f"scene {i} {visual.__name__}: {dur:.1f}s")

    with wave.open(str(OUT / "narration.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100); w.writeframes(audio)
    (OUT / "parts.txt").write_text("".join(f"file '{p}'\n" for p in parts))
    run("ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", OUT / "parts.txt", "-c", "copy", OUT / "body.mp4")

    # subtitle track: a sequence of transparent PNGs with durations
    seq, cur = [], 0.0
    for a, b, _, png in subs:
        if a > cur + 0.01:
            seq.append((blank, a - cur))
        seq.append((png, b - a))
        cur = b
    seq.append((blank, max(0.1, t - cur)))
    (OUT / "subs.txt").write_text("".join(f"file '{p}'\nduration {d:.3f}\n" for p, d in seq) + f"file '{blank}'\n")
    docs = ROOT / "docs"
    (docs / "rehearsal-demo.srt").write_text("".join(
        f"{n}\n{stamp(a)} --> {stamp(b)}\n{txt}\n\n" for n, (a, b, txt, _) in enumerate(subs, 1)))
    run("ffmpeg", "-v", "error", "-y", "-i", OUT / "body.mp4", "-f", "concat", "-safe", "0", "-i", OUT / "subs.txt",
        "-i", OUT / "narration.wav", "-filter_complex", f"[1:v]fps={FPS},format=rgba[s];[0:v][s]overlay=0:0:eof_action=pass,format=yuv420p[v]",
        "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-crf", "20", "-preset", "medium", "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", "-t", f"{t:.3f}", docs / "rehearsal-demo.mp4")
    print(f"total {t:.1f}s -> {docs / 'rehearsal-demo.mp4'}")


if __name__ == "__main__":
    main()
