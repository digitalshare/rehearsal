# Rehearsal: previs for robots

Built at the IFM PAN 2 World Model Build Day (San Francisco, 13 December 2026) on **FastPAN2**, served by Reactor.
By Cody Wang.

![The app showing a three-shot job](docs/screenshot-job.jpg)

Demo video: [`docs/rehearsal-demo.mp4`](docs/rehearsal-demo.mp4) (2.5 minutes, narrated, subtitles burned in; also `docs/rehearsal-demo.srt`). Rebuild it with `.venv/bin/python video/build.py` (macOS).

Rehearse a humanoid robot's job like a film shoot, inside the FastPAN2 world model, before the robot moves.
The final cut is its verified plan. The outtakes are labelled training data.

| Film term | What it is |
|---|---|
| Scene | One starting photo: a robot character standing in a shop or warehouse |
| Shot | One step of the job, opening on the last frame of the previous shot |
| Takes | Three candidate actions, each simulated by FastPAN2 from the same frame |
| Review | A vision model watches every take: did it work, any collision, is the physics plausible |
| Final cut | The best clean take of each shot, stitched into one video: the verified plan |
| Outtakes | Rejected takes, plus deliberate failures ("how could this fail?"), exported with labels |
| Director's note | Edit a take's time-stamped script (split into beats, retime, rewrite) and reshoot it |

If no take passes review, even after one rewrite, the robot does not move.

## Run

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    export REACTOR_API_KEY=rk_...        # FastPAN2 on Reactor
    export ANTHROPIC_API_KEY=sk-ant-...  # planner and reviewer (Claude)
    cd robot && ../.venv/bin/python server.py
    open http://localhost:8004

`ffmpeg` and `ffprobe` must be on the PATH.

## How FastPAN2 is used

- **Simulate**: every take is one FastPAN2 generation: a starting frame plus a plain-language action, returning 5 seconds of video.
- **Branch**: the same starting frame is sent with three different actions in parallel.
- **Chain**: the last frame of the chosen take is the starting frame of the next shot.
- **Steer**: FastPAN2 rewrites a prompt into a time-stamped script of events. The app shows that script as a timeline; an edited script is sent back in `raw` mode with the same seed.
- **Trust, but check**: the world model will render impossible outcomes (objects vanishing, hands passing through things), so a vision model reviews frames across each clip, item by item, and the verdict is computed from the items.

Each take is one 5-second FastPAN2 generation (about 17 s). One shot costs 3 generations; outtakes cost 2; a reshoot costs 1.

## Rehearse a film script (Script Studio)

Type a Script Studio short id (default `story-108`, "Last Bus Home") and press Load. The app reads the script's shots
and their start frames over Script Studio's MCP server (read only; put `SCRIPTSTUDIO_API_KEY` in `.env`, see `.env.example`).
Tick up to four shots and press "Rehearse selected shots". For each shot:

- the take opens on the script's own start frame, so the character and location are canon;
- three takes of the scripted action are written with different blocking and timing, and simulated by FastPAN2;
- the script's action is broken into must-see beats, and every take is reviewed item by item against those beats
  and the shot's own checklist (`qc`); the verdict is computed from the items, so a take passes only if every item passes;
- the take that passes everything goes into the cut. If none does, the closest take is used and marked
  "closest take, k of m checks", with the missing items listed.

### Film board and table read

Loading a story opens a **film board**: every shot of the script by scene, on its opening frame. **Table read** checks
the whole film before any take is shot (it uses no generations): is each shot doable from its opening frame in one
take, and does each planned end frame cut cleanly into the next opening frame? Shots are marked ready, risky or
blocked, with the reason (already in the opening frame, needs another camera setup, too much for one take, and so on).

Select shots, or a whole scene (up to 8 shots a run), and rehearse them. Two shots are rehearsed at a time. A shot the
table read marked blocked does not get a rewrite round. `GET /api/jobs/<id>/notes` returns the script supervisor's
notes as markdown; the export zip includes them as `notes.md`.

Saved example: `http://localhost:8004/#162529-b049` (shots S09 and S21, itemised review).

## Scenes and characters

Scenes are the JPEGs in `seed/`. The character scenes were made by pasting a Script Studio robot into an empty
FastPAN2-generated location:

    cd robot && ../.venv/bin/python compose.py assets/KESAR_model_reference.jpg chartest/shop_plate.jpg seed/kesar_shop.jpg --height 440 --x 610 --feet 690

Large, clearly visible objects work much better than small ones.

## Saved runs for a free demo

The page opens on the run named in `demo.txt`. All of these replay without new generations:

- `http://localhost:8004/#163443-480d`: Kesar in the shop, four shots (grip the box, lift and turn, carry to the ledge, set it down). The default.
- `http://localhost:8004/#163647-3517`: the refusal. A keep-out zone rule makes all six takes fail, and the robot does not move.
- `http://localhost:8004/#162529-b049`: Marlowe performs two scripted shots of "Last Bus Home"; S21 surfaces a script problem.
- `http://localhost:8004/#164107-d277`: three consecutive scripted shots (S17 to S19) with continuity checks; S18 cannot be done as one shot.
- `http://localhost:8004/#155057-a2ee`: an earlier Kesar run with outtakes and a director's outtake (the box slips at 3 seconds).

Every shot has a "Side by side" button: a captioned clip of a rejected take next to the chosen one (saved as `runs/<run>/compare_<shot>.mp4`).

## 60-second demo

1. The page opens on the Kesar run with the final cut playing. "This robot has never done this job. Before it moves, it rehearses it in a world model."
2. Shot 1: three takes from the same frame. "What the rehearsal found: 1 of 3 takes pass every check." Open one rejected take's failed check.
3. Press "Side by side": the rejected take (jars vanish from the shelf, flagged implausible) next to the take in the cut.
4. Open the refusal run: a keep-out zone around the box. Six takes, six failures, "the robot does not move".
5. Open the script run: the same loop performing a film script. S21: every take misses the same two beats, so the script's start frame is the problem.
6. Press "Export cut + outtakes" and open `labels.jsonl`: every take, labelled, with its checks.

## Files

- `fastpan2.py`: FastPAN2 client (Reactor Generations API)
- `robot/server.py`: planner loop, review, reshoot, outtakes, continuity, export (FastAPI, port 8004)
- `robot/scriptstudio.py`: read-only Script Studio client
- `robot/static/index.html`: the page
- `robot/compose.py`: paste a character into a scene
- `robot/assets/`: character reference images from Script Studio
- `robot/runs/`: the saved demo runs
