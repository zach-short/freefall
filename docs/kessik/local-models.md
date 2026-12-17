# Running Reach on this Mac

Reach now runs every job on this Mac by default. It needs no API key and uses no cloud quota. The cloud
providers stay in Settings and work as before. This page says what runs, how fast it is, and what has
not been proven.

Measured on one machine: Apple M5 Pro, 64 GB, 2026-12-16. Scripts and raw results are in
`scripts/bench_local.py`, `scripts/local_turn.py` and `benchmarks/local/`.

## What runs

| Job | Default | Started by Reach as |
|---|---|---|
| Planner | Holo4 35B-A3B (GGUF) | `llama-server` on a private 127.0.0.1 port |
| Grounder | Holo4 35B-A3B (same server) | the same process |
| Decider, text questions (risk of a command) | Qwen3.5 9B (MLX 4-bit) | `mlx_lm.server` on a private port |
| Decider, screen questions (did the step work) | Holo4 (same server as the planner) | the same process |
| Speech to text | Parakeet TDT 0.6B v3 (Core ML) through FluidAudio | `reach-parakeet`, inside Freefall.app |
| Speech to text, fallback | whisper.cpp large-v3-turbo | `whisper-server` on a private port |

Reach starts each server at the first need, reuses it, and stops it when Reach quits. A watchdog kills a
server about 2 seconds after the brain dies, even after a crash. While a model loads, the overlay shows
"Loading the local model". Model files live under `~/Services/local-models/`.

The server processes get no API keys and are told to stay offline (`HF_HUB_OFFLINE` and similar).

When a job has no key and no local model, Reach says so in one plain sentence and stops that job. It
never sends the data to a paid API.

### Settings

* Planner: "Local (Holo4)" is first in the list and is the default. Gemini, OpenAI and the others remain.
* "Ask Gemini when the local model is stuck" is off by default. When on, Holo4 gets two failed steps in a
  row (an error or an empty reply), then Gemini through Antigravity answers that step. The disclosure
  screen names Google when this is on.
* Voice: local speech is the default. Cloud speech is opt-in.
* Reach's spoken replies default to the Apple system voice. Kokoro was not added (see "Not done").

## Speed on this Mac

Warm median of 7 runs. Each planner run uses a new screenshot, so the server cannot reuse its cache.
Load time is measured with the model files already in the page cache.

| Job | Load | Time to first token | Total |
|---|---|---|---|
| Planner (Holo4), one step | 1.5 s | 0.96 s | 1.07 s |
| Planner, identical request again | | 0.04 s | 0.15 s |
| Grounder (Holo4) | | | 1.13 s |
| Decider, text question (Qwen3.5 9B) | 1.4 s | 0.10 s | 0.73 s |
| Decider, screen question (Holo4) | | | 1.60 s |
| Speech to text, Parakeet, 2.2 s of audio | 0.3 to 0.5 s | | 0.04 s |
| Speech to text, whisper.cpp, 2.2 s of audio | 0.8 s | | 0.27 s |
| Cloud planner, Antigravity gemini-4-neon-low | | 11.0 s | 11.3 s |

The first call after a load is slower (3.5 s for the first planner call, 1.5 s for the first decider
call). Holo4 writes about 82 tokens a second.

The local planner answers one step about 10 times faster than the cloud planner that was the default
before (1.1 s against 11.3 s, median).

One whole turn on the fixture app with the real models, from a spoken request to the note on screen,
took about 5 s to the first command and about 6 to 9 s to the last (`benchmarks/local/turn-real.json`).
That includes loading all three models on a cold start of Reach, with warm files.

## Planner quality

Ten screenshots, with the expected answers (a target box and the right line type) written and committed
before any model ran (`benchmarks/local-quality/cases.json`, commit `b8851b8`). A reply counts as correct
when its verb is right and its point lies inside the target box. The prompts are Reach's real planner
prompt and context.

| Planner | Correct |
|---|---|
| Antigravity gemini-4-neon-low | 10 of 10 |
| Holo4, first run | 9 of 10 |
| Holo4, with a one-line hint about `card` | 10 of 10 |

The first Holo4 run missed case 10 ("put a note that says Check this on the Archive button"): it drew a
box labelled "Archive button" and did not write the note. I added a short hint to Holo4's prompt
(`providers/local.py`) after seeing that miss, and it passed. **That makes the 10 of 10 a tuned result
on the same ten cases, not a held-out one.** The honest number for an unseen prompt is 9 of 10 or better.
The hint did not change the other nine answers. On a whole spoken turn the hint made Holo4 write `card`
lines in two of two tries, which is a second, small confirmation.

What the ten cases do not cover: real third-party apps (see below), small text, dense tables, scrolled
lists, and long multi-step tasks. Ten cases cannot show a difference of a few points between the two
planners.

## Memory

Peak footprint with all models loaded (`footprint`, `benchmarks/local/memory.json`):

| Process | Footprint |
|---|---|
| Holo4 (llama-server) | 22.1 GB |
| Qwen3.5 9B (mlx_lm.server) | 5.3 GB |
| Parakeet (reach-parakeet) | 0.08 GB as reported |
| Total | about 27.5 GB of 64 GB |

With whisper.cpp in place of Parakeet the speech server was 1.7 GB (total 28.5 GB). The Parakeet figure
is probably low: Core ML places part of its weights outside the process, where `footprint` may not count
them. Treat 27.5 GB as a floor. Another user on this Mac (`agent`) runs two more llama-server
processes, so free memory is lower than 64 minus 27.5 for Reach alone.

## Privacy check

`tests/test_local_models.py` runs a whole turn on the fixture with every API key unset and no Keychain
keys: it hears a recorded request, plans, finds a target, acts, and places a note. It asserts that no
connection goes to any host except 127.0.0.1. A second test asserts that the default settings build no
paid provider. `scripts/local_turn.py` runs the same turn with the real models and a guard on every
socket connect: 20 connections, none outside 127.0.0.1.

## Not done, and not proven

* **Cold-load time.** All load times above are with the files in the page cache. A true cold load needs
  a purge of the cache, which needs sudo. A raw disk read of 14 GB/s suggests a cold Holo4 load of a
  few seconds, but that is an estimate.
* **Real apps.** Screen Recording is not granted to the process that ran these tests, so no screenshot
  of a third-party macOS app could be taken. The ten quality cases use the fixture app and Freefall's own
  windows. Holo4 and Antigravity have not been compared on Mail, Finder, a browser or similar.
* **The app end to end.** The native app (Freefall.app) built and its tests pass, but no run of the
  signed app with the real models was done: the same Screen Recording limit applies. The turn tests use
  the brain with a stand-in client.
* **Swift tests.** `FreefallCoreTests` (288), `BrainProcessTests` (11) and `FreefallAppTests` (51) pass.
  Some `FreefallClientTests` that need a live window (for example
  `elementActionRunsWhileTheCompanionIsStillFlying`) hang in this environment, so that target was not run
  in full. I did not check whether they hang on the base commit.
* **Python tests.** All pass except `tests/test_lines_parity_fixture.py` (the known failure on Python 3.15).
* **Kokoro** was not wired in. Reach's replies use the Apple system voice by default, and Kokoro was only
  to be added if Reach already spoke with a local engine.
* **The OCR tier** (Accessibility tree, then Apple Vision OCR, then the VLM) is unchanged.
* **Risk decider quality.** Qwen3.5 answered 30 of 30 test prompts in valid shape after a worked example
  and temperature 0 were added. Its judgments of risk were not scored against a labelled set.
* **Decider on screen questions.** On three test pictures Holo4 answered the "did the step work" question
  as expected, with a correct yes once and a correct no twice. Three is too few to rate it.
* **Quality of the fallback to Gemini** was not tested beyond the unit test that two failed steps trigger it.

## Tradeoffs in plain terms

* Speed: local is faster per step on this Mac and has no queue or quota. The cloud planner is slower
  mainly in waiting, not in thinking.
* Quality: on ten fixture cases the two planners were close. A large cloud model is likely better on
  hard, unusual screens. The optional fallback exists for that case.
* Cost: the local models use about 27 GB of memory while loaded and no money per call.
* Privacy: screenshots, audio and requests do not leave this Mac in the default setup.
