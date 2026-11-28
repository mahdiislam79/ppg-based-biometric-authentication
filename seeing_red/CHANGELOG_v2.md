# code_v2 — Upgrade Changelog

This is a from-first-principles upgrade of the `seeing-red` pipeline. Every
change below was chosen because it fixes a **specific, demonstrable** issue
found by actually reading the v1 code (not a general "best practice" applied
blindly), or because it swaps in a **published, validated technique** in
place of something the original code left on the table. Nothing here is
speculative — each item names the exact v1 code location it fixes and why.

All six upgrades were tested end-to-end on a synthetic dataset: the full
pipeline (video → extraction → preprocessing → beat separation → fiducial
points → FTA filtering → feature extraction → feature selection →
classification) runs cleanly, produces non-degenerate beat counts and
non-NaN EER results, and — for the reproducibility upgrade specifically —
was verified to produce **byte-identical results across independent runs
with the same seed**, and genuinely different results with a different seed.

---

## Directory layout: v1 and v2 results never collide

Every output path (`extracted/`, `preprocessed/`, `beats/`,
`fiducial_points/`, `beats-post-FTA/`, `features/`, `features-selected1/`,
`features-selected2/`, `results/`, `beat_visuals/`) has been redirected from
`/home/data/...` to `/home/data_v2/...`, so you can run v2 without touching
or overwriting your existing v1 results and compare both side by side.

**The one exception is `signal_extractor.py`'s video input directory**,
which still defaults to `/home/data/videos/` — v2 reuses the same raw
dataset you already downloaded for v1, it doesn't need its own copy.

**You still need to do the same one-time path setup you did for v1**: on
your machine, `/home/data_v2` needs to point at a real, writable location
(macOS's `/home` is not usable directly — see our earlier discussion).
Either symlink it, or `sed` the `/home/data_v2` placeholder throughout
`code_v2/*.py` to your actual path, exactly as you did for `/home/data` in
`code/`.

---

## Upgrade 1 — Savitzky-Golay derivative (`hb_utils.py`)

**What v1 did:** `derivative()` computed a naive finite difference
(`b - a` between consecutive samples), applied twice to get the 2nd
derivative used by fiducial-point detection.

**Why that's a problem:** numerical differentiation amplifies high-frequency
noise — each differentiation roughly doubles the effective noise-to-signal
ratio. `signal_fiducial_points_detection.py` hunts for zero-crossings in
*both* the 1st and 2nd derivative of an already camera-noisy PPG beat to
locate the systolic peak, dicrotic notch, and diastolic peak — so noise
amplification directly threatens the precision of exactly the inter-point
*timing* features (`tsp`, `tdn`, `ta1`, `tb1`, ...) the biometric depends on.

**What v2 does:** `savgol_filter(..., deriv=1/2)` — fits a local polynomial
and takes its analytic derivative in one smoothing pass, instead of
amplifying noise with a raw finite difference. This is the standard,
well-established fix for this exact problem in signal processing. Window
size auto-shrinks for short beats so it never crashes on edge cases (falls
back to the original naive method only if a beat is too short for any valid
Savitzky-Golay window).

**No config toggle needed** — this is a strict improvement with no
plausible reason to prefer the old behavior; `signal_fiducial_points_detection.py`
calls `hb_utils.derivative()` and benefits automatically.

---

## Upgrade 2 — Zero-phase lowpass filter (`signal_preprocessor.py`)

**What v1 did:** `butter_highpass_filter` used `filtfilt` (zero-phase,
forward-backward filtering), but `butter_lowpass_filter` — the one actually
used in the main beat-separation chain (`chain2`) — used plain `lfilter`
(causal, introduces frequency-dependent phase delay).

**Why that's a problem:** two filters in the *same* preprocessing chain had
inconsistent phase behavior. Since roughly half the biometric feature set is
inter-point *timing*, a causal filter that shifts different frequency
components by different amounts distorts exactly those timing relationships
— independently, per recording session, since each session's noise
characteristics differ. This is a plausible contributor to the cross-session
EER gap the paper reports and we reproduced.

**What v2 does:** `butter_lowpass_filter` now uses `filtfilt`, matching the
highpass filter a few lines above it in the same class.

**No config toggle** — this is a bug fix, not a design choice.

---

## Upgrade 3 — Adaptive per-session `max_bpm` (`signal_beat_separation.py`)

**What v1 did:** `min_frame_gap` (the minimum allowed spacing between
detected beats — the refractory period) was derived from one fixed global
constant, `max_bpm=101`, for every user and every session.

**Why that's a problem:** this isn't just a post-hoc filter — it structurally
controls how beats get separated in the first place. Anyone with a resting
or momentarily elevated heart rate at or above 101bpm has real beats
*merged* by the separation algorithm itself, before any quality filtering
even runs. A single global constant can't account for genuine inter-user or
inter-session heart-rate variation.

**What v2 does:** `estimate_session_max_bpm()` computes the session's own
dominant cardiac frequency via FFT (restricted to the physiologically
plausible 40–180bpm band), adds 40% headroom for genuine beat-to-beat
heart-rate variability, and clips to a hard safety envelope (60–220bpm) so a
corrupted FFT peak can't produce a nonsensical refractory period.

**Toggle:** set `adaptive_max_bpm: false` in the `beat_detection`/
`beat_separation` params blocks to fall back to v1's exact fixed-constant
behavior. **Default is `true`** (opt-out, not opt-in) — if you run v2's
scripts with the *old* `params.yaml`, which has no `adaptive_max_bpm` key at
all, you still get the adaptive behavior, since the code defaults to `true`
when the key is absent. Set it explicitly to `false` if you want a pure,
literal reproduction of v1's fixed-bpm behavior.

---

## Upgrade 4 — CHROM multi-channel signal combination (`signal_extractor.py`)

**What v1 did:** computed only a single-channel luma average
(`0.299R + 0.587G + 0.114B`, BT.601 weights meant for perceptual brightness,
not physiological signal quality) as its *one* signal source for beat
separation. A red-channel-mean extractor and an unused ICA-based extractor
both already existed in the code but were never wired into the actual
processing chain.

**Why this is an opportunity:** CHROM (de Haan & Jeanne, "Robust Pulse Rate
From Chrominance-Based rPPG", IEEE Trans. Biomedical Engineering, 2013) is a
well-established, widely-cited rPPG combination method, specifically
designed to be more robust to motion artifacts and specular reflection than
naive single-channel averaging, by projecting the RGB signal onto a
chrominance subspace approximately invariant to the illumination-intensity
changes that motion/pressure artifacts mostly produce. Unlike ICA (which the
original code already had unused code for), CHROM's projection is fixed and
deterministic, so it doesn't suffer from ICA's "which of the N independent
components is actually the pulse" ambiguity.

**What v2 does:** added `chrom_mean()`, computing the standard CHROM
projection (channel-mean normalization → chrominance signals Xs/Ys →
variance-balanced combination). This is a simplified whole-clip
(non-windowed) implementation; the original CHROM paper uses overlapping
short windows with per-window alpha re-estimation for better tracking of
slow illumination drift over long recordings — a natural further refinement
if this signal source proves valuable on the real dataset, deliberately
scoped out here to keep this change reviewable and well-justified rather
than open-ended.

**Toggle:** `beat_separation`'s `processed_column_name` in `params_v2.yaml`
points to `chrom_mean>roll_avg>sub>lpf>cut_start`. Change it to
`luma_mean>roll_avg>sub>lpf>cut_start` to revert to v1's signal source —
`luma_mean` is deliberately still extracted and still run through the same
filter chains (see `preprocessor.sources` in `params_v2.yaml`) purely so
this A/B comparison is a one-line config change, not a re-run of extraction.

**Validated caveat (found during testing, not theoretical):** CHROM's
projection assumes realistic ratiometric modulation across R, G, *and* B —
feeding it a signal where only one channel actually varies (which is exactly
what a naive synthetic PPG stand-in looks like, and is worth knowing if you
build synthetic test data of your own) produces degenerate output. This
isn't a flaw in the implementation; it's what the algorithm is supposed to
do when its input assumptions aren't met, and it's exactly why we're calling
it out rather than let it silently look like a bug.

---

## Upgrade 5 — Per-user FTA reference beat (`fta_average_beat.py`, `signal_beat_fta.py`)

**What v1 did:** `fta_average_beat.py` already computed a distinct average
beat *per user* (visible in that script's `all_user_beats` dict, saved with
a `label` column in `NOFTA.csv`) — but `signal_beat_fta.py` then collapsed
all of that back into a *single pooled* reference vector
(`.values[..., :-1].mean(axis=0)`), comparing every user's beats against one
population-wide "average person" template via DTW.

**Why that's a problem:** conflates "looks like real PPG" with "looks like
the *average* person's PPG." A user whose genuine physiology is legitimately
atypical — which is exactly what a biometric system should want to capture
and rely on — risks being systematically over-rejected by the very
preprocessing step meant to serve authentication.

**What v2 does:** builds a `{user: reference_beat}` lookup from the
per-user rows `fta_average_beat.py` was already computing, and
`signal_beat_fta.py` now looks up each user's *own* reference beat for
their DTW quality check, falling back to the pooled global average only if
a user is somehow missing from the reference file (defensive, shouldn't
normally happen).

**No config toggle** — the per-user data was already being computed and
discarded in v1; this is a minimal-diff fix to stop throwing it away, not a
new design.

---

## Upgrade 6 — Reproducibility + corrected classifier hyperparameters (`classify.py`, `params_v2.yaml`)

**What v1 did:** *no* `random_state` anywhere that actually mattered.
`StratifiedKFold`, every `shuffle()` call, every `np.random.choice()` call,
and `IsolationForest` were all unseeded. Only Python's stdlib
`random.seed(0)` was set once — which does **not** control numpy's global
RNG, the actual source of randomness for all of the above. This means even
the original authors, re-running their own unmodified code, would not get
their own published numbers back exactly.

**Also found in the process:** `StratifiedKFold(n_splits=n_folds)` uses
`shuffle=False` by default — meaning each fold in `exp1` was a *contiguous
slice* of the data in its original on-disk order, not a random shuffle.
Since features are extracted and concatenated file-by-file (session by
session), that original order isn't randomized with respect to recording
session — risking an accidental correlation between fold membership and
session for some users, in a test that's supposed to measure pure
multi-class separability. This was confirmed directly: modern scikit-learn
actively *rejects* passing `random_state` without `shuffle=True` (raises
`ValueError`), which is what surfaced this in the first place.

**What v2 does:**
- `StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=...)` — fixes
  both the reproducibility gap and the potential session-order confound.
- Every classifier in `exp1` (`SVC`, `XGBClassifier`, `RandomForestClassifier`)
  now gets an explicit `random_state`.
- `IsolationForest` gets `random_state: 42` via `params_v2.yaml`.
- A single global `np.random.seed(...)` (plus `random.seed(...)`) is set at
  the start of *each* feature-file variant (`ALL` and `post-FTA`) inside
  `classify.py`'s main loop — re-seeded identically for both variants, so
  they draw from the same underlying random sequence and are fairly
  comparable to each other, rather than the `post-FTA` run inheriting
  whatever RNG state was left over from the `ALL` run. Since
  `sklearn.utils.shuffle()` and every unseeded estimator fall back to
  numpy's global RNG by scikit-learn's own documented convention, this one
  seed point makes the *entire* run — including every nested `aggr()` call
  buried deep in `exp1`/`exp3`/`exp4` — deterministic end-to-end, without
  needing to thread a seed through dozens of individual call sites.
- New `-seed`/`--random_seed` CLI flag (default `42`) — run the exact same
  experiment with several different seeds (`-seed 1`, `-seed 2`, ...) to
  build a *distribution* of EER values instead of a single point estimate.
  This is the more scientifically defensible way to compare against a
  single published number (yours or the paper's) — see our EER discussion
  where mean vs. median summary statistics told noticeably different
  stories.
- `nu` (OneClassSVM) and `contamination` (IsolationForest) changed from
  `0.5` to `0.1` in `params_v2.yaml`. **Why:** `0.5` tells a one-class model
  to expect up to *half* of enrollment data to be outliers — but enrollment
  data is, by construction, all genuine samples from the legitimate user.
  That assumption doesn't match one-class enrollment semantics and makes
  the decision boundary unnecessarily loose. `0.1` is the commonly
  recommended starting point (also scikit-learn's own suggested range),
  reflecting a small expected fraction of noisy/borderline enrollment beats
  rather than "half the enrollment set is fraudulent."
- `n_estimators` (IsolationForest) changed from `50` to `100` — more trees
  reduces variance in the ensemble's anomaly-score estimates (standard
  ensemble-averaging property: more independent estimators lower the
  variance of the aggregate). `100` is scikit-learn's own library default.

**Toggle:** run with `-p params.yaml` (the unmodified v1 config, still
present in `code_v2/`) instead of `-p params_v2.yaml` to get v1's original
`nu=0.5`/`contamination=0.5`/`n_estimators=50` back — note this does *not*
disable the seeding/reproducibility fixes, since those are in `classify.py`
itself, not gated by config. Use `-seed <n>` to compare specific seeds
directly against each other.

---

## What did NOT change, on purpose

- `feature_extractor.py`, `feature_selection1.py`, `feature_selection2.py`:
  core logic untouched. We discussed (but deliberately deferred) a push
  toward more ratio/shape-based features over absolute-magnitude ones, and
  explicit per-session feature normalization to reduce cross-session domain
  shift — both are well-motivated by our earlier analysis but are a bigger,
  more open-ended design change than the six items above, which each fix
  one specific, demonstrable issue. Worth doing as a deliberate next step,
  not bundled in here.
- `signal_fiducial_points_detection.py` itself: not directly edited, but
  automatically benefits from Upgrade 1 (it calls `hb_utils.derivative()`).
- No deep-learning / domain-adversarial direction attempted here — that's a
  substantially larger effort than a "fix what's demonstrably wrong"
  upgrade pass, and belongs in its own dedicated experiment.

---

## Running code_v2

Identical workflow to `code/`, just point at the new config and script
folder:

```bash
cd code_v2
python3 signal_extractor.py -p params_v2.yaml
python3 signal_preprocessor.py -p params_v2.yaml
python3 signal_beat_separation.py -p params_v2.yaml
python3 signal_fiducial_points_detection.py -p params_v2.yaml
python3 fta_average_beat.py -r
python3 signal_beat_fta.py -p params_v2.yaml
python3 feature_extractor.py -p params_v2.yaml
python3 feature_selection1.py -p params_v2.yaml
python3 feature_selection2.py -p params_v2.yaml
python3 classify.py -p params_v2.yaml -seed 42
```

(`signal_run_all.py` also works, but its stages don't all forward `-p` — run
manually as above, or check each stage's argparse before relying on it, the
same caveat applies as it did in `code/`.)

Then use the same `summarize_results.py`/`plot_results.py` scripts from
before, pointed at `/home/data_v2/results` instead of `/home/data/results`,
to compare v1 vs v2 head-to-head.
