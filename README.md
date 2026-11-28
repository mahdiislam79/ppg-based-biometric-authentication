# PPG-Based Biometric Authentication with Frozen Foundation Models

How much of a person's identity survives in a PPG signal from one session to the next, and what is the honest error rate once the evaluation stops mixing sessions?

This repository starts from **Seeing Red** (Lovisotto et al., CVPRW 2020), which authenticates users from fingertip PPG recorded with a smartphone camera using hand-crafted beat-morphology features. It replaces those features with **frozen embeddings from open PPG foundation models** (Pulse-PPG and PaPaGei-S) and evaluates them under a stricter protocol, with controls that show where any gain comes from.

## Main result

**Setup:** Seeing Red dataset, 14 users, 6–11 sessions each. One-class verification with leave-one-session-out (the test session is never seen during enrolment), unseen impostors, one-class SVM scorer. Equal error rate (EER, %, lower is better), averaged over users, with 95% user-level bootstrap confidence intervals.

| Model | 15-s decision (k = 3 windows) | Whole session |
|---|---|---|
| **Pulse-PPG (frozen)** | **23.2** [16.2, 30.1] | **16.5** [10.4, 23.9] |
| Pulse-PPG, random init (same architecture, no pretraining) | 30.5 [24.6, 36.1] | 24.5 [17.0, 32.6] |
| Spectral / heart-rate baseline | 37.3 [30.5, 44.4] | 29.8 [20.4, 39.0] |
| PaPaGei-S (frozen) | 46.5 [39.7, 53.1] | 46.4 [34.6, 58.6] |

**Paired Wilcoxon tests against the spectral baseline** (per-user EER, one-class SVM, k = 3):

| Model | Change in EER | p |
|---|---|---|
| Pulse-PPG | −14.1 pp | 0.004 |
| Pulse-PPG, random init | −6.8 pp | 0.079 |
| PaPaGei-S | +9.2 pp | 0.042 |

With a supervised logistic-regression scorer that sees impostor data (not one-class), whole-session EER was 11.2% [4.7, 19.9] for Pulse-PPG, 18.8% for random init, and 20.9% for both PaPaGei-S and the spectral baseline.

### What this shows, and what it does not

- Frozen Pulse-PPG embeddings clearly beat the spectral baseline across sessions. This is the only comparison that survives Holm correction across the six tests.
- The random-init control recovers part of the gain, so part of Pulse-PPG's advantage comes from the architecture, not the pretraining. The paired test of Pulse-PPG against random init has not been run yet.
- PaPaGei-S was close to chance under this pipeline. This may be a preprocessing mismatch, so it should not be read as "PaPaGei cannot encode identity".
- With 14 users, the confidence intervals are wide. Treat these numbers as a pilot.
- The original paper reports about 20% average cross-session EER (best about 8% with score aggregation). That figure is **not directly comparable**, because the protocol differs. The re-run of the hand-crafted pipeline under the same protocol is pending.

## Repository structure

```
seeing_red/      Seeing Red hand-crafted pipeline: signal extraction, preprocessing,
                 beat separation, fiducial points, features, feature selection, classifiers
scripts/
  seeing_red_fm.py         Main experiment: frozen Pulse-PPG / PaPaGei-S embeddings on Seeing Red
  run_seeing_red.py        Runs the hand-crafted pipeline variants over seeds
  summarize_seeing_red.py  Collects results into summary tables
  dalia_verification.py    Wrist-PPG verification on PPG-DaLiA (temporal and enrol-at-rest protocols)
notebooks/       Colab notebooks that run each experiment end to end
results/         Output folder (not tracked)
```

## Method

**Foundation-model pipeline** (`scripts/seeing_red_fm.py`):
1. Extract the luma signal from 240-fps fingertip video and drop the first 3 s.
2. Invert the signal so systole points up, band-pass at 0.5–12 Hz, and resample to each model's rate (125 Hz for PaPaGei-S, 50 Hz for Pulse-PPG).
3. Cut 10-s windows and embed them with the frozen encoder.
4. Enrol each user on their other sessions and test on the held-out session against unseen impostors, with three scorers: one-class SVM, cosine template matching, and logistic regression.
5. Compare against a random-init Pulse-PPG and a spectral (heart-rate) baseline, using paired Wilcoxon tests on per-user EER. Signal polarity (inverted vs raw) is reported as an ablation.

The decision rule was fixed before running: a foundation model only "helps" if it beats **both** the random-init control and the spectral baseline.

**Hand-crafted pipeline** (`seeing_red/`): the original Seeing Red pipeline with six switchable modifications (Savitzky–Golay derivatives, zero-phase filtering, an adaptive heart-rate ceiling, CHROM colour source, per-user reference beats, and retuned classifiers), plus a strict mode that fits the scaler on enrolment data only. See `seeing_red/CHANGELOG_v2.md`.

**Known leakage in the hand-crafted pipeline (documented, not fixed):** the reference beat is averaged over all sessions, including the held-out one, and feature selection uses all data. The no-reference-beat results avoid the first leak, and the strict mode avoids the scaler leak. The foundation-model experiment does not have these leaks.

## Status

| Experiment | Status |
|---|---|
| Frozen foundation models on Seeing Red | Done (results above) |
| Hand-crafted Seeing Red re-run under the same protocol | Pending |
| Paired test: Pulse-PPG vs random init | Pending |
| PaPaGei-S preprocessing check | Pending |
| Wrist PPG on PPG-DaLiA (cross-activity) | Code ready, pending |

## Reproduce

```bash
pip install -r requirements.txt
# pymrmr: pip install numpy Cython && pip install --no-build-isolation pymrmr

# Foundation models on Seeing Red
python scripts/seeing_red_fm.py --extracted <extracted/> \
    --papagei_repo <clone> --papagei_weights papagei_s.pt \
    --pulseppg_repo <clone> --pulseppg_ckpt <checkpoint_best.pkl> \
    --out results/seeing_red_fm

# Hand-crafted pipeline
python scripts/run_seeing_red.py --extracted <extracted/> --workdir runs_sr --variants core --seeds 1 2 3 --n_enrol 5
python scripts/summarize_seeing_red.py --workdir runs_sr

# PPG-DaLiA
python scripts/dalia_verification.py --dalia_root <PPG_FieldStudy> \
    --papagei_repo <clone> --papagei_weights papagei_s.pt \
    --pulseppg_repo <clone> --pulseppg_ckpt <checkpoint_best.pkl> --out results/dalia
```

Or open the notebooks in `notebooks/` on Google Colab.

**Data:** Seeing Red ([github.com/ssloxford/seeing-red](https://github.com/ssloxford/seeing-red)), PPG-DaLiA ([UCI](https://archive.ics.uci.edu/dataset/495/ppg+dalia)).
**Weights:** PaPaGei ([Zenodo 13983110](https://zenodo.org/records/13983110)), Pulse-PPG ([Zenodo 17345536](https://zenodo.org/records/17345536)).

## References

- Lovisotto, Turner, Eberz & Martinovic. Seeing Red: PPG Biometrics Using Smartphone Cameras. CVPRW 2020. [arXiv:2004.07088](https://arxiv.org/abs/2004.07088)
- Saha, Xu, Mao, Neupane, Rehg & Kumar. Pulse-PPG: An Open-Source Field-Trained PPG Foundation Model. IMWUT 2025. [arXiv:2502.01108](https://arxiv.org/abs/2502.01108)
- Pillai et al. PaPaGei: Open Foundation Models for Optical Physiological Signals. ICLR 2025. [arXiv:2410.20542](https://arxiv.org/abs/2410.20542)
- Reiss et al. Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks (PPG-DaLiA). Sensors 2019. [doi:10.3390/s19143079](https://doi.org/10.3390/s19143079)
- de Haan & Jeanne. Robust Pulse Rate From Chrominance-Based rPPG. IEEE TBME 2013.
