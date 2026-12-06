# Pre-registration — personalised, context-aware emotion-mixture forecasting
Written 2026-11-21, before any test-participant outcome is opened. Commit this file and `split.csv` before the final run.

## Question
Beyond the video itself, can **context** (previous clip, position in the session), **the person** (own history, similar people) and **unusual body signals** (heart rate, sweat, blink bursts [pupil/eye movement removed by v1.2] — each used only when unusual *for that person*) improve the forecast of a person's emotion percentages (rank-weighted mixture of the ≤3 emotions reported)?

## Data and split
- Population: participants with ≥1 clean trial in `labels_train.csv` (all `TESTSUBJECT` participants removed). Emotion-mixture analyses: cohorts 2–5 (self-reports), trials with ≥1 report.
- `split.csv`: 253 **dev** (5 CV folds) / 63 **test** participants, assigned by a salted hash, stratified by cohort. The 19 pilot participants are in dev.
- **Dev people** are used for every fit, selection and tuning step (grouped CV by participant, and by theme for content models). **Test people** are used once, at the end, with a frozen model.
- Clip priors, content models, person/neighbour statistics and every normalisation are computed from dev (or train folds) only. A test person's own trials appear only as calibration trials (their first `N_CAL`=20 chronologically) in the "known individual" protocol.

## Protocols (primary results are on test)
- **P1 unseen person, cold start:** no calibration trials.
- **P2 known individual:** first 20 trials of the person are calibration; evaluate all later trials.
- **P3 unseen theme:** content model trained on dev themes only, evaluated on held-out themes (dev CV; one final run on the locked 20% of themes `theme_split.csv`).
- Signals (HR, GSR, blinks from raw EEG; no eye-tracker data) are extracted for **all** participants without labels; the test people's signals are never inspected before the freeze.

## Models compared (each adds one component; paired by participant)
global prior → video/content prior → + context (previous clip, position/tiredness) → + person (expressiveness, emotion tendencies, own history) → + similar people (collaborative filtering; demographics and/or response similarity) → + **gated body signals**.

## Primary metric and decision rule
Trial-level KL (nats) between the rater's mixture and the forecast. A component "helps" if the **participant-bootstrap 95% CI of the paired KL difference excludes 0 and the mean gain is ≥ 0.01 nats**. Secondary: top-1 vs first-ranked emotion, valence/arousal R², per-cohort and per-gender breakdowns. No other metric may be promoted after seeing results.

## Pre-specified gates (thresholds may be tuned on dev only, then frozen)
- Heart rate: video-window HR change above the person's own 85th percentile.
- Sweat: valid GSR window (≥ 80% valid samples, sentinel masked, SenseBox voltage→µS) **and** a rise above the person's 90th percentile of SCR amplitude.
- Blinks (raw CURATED EEG): ≥ 3 blinks within any 3-s span of the 10-s video window.
- ~~Pupil/eye movement above the person's own 90th percentile~~ and ~~calm eyes~~: **REMOVED by amendment v1.2 (eye data must not be used).**
- A gate off ⇒ the body signal contributes exactly zero to the forecast.

## Rules
1. No iteration on test: one run, all results reported, including nulls.
2. Known contamination: aggregate label-level explorations (before this file) used all participants; mitigation: all new modelling is dev-only, and no test participant's signal or per-trial outcome has been looked at.
3. Any change after the freeze (code, thresholds, features) invalidates the test and must be reported as such.
4. Results are described with their power: with ~60 test people the minimum detectable within-person correlation is ≈ 0.07.

## Amendment v1.1 (2026-11-21, still before any test outcome was opened)
1. **Known-individual protocol is prequential:** the forecast for a person's trial t uses only that person's earlier trials (running state, long-memory trait, first-20 calibration); scored on trials after their 20th, and as a history-length curve. The context-gated expert weighting ("agent": weights depend on history length, prior uncertainty, position, expressiveness) is part of the base model.
2. **Frozen hyper-parameters (from dev):** running-state decay 0.9, trait decay 0.98, calibration 20 trials, smoothing 3 pseudo-counts, L2 on class biases 1e-3.
3. **Components dropped from the final model** because they gave no dev gain (reported as negatives, not re-tested on test): previous-clip mixture, tiredness temperature, collaborative-filtering neighbours (cosine, agreement, demographic).
4. **Gates:** primary test = all five gates jointly (one test). The five single-gate contrasts and the ungated comparison are exploratory, Holm-corrected. The pilot (19 dev people) produced one lead, calm eyes, which is a hypothesis, not a result. Gates are fitted jointly with the base model (no nested fit).
5. Gate signals are extracted for every participant without labels using `extract_gates.py` (thresholds are per-person quantiles of the person's own signals; no label is used).

## Amendment v1.2 (2026-11-21, test still unopened)
Organisers' notice (2026-11-21): the eye-tracking data (pupil, gaze, optical axes) is misaligned with the other modalities AND with the video timestamps, will not be fixed in the next two weeks, and must not be used.
1. All **eye-tracker-derived gates are removed** (eye/pupil movement, calm eyes). The gate family is now **heart rate, blink burst (raw CURATED EEG), sweat**. The primary test is the three gates jointly; single-gate and ungated contrasts stay exploratory (Holm).
2. The pilot "calm eyes" lead is **withdrawn**; with the remaining gates the pilot shows no gain (all 3 gates +0.0007 to +0.012 nats; heart rate 0; sweat +0.002 n.s.; blink burst +0.002 to +0.004, worse).
3. No eye-tracker channel is read by `extract_gates.py` any more. Blinks come from Fp1/Fp2 EEG, heart rate from ECG, sweat from GSR.
4. The decision rule (CI excludes 0 and gain >= 0.01 nats) is unchanged. With the pilot null, the expected outcome is a null; it is reported either way.

## Amendment v1.3 (2026-11-21, test still unopened): corrected GSR validity rule
An earlier validity rule (|reading| > 1 V = invalid) wrongly discarded valid high-conductance readings; the pilot audit and earlier statistics that used it are corrected.
1. A GSR sample is **invalid only if non-finite or <= -2.14e6 uV** (the first knot of the SenseBox table; the real sentinel is -2,147,483.648 uV). Readings beyond +-1 V are valid. Conversion to microsiemens uses the organisers' voltage-to-resistance table.
2. The **sweat gate** is evaluated only on participant-days with a **usable sensor**, decided from the signal alone (no labels): clamped fraction < 20%, median level >= 1.5 uS, SD of 1-s means >= 0.05 uS (flat or floor-pinned sensors are excluded). In the 19-person pilot 13 are usable (P203, P306 clamped; P190, P298, P303, P163 flat/floor-pinned).
3. SCR amplitude threshold per person: own 90th percentile over usable trials. Everything else is unchanged.
4. The gate job is `gates/` + `job.json` in the team repo (branch `gates-job`); it reproduces the pilot heart-rate and blink features exactly (max difference 0) and applies rule 1 above.

## Amendment v1.4 (2026-11-21, test still unopened): what the full-dataset gate extraction revealed, and a disclosure
- The gate job ran on the HABS GPU on `main` (merge `85e15dd`; job `...20261121T114921-71dc8b`): 596 participant-days, 354 participants, 30,252 trials, 0 failures, 2.3 min of compute (6 min incl. start-up). Its output equals the local extraction for the 19 pilot people (max difference 4e-15).
- **Disclosure:** after the job, aggregate descriptive counts (rows, missing rates, GSR quality categories) were computed over ALL participants, including the locked test people, using no labels and no per-person results. No test participant's labels, per-trial outcomes or per-person signals have been examined. All modelling and evaluation since then used the 253 dev people only.
- Full-dataset GSR quality (596 participant-days): usable 59%, clamped >= 20% in 23%, flat or floor-pinned in 17%.
- **Dev result (165 dev people, 10,517 trials, joint fit, `20_full_eval.py`):** base agent KL 0.955; all three gates -0.0005 [-0.0013, +0.0001]; heart rate -0.0003 [-0.0007, 0.0000]; blink burst -0.0005 [-0.0013, +0.0001]; sweat 0.0000 [-0.0003, +0.0004]; same signals ungated -0.0010 [-0.0028, +0.0004]. None meets the decision rule (CI below 0 and gain >= 0.01 nats). The primary test therefore stays as specified (all three gates jointly, once, frozen) and a null is the expected outcome.

## Amendment v1.5 (2026-11-21, test still unopened): freeze specification, written BEFORE the v2 gate data exist
Written after the v2 extractor was validated on the 19-person pilot and before the full-dataset v2 extraction was run. Nothing below was chosen after seeing a v2 dev result.
1. **New gate: CALM (breathing + heart-rate variability).** Extracted label-free by `gates/extract.py` v2 (team repo, branch `gates-job-v2`, commit f349f5d; the v1 columns are unchanged, difference 0 on 856 pilot trials). Per trial: RMSSD of the R-R intervals in the 10-s video window (>= 5 beats), breathing rate and breath-interval CV in the 20-s window -5..+15 s (>= 3 breaths, respiration belt). `calm_score` = mean of the available z-scores (within person) of [log RMSSD, -breathing rate, -breathing irregularity], needing >= 2 of the 3. **Gate on = calm_score >= the person's own 80th percentile**; off (and zero contribution) when the score is missing.
2. **EEG add-on (continuous, not gated).** 18 features per trial from blink-free 1-s epochs of PREPROCESSED EEG (>= 4 clean epochs of 10; an epoch within 0.4 s before / 1.4 s after a blink is dropped): log10 power in delta 1-4, theta 4-8, alpha 8-13, beta 13-30 Hz over frontal (Fz,F3,F4), central (C3,C4), parietal (Pz,P3,P4), occipital (O1,O2,POz), plus frontal alpha asymmetry (log alpha F4 - log alpha F3) and frontal log theta/beta. Standardised within person; mapped to the 12 emotion logits by a full 18 x 12 ridge matrix, fitted jointly with the base agent. Missing features contribute zero.
3. **Frozen base model** = the context-gated agent with video prior, person calibration (20 trials, beta 3), running state (lambda 0.9), long trait (lambda 0.98), temperature by position and expressiveness, and trust weights; previous-clip, rating-state and neighbour terms are dropped (v1.1). Gate terms use 2 parameters per gate on the arousal/valence axes with ridge 0.03.
4. **The only quantity that may be tuned on dev is the EEG ridge, over {0.003, 0.03, 0.3}** (lowest dev KL wins). No other component, threshold or percentile is changed after seeing v2 dev results; if an improvement idea arises, it is written here as a new amendment first, then evaluated on dev only, and reported even if it fails.
5. **Primary test (one):** the four gates jointly (heart rate, blink burst, sweat, calm) on top of the base agent, the paired-by-participant bootstrap, decision rule CI excludes 0 AND gain >= 0.01 nats. **Exploratory (Holm-corrected as one family):** each single gate, the ungated version of the same signals, and the EEG add-on at the dev-selected ridge. Reference rows: global prior, video prior only.
6. **Locked-test run:** `OPEN_TEST=1 python 20_full_eval.py --frozen --eeg-ridge R` from `personalize/`; trains on all 253 dev people, scores the 63 test people once (trials after each person's 20th), refuses to run twice, and writes `out/TEST_OPENED` with the SHA-256 of PREREG.md, split.csv, 20_full_eval.py, lib.py and common.py. The team signs off before it is run.
7. **Disclosures.** (a) The v2 extraction covers all 354 participants, including the 63 test people; it is label-free and only aggregate descriptive counts are looked at before the test is scored. (b) Per-person standardisation and percentile thresholds use the person's whole session of body signals (no labels, no outcomes), i.e. a transductive, not a causal, normalisation; it cannot leak labels, but a deployed system would need a running (causal) version. (c) On the 19-person pilot the evaluation script was dry-run only to check that it executes (results kept in `out_v2pilot/`, 19 people, not interpreted).
8. **Expected outcome:** the heart-rate, blink and sweat gates were null on 165 dev people (v1.4); a null primary test is expected. A positive finding for calm or EEG would be a new lead needing replication, not a conclusion.

## Amendment v1.6 (2026-12-06, test still unopened): v2 dropped, final frozen specification, authorisation
1. **Calm gate and EEG add-on are DROPPED.** The v2 extraction (v1.5) can no longer be run: the team repo's clean-up on 2026-11-27 removed `job.json` and the gates-only mode of `process.py`, and a GPU run on `main` now launches the whole NOESIS-Trace pipeline; the hackathon ends 2026-12-06. No v2 data from the full dataset exist, none were looked at; the 19-person pilot dry run (v1.5, item 7c) remains uninterpreted. Items 1, 2 and the EEG parts of items 4, 5 of v1.5 are void.
2. **Primary test (one):** the **three v1 gates jointly** (heart rate >= own p85, blink burst, sweat on usable GSR >= own p90) on top of the frozen base agent (v1.5 item 3), as in v1.2 / v1.4. Exploratory (Holm, one family): each single gate and the same signals ungated. Reference rows: global prior, video prior only. Decision rule unchanged (paired participant bootstrap; CI excludes 0 AND gain >= 0.01 nats). Expected outcome: a null (dev: -0.0005 nats).
3. **One code change before opening, disclosed:** `lib.py` computed the clip-mean arousal behind the expressiveness feature over every loaded row, which in test mode would include the test people's own ratings. It now uses DEV raters only. In dev mode only dev rows are loaded, so dev results are identical by construction (checked by re-running dev with the final code). The frozen-mode check for `--eeg-ridge` is required only when EEG features exist.
4. **Test protocol:** `OPEN_TEST=1 python 20_full_eval.py --frozen` from `personalize/`. The clip prior, all normalisation constants, the emotion axes and the stacker are fitted on the 253 dev people only; test people contribute only their earlier trials (prequential) and their label-free body signals; scored on trials after each person's 20th. Runs once (`out/TEST_OPENED` with SHA-256 of PREREG.md, split.csv, 20_full_eval.py, lib.py, common.py). All numbers are reported, including nulls.
5. **Authorisation and limits.** The freeze and the single opening were authorised by Youssef El Otmani on 2026-12-06. The team sign-off required by v1.1 was NOT obtained (deadline day). Per-person standardisation of body signals is transductive (whole session, no labels), as disclosed in v1.5 item 7b.
