# HMS v1/v2 Phase 6 evaluation report

## Objective measurements

The reproducible runner trained both architectures on the same deterministic
generated demo corpus (18 utterances, 32.11 seconds), labels, 22.05 kHz / 5 ms
features (8 mcep, 3 aperiodicity bands), seed, score cases, and builtin vocoder.
Three renders per targeted case were timed (Python 3.11.2, NumPy 2.4.6,
Linux x86_64 sandbox).

| Measurement | v1 HMM-GMM | v2 HSMM-GMM |
|---|---:|---:|
| Targeted cases rendered successfully | 5 / 5 | 5 / 5 |
| Median total render time for five cases | 0.049 s | 0.069 s |
| Invalid audio/F0/SP/AP values | 0 | 0 |
| Synthesis failures | 0 | 0 |
| Acoustic-aligned state runs | 461 | 419 |
| Sparse or prior-backed states (support threshold 5) | 32 | 49 |

The targeted cases cover sustained vowels and note changes, /m/-/a/ transitions,
a 30 ms consonant, multiple phones sharing a note, and a same-phone note
boundary. Detailed per-case timing, state/phone transitions, duration
histograms/PMFs, sparse-state support, and pre-/post-MLPG trajectory deltas are
in the generated JSON and NPZ diagnostics. State-run observations are inferred
by acoustic alignment on the labeled corpus; they are **not** independently
annotated state-duration ground truth. No aggregate winner is computed.

## Human listening observations

No human listening observations were collected for this automated run. The
blind set contains five randomized A/B pairs with pairwise attenuate-only RMS
matching and a peak ceiling. Original synthesizer audio is preserved separately
as NumPy arrays; only listening copies are level-adjusted. Record preferences,
no-preference, transition observations, and artifacts in
`artifacts/hms-phase6/human_listening_template.csv`. The A/B mapping is in
`artifacts/hms-phase6/private_answer_key.json`, outside the blind-listening
folder. Do not interpret this report as a perceptual result.

## Known limitations

- This is a generated demo singer; results do not establish behavior on real
  voices or held-out speech/singing material.
- Duration alignments are model-derived and in-sample, not state-annotated truth.
- V2 uses Viterbi hard-EM; no marginal likelihood or soft-EM comparison was
  performed.
- V2 still lacks context/backoff tiers, learned pitch deviations, GV/GM, and
  source-aware synthesis. The objective suite records these unsupported paths.
- Timing is from one sandbox run and is workload/hardware specific. In this
  measurement v2 is slower on the five-case render suite; no speed or quality
  improvement is claimed.

## Possible causes of artifacts

Sparse/prior-backed duration states, constrained-MAP allocation for short phone
budgets, hard-EM state boundaries, MLPG smoothing across phone transitions, and
the shared low-dimensional features/vocoder are plausible causes to inspect.
No cause is assigned without listening evidence.

## Recommended next experiments

1. Collect blinded listener ratings and report preferences, ties, and
   inter-listener disagreement before considering a perceptual claim.
2. Repeat on a held-out real corpus with reviewed phone and state boundaries.
3. Investigate low-support duration states and compare calibration by phone
   class and duration range.
4. Inspect matched consonant/vowel transitions alongside saved before/after
   MLPG trajectories.
5. Prioritize forward-backward only if these diagnostics identify a concrete
   hard-EM alignment instability that posterior training could address.

## Reproduction

```bash
HMS_NO_AUTO_BUILD=1 .venv/bin/python tools/evaluate_hms_listening.py \
  --out artifacts/hms-phase6 --seed 31 --blind-seed 971 --repeats 3
```

The generated audio/models are ignored by Git and remain available in the local
workspace. The complete report is `artifacts/hms-phase6/REPORT.md`; raw audio,
blind copies, answer key, model files, duration SVGs, and trajectories are in
the same output directory. The benchmark runner records Python, NumPy, platform,
feature, corpus, and seed metadata in `report.json`.
