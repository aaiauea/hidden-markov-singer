# HMS v2 proposal: explicit-duration HSMM-GMM

**Status: reviewed specification; Phases 1–6 implemented on the active
work branch.** This document remains the mathematical and architectural
specification. The implementation includes explicit duration PMFs, segmental
Viterbi decoding, per-unit Viterbi hard-EM, corpus-cache integration, versioned
v2 serialization, architecture dispatch, best-path-score corpus evaluation,
score-conditioned synthesis through shared MLPG/WORLD components, and matched
v1/v2 duration/trajectory/runtime diagnostics with a randomized blind listening
set. Human listening remains pending; no perceptual improvement is claimed.
Segmental forward-backward/soft-EM, duration-context conditioning, and
v1-to-v2 migration remain out of scope; migration is intentionally not
performed.

## 1. Scope and non-goals

| Version | Acoustic sequence model | Status / compatibility |
|---|---|---|
| **HMS v1** | Left-to-right HMM with diagonal or tied-diagonal GMM emissions; self-loop duration behavior | Existing implementation and model format remain supported and unchanged. |
| **HMS v2** | Left-to-right explicit-duration HSMM with the same GMM emission family and compatible feature/MLPG path | A new architecture and model format; trained separately. A v1 model is not a v2 model. |

This proposal concerns the **acoustic phone/context model**. It does not replace
the vocoder, WORLD analysis, feature transforms, score/label format, pitch
sources, MLPG solver, optional GV/GM, or the separate source/excitation
subsystem. V2 should reuse compatible components where their contracts fit,
while keeping architecture-specific code and state-duration data separate.

No neural-network runtime or new scientific dependency is proposed. The runtime
remains Python + NumPy (+ the repository's existing PyYAML), CPU-only. Python's
standard-library math functions are sufficient for scalar duration-CDF work;
no SciPy, librosa, PyTorch, or TensorFlow is needed.

## 2. Existing HMS v1 architecture and pipeline

The repository's detailed component reference is [HMS architecture](architecture.md).
This section records the data flow and the duration semantics relevant to v2.

### 2.1 Training: corpus to v1 model

1. **Read and validate labels/audio** — `hms.core.labels` parses utterances,
   phone segments, score notes, gaps, and time units. `Trainer` resolves WAVs
   and rejects a sample-rate mismatch rather than silently resampling.
2. **Analyze each utterance** — the selected vocoder backend produces framewise
   `f0`, spectral envelope `sp`, and aperiodicity `ap`. The default backend
   resolution is `auto` (WORLD when available, otherwise the built-in NumPy
   backend); MLSA is another NumPy synthesis option.
3. **Encode compact features** — `FeatureSpec` maps the spectra to static
   `[note-relative log-F0, mel cepstra, mel-band aperiodicity]` vectors. The
   default spectral envelope uses 30 mel cepstra sampled on a 60-band mel grid;
   F0 during training is represented relative to the score note, with voicing
   held separately. Optional delta and delta-delta streams are generated from
   these statics.
4. **Align frames to phones and normalize** — label boundaries are mapped to
   analysis frames. Corpus-wide static moments determine a shared offset and
   scale; dynamics are regenerated from normalized statics. Training uses a
   temporary disk-backed feature cache to avoid keeping full audio/spectra or
   all frame matrices resident in memory.
5. **Pool acoustic units** — normalized frame slices are grouped by phone.
   Each eligible phone receives its own HMM. A class backoff HMM is trained
   from pooled sequences for each represented phoneme class. Optional tiers
   add observed sparse phone contexts (triphones/one-sided diphones), a global
   backoff, and/or the same acoustic units partitioned by the scored-note pitch
   bin. These tiers share the feature space and GMM/HMM trainer and are off by
   default where configured.
6. **Fit the HMM state sequence and emissions** — a phone boundary is known;
   the state boundaries inside it are hidden. The default embedded
   **Viterbi/segmental-k-means** trainer begins with a duration-proportional
   split, then alternates monotone left-to-right Viterbi segmentation with a
   per-state GMM refit. `baum_welch` is an alternative: forward-backward state
   posteriors become weights for GMM re-estimation. Each state's voicing
   probability and log run-length mean/variance are also estimated.
7. **Fit other voice statistics** — the separate phone-total-duration model
   records per-phone log-duration statistics, and the pitch/vibrato and
   optional global-variance statistics are collected. The total-phone model is
   distinct from HMM state residence statistics.
8. **Serialize** — `HMSModel.save` writes readable `model.yaml` metadata/indexes
   plus compressed numeric archives (`hmm.npz` and optional backoff/context/
   pitch files). The current acoustic model format is version 4. The model
   records feature geometry, normalization, training settings, tiers and
   inventory; NumPy arrays carry GMMs, self loops, per-state duration moments,
   and voicing probabilities.

### 2.2 v1 duration semantics (important distinction)

V1 has duration-related behavior, but **not explicit state-duration decoding**:

- A self-loop gives each state a geometric residence-time distribution
  implied by its loop probability. The implementation estimates a loop using
  the aligned mean run length (`1 - 1/mean`, clipped to keep states reachable).
  Optional `allow_skip` adds a two-state forward edge.
- V1 also stores each aligned state's mean and variance in log frames. These
  moments inform state-duration proportions; they are not evaluated as an
  explicit duration probability during ordinary decoding.
- When synthesizing a score with known phone timing, `Synthesizer.plan` resolves
  the HMM tier and uses `DurationModel.allocate` to divide the fixed phone
  frame count according to the learned state proportions. It emits a
  deterministic state sequence; it does **not** run acoustic Viterbi, because
  there are no observed acoustic frames at synthesis time.
- When a score lacks usable timing and `duration_mode="model"` is selected,
  the separate phone-level log-normal `DurationModel` predicts total phone
  frames. It still uses v1 state proportions to split them.

The existing total-phone-duration predictor must not be confused with v2's
per-state explicit duration distributions.

### 2.3 v1 inference and rendering

1. Parse score timing (or predict phone totals in model-duration mode), fill
   gaps as silence, and map each phone duration to frames.
2. Resolve each phone occurrence through the existing hierarchy: optional
   pitch-conditioned context, context, dedicated phone, class backoff, then
   optional global backoff. Context edges use silence; there are no separate
   BOS/EOS symbols.
3. Allocate state frame counts using the selected HMM's duration proportions.
   Repeat phone/state/note/segment identities to form the frame plan.
4. For each planned state, select a GMM prediction: dominant mixture component
   by default, or marginal mixture moments when requested. This produces
   per-frame means/variances for static and dynamic streams.
5. Run the NumPy MLPG solver to obtain normalized static trajectories; optionally
   apply GV optimization or GM matching, then denormalize and decode to WORLD
   `sp`/`ap` parameters.
6. Score notes supply target F0 by default; learned note-relative deviation,
   state-mean pitch, vibrato, or an authoritative external F0 track are optional
   paths. State voicing probabilities and phone definitions supply voicing.
7. Pass `(f0, sp, ap)` to the selected vocoder and render audio. The independent
   source-model branch, when requested, predicts excitation from its own source
   model and plugs into compatible NumPy vocoders; it is not the acoustic HMM.

V1's HMM/GMM, MLPG, and vocoder are separately testable. Its baseline
benchmark is `tools/bench_viterbi.py`; current regression suites include
`test_hmm.py`, `test_hmm_viterbi.py`, `test_hmm_training_equivalence.py`,
`test_model.py`, `test_generation.py`, and `test_synthesis.py`.

## 3. Proposed v2 model: HSMM-GMM

### 3.1 State and transition model

Keep the current left-to-right state order, GMM emissions, optional skip
structure, and phone/context/backoff unit hierarchy. Replace each state's
self-loop residence mechanism with an explicit positive-integer duration
probability mass function (PMF).

For one phone unit, let `z_k` be the state for run `k`, `d_k >= 1` its number of
frames, and `x_0...x_(T-1)` its feature vectors. A state is visited at most once
under this acyclic left-to-right topology. Let `A(i)` be the permitted next
states from completed state `i`, and `q_ij` the transition probability. For
each row, probabilities over `A(i)` plus its permitted terminal outcome sum
to one. In the current topology only the final state can transition to END;
optional skips jump over an interior state but still reach the final state.
The initial distribution is `pi_0=1`, `pi_j=0` for `j>0`. Let `p_j(d)` be a
normalized PMF on positive integer durations and `b_j(x)` the existing GMM
emission density. For a legal segmentation with final state `z_K=S-1`:

```text
log P(x, z, d | M) = log pi[z_1]
  + sum_(k=1..K) [log p[z_k](d_k)
                  + sum_(r in run k) log b[z_k](x_r)]
  + sum_(k=2..K) log q[z_(k-1), z_k]
  + log q[z_K, END]
```

Runs partition all `T` frames contiguously (`sum d_k=T`), states follow the
allowed topology, and the path must terminate at the final state. With no skip
edge, every state must be visited in order. There is no self-loop in addition
to `p_j(d)`: duration is represented once, not double-counted. For a
non-final state, transition probabilities are normalized over its permitted
forward successor(s); for the final state, `q_(S-1,END)=1` unless the topology
is deliberately extended. Thus the no-skip chain has deterministic transitions
and the learned duration PMFs carry its residence-time model.

This factorization assumes, conditional on state `j`, a duration drawn from
`p_j` independently of the frame emissions, with frame emissions conditionally
i.i.d. from `b_j`. It also assumes duration depends on state identity only—not
on note length, score tempo, neighboring phones, or position within the phone
beyond which state is active. These are modeling assumptions, not consequences
of moving from HMM to HSMM. Test duration calibration across phone classes,
score durations/tempo, and speaker data before adding duration covariates; such
conditioning would change the model and parameter/data requirements.

Define `F[t,j]` as the best log score for frames `[0,t)` segmented into legal
runs and ending with a completed run in state `j`; `t` is an exclusive frame
boundary, `0 <= t <= T`. Let `E_j(a,b)=sum_(r=a..b-1) log b_j(x_r)`, computable
by prefix sums, and initialize a virtual node `START` with `F[0,START]=0`.
`START` has only the edge to state 0, with probability `pi_0=1`; it has no
emission or duration. For `t>=1`:

```text
F[t,j] = max_(d=1..t) {
           log p_j(d) + E_j(t-d,t)
           + max_(i in Pred(j)) [F[t-d,i] + log q_ij]
         }
```

where for `j=0` the only predecessor is `START`, and that candidate is legal
only at `t-d=0`; ordinary predecessors of other states are completed model
states with finite `F`. This gives `F[t,0]= -inf` for `t>0` when there is no
re-entry transition, as required. Use `d <= min(Dmax,t)` only if a finite
support/tail policy is explicitly defined; the exact initial algorithm uses
all `1 <= d <= t`. The complete path score is
`F[T,S-1] + log q_(S-1,END)`; if this is `-inf`, the duration/topology
combination cannot explain that segment length. Store the maximizing duration
and predecessor for backtrace. Prefix sums make each segment emission sum O(1).

This recurrence yields a **Viterbi best-path score**, not the marginal
sequence log likelihood. A proper HSMM likelihood must sum over all legal
segmentation paths with a log-sum-exp recurrence, and posterior duration/state
counts require forward-backward. V1 `log_likelihood` marginalizes state paths;
therefore v1/v2 likelihood comparisons must use marginal HSMM likelihood, not
Viterbi score. Forward-backward may be deferred, but evaluation must then label
its metric as a best-path score and not call it likelihood. A separate
segmental forward/backward recurrence should be tested before its outputs are
used for statistical M-steps.

### 3.2 Duration distribution investigation

Candidate families for per-state frame duration `d`:

| Family | Advantages | Risks / use |
|---|---|---|
| Geometric (implicit v1 residence) | Very compact; memoryless; exact matched baseline with `p(d)=(1-a)*a^(d-1)` for v1 self-loop `a` | Has no explicit shape beyond one mean and reproduces v1's central limitation. Keep as a v2 baseline/comparison, not the goal. |
| Poisson / negative binomial on `d-1` | Integer support; PMFs can be evaluated with `math.lgamma`/recurrence; NB handles overdispersion | Moments can imply invalid/unstable NB parameters for sparse or underdispersed samples; requires floors and fallback rules. |
| Smoothed empirical categorical histogram | Captures skew/multimodality without a functional assumption | Needs pooling/smoothing and a long-duration tail rule; support and parameter count grow with the cap. |
| Discretized log-normal (candidate) | Compact two-parameter representation; positive skew can be tested; CDF-based PMF needs no scientific dependency | Rounded/truncated support complicates fitting and stable tails; skew and fit quality are not established for these run lengths. |

A discretized log-normal is a **candidate, not a settled recommendation**.
One precise construction starts with `Y ~ LogNormal(mu,sigma)` and rounds to a
positive integer conditional on `Y >= 0.5`: for `d=1,2,...`,

```text
p(d) = [Phi((ln(d+0.5)-mu)/sigma)
        - Phi((ln(d-0.5)-mu)/sigma)] / [1 - Phi((ln(0.5)-mu)/sigma)]
```

where the numerator's lower endpoint for `d=1` is `ln(0.5)`. This partitions
`[0.5,infinity)` into half-frame bins and normalizes on positive integer
support. Require `sigma > 0`; a variance floor alone needs a justified scale and
can materially affect near-deterministic states. This is a model of rounded
continuous durations, not the same estimator as fitting a log-normal directly
to observed integer run lengths.

V1's sample mean/variance of `ln(d)` is **not** the MLE for this discretized,
truncated PMF. It may be a deterministic initializer, but the estimator must be
specified and evaluated: options include constrained numerical maximization of
`sum_r log p(d_r)` using a small NumPy-only search, method of moments calibrated
for the rounding/truncation, or a smoothed empirical PMF. Record the estimator,
parameter constraints, count, and any shrinkage metadata. A nearly zero-variance
sample, a single observation, and durations concentrated at one frame require
explicit handling. Python `math.erf`/`erfc` can form normal CDF values without
SciPy, but naive subtraction in the far tail is cancellation-prone/underflows;
implement stable log interval probabilities (or choose a family with robust
recurrences) and test extreme parameter ranges.

For initial exact decoding evaluate all integer durations through the phone
length (`d <= T`); do not truncate and renormalize a finite prefix, which would
change the model. Only introduce finite `Dmax` after benchmarks justify it and
a mathematically valid tail/overflow treatment is specified. In likelihood or
MAP decoding, the PMF remains normalized on its infinite positive support; the
finite sequence merely limits candidate durations to `T`.

Do not freeze this choice without measurement. Compare discretized log-normal,
negative-binomial/Poisson, smoothed categorical, and geometric baselines on
matched splits. State-level held-out duration likelihood/calibration requires
known internal state boundaries; phone labels alone do not provide these. Use
controlled synthetic sequences with known latent runs or independently
annotated state boundaries for that metric. On ordinary held-out phone labels,
compare the model-implied total phone-length distribution against observed
phone lengths, and report acoustic likelihood separately. Do not estimate
“ground truth” state duration by aligning with the same model being evaluated;
that is circular. Include tail/overflow behavior and decode runtime. Keep
parameterization and estimator names/versioned in the model so later
experiments cannot reinterpret saved values.

### 3.3 Estimation and sparse-data policy

A first trainable version could use **segmental-Viterbi / hard EM**, but this
is a pragmatic estimator, not exact HSMM maximum-likelihood training:

1. Use labeled phone boundaries as fixed outer boundaries. Initialize each
   occurrence with a legal path that reaches the final state and assigns at
   least one frame to every visited state. V1's proportional split can create
   empty states for short spans and is not sufficient as-is. If a span is
   shorter than every legal complete path, record it as unsupported or apply a
   separately specified short-span policy; do not invent zero-frame durations.
2. Initialize GMMs as v1 does, compute framewise emission log likelihoods, and
   align each occurrence with segmental Viterbi under current duration and
   transition parameters.
3. Refit each state's GMM on assigned frames, estimate duration parameters
   from complete aligned runs, and estimate allowed transition probabilities
   from completed-path counts with a declared prior. With the strict no-skip
   chain, transitions are deterministic (`q=1`); data cannot estimate them.
   With skips, apply smoothing only over permitted outgoing edges and preserve
   row normalization. A skipped state produces no duration sample.
4. Repeat deterministically. Viterbi-path scores are not marginal likelihoods;
   do not use monotonic EM-likelihood claims or a marginal-likelihood stopping
   test unless a correct segmental forward/backward computation is added.
   Hard-alignment stability and parameter stability are possible stopping
   criteria, with their limitations reported. Preserve GMM variance floors,
   mixture pruning, tied-diagonal support, and CPU-only operation.

Hard alignment makes duration estimates dependent on initialization and can
understate uncertainty; furthermore, the current phone labels constrain the
outer boundaries, and each state occurs at most once per phone example. Treat
aligned run durations as the estimator's training targets, not as directly
observed ground truth. Compare hard-EM estimates to controlled synthetic
sequences and, later, a forward-backward HSMM estimator. For duration-family
parameter fitting, state clearly whether the objective is exact discrete-PMF
likelihood or an approximation to it.

Each independently trained phone, context, pitch-conditioned, class-backoff, or
global-backoff unit needs valid duration/transition parameters. The existing
unit-resolution hierarchy may be reused, but every rung in a v2 bundle must be
an HSMM unit: an unseen exact context falls back to a trained v2 partial
context/phone/class/global HSMM (as configured), never to a v1 HMM. A fallback
unit may have a different state count and its own duration DP; backtrace state
IDs must be interpreted against the exact resolved unit, as v1 already does
for context-conditioned acoustic statistics. Sparse state support is
particularly acute when paths skip states. The proposed
class/state-position pooling is **not yet justified**: the same index need not
have the same acoustic/temporal role across phone classes, inventories, or
state counts, and a global duration prior may be inappropriate for silence
versus a vowel. Candidate policies are: (a) pool only units with identical
state count, topology, class and state index; (b) use explicit duration
hyperpriors by phoneme class and normalized state position; (c) reduce the
unit's state count before training; or (d) reject unsupported configurations.
The initial implementation supplies each phone's state-duration fitter with
an explicit prior derived from balanced partitions of observed phone-label
durations; local aligned-run counts, prior source and shrinkage metadata are
stored. This is only a sparse-support initializer, not a claim that the
positions share the same true duration law. Zero-count emissions are explicitly
bootstrapped/carried by the hard-EM trainer, with provenance in diagnostics.
Cross-phone/state pooling remains unimplemented.

The Phase-5 implementation retains a separate v1-style phone-total
`DurationModel` alongside the per-state HSMM PMFs, with an explicit factorization
by synthesis mode:

- With score timing, the score fixes `T`; state paths/durations maximize the
  HSMM duration-and-transition mass subject to summing exactly to `T`. The
  phone-total model is not consulted.
- With `duration_mode="model"`, the phone-total model predicts `T` once; the
  HSMM then chooses a legal state-duration path conditioned on that fixed `T`.
  The allocator does not multiply by another phone-total probability.

For MAP allocation, normalization over all state paths of a fixed total is
constant with respect to the candidate path and does not change the argmax.
The two duration estimators may still have calibration conflicts; comparison
and held-out calibration remain future evaluation work. The phone-total model
is serialized separately from HSMM state PMFs.

Baum-Welch for HSMMs is not part of the first implementation unless separately
specified. A correct segmental forward/backward M-step must estimate posterior
expected duration counts and transitions as well as GMM frame responsibilities;
reusing the HMM Baum-Welch routine would be mathematically wrong.

### 3.4 Duration-aware inference: observed alignment vs synthesis

“Viterbi inference” has two different data conditions in HMS and they must not
be conflated:

- **Observed acoustic sequence (training alignment):** use segmental Viterbi
  to find the best state runs given `x_0...x_(T-1)`, with phone boundaries
  fixed by labels. This returns the maximum joint state/duration path and its
  score, not a marginal sequence likelihood. **Evaluation:** report marginal
  segment likelihood only after implementing the log-sum-exp segmental
  forward algorithm (with the same phone-boundary conditioning and feature
  space); otherwise report a clearly named Viterbi best-path score. V1's
  forward likelihood and the v2 Viterbi score are not directly comparable.
  State whether a reported likelihood is the joint segment score/probability
  `P(x_0...x_(T-1), T | unit)` (the v1 forward recursion includes sequence
  termination/length probability) or the length-conditioned acoustic quantity
  `P(x_0...x_(T-1) | T, unit)`. Report both if useful; the latter requires
  subtracting `log P(T | unit)` computed by a duration-only sum over all legal
  paths. Do not compare one convention against the other.
- **Score-driven synthesis:** there are no observed acoustics to condition an
  emission Viterbi path on. Given a phone with fixed total frame count `T`,
  choose the highest-scoring legal duration/transition path under the duration
  and transition terms, subject to durations summing to `T`. This is a
  duration-only constrained MAP allocation (equivalently the same dynamic
  program with emission terms omitted), then feed its state IDs to the existing
  GMM-statistics → MLPG path. If duration sampling is later added, it must be an
  explicit synthesis option with a seed and must not change the default MAP
  behavior.

For fixed phone length `T`, the allowed topology must contain at least one
complete start-to-END path whose visited-state count is `<= T`, since every
visited state has duration `>=1`. With the ordinary no-skip chain this requires
`T >= S`; a **prefix** of states is not a legal complete path because it does
not reach END. The current optional one-state skip may still leave the minimum
complete path longer than a very short segment. This is a real incompatibility
with v1's allocator, which emits leading states for short durations.

Choose one explicit policy before implementation: (A) reject such a segment
with a useful error; (B) train/use lower-state-count HSMM variants for short
phones; or (C) add duration-independent skip edges to a terminal state path,
with carefully trained transition probabilities and tests. Do not silently
truncate to a nonterminal prefix, allow zero-frame durations, renormalize an
impossible path, or claim strict v1 behavior parity. Diagnostics should report
any fallback/variant selection.

For `duration_mode="model"`, predict total phone length from the selected
v2 duration factorization: either the HSMM-implied `P(T | unit)` or the
explicitly defined hybrid phone-level `P(T | phone)` alternative. Then run the
duration-only constrained MAP allocation for that `T`. Gaps, segment ordering,
note handling, pitch-conditioned unit resolution, voicing, MLPG, GV/GM, and
vocoder responsibilities otherwise remain the same.

## 4. Complexity and resource profile

Let `T` be frames in one phone occurrence, `S` its states, `E` the number of
allowed predecessor edges (O(S) for the current chain with optional skips), and
`D` the duration search span. With emission prefix sums, segmental Viterbi costs
`O(T * D * E)` time and `O(T * S)` score/backpointer memory per phone, plus
`O(T * S * K * F)` GMM emission evaluation (with `K` mixture components and
feature dimension `F`). For the first exact implementation `D=T`, giving
worst-case `O(T² * E)` duration-transition work (approximately `O(T² * S)` for
the chain), rather than HMM Viterbi's `O(T * E)` transition work. A later
bounded decoder has `D=min(Dmax,T)` and `O(T * D * E)` work, but requires a
valid tail/overflow policy. Use log-domain calculations in either case.

Duration-only synthesis DP uses the same upper-bound `O(T * D * E)` time and
`O(T * S)` backpointers, but omits GMM likelihood computation. The current
v1 proportional allocator is O(S) after the model is resolved. In practice,
phone durations and state counts are short, but worst-case benchmarks must
include long sustained vowels, long silences, many states, and large explicit
score durations. A decoder should use prefix sums and avoid Python allocation
inside the `(t,d,state)` loops where practical. A configurable duration cap
must have a documented overflow path; it must never make a requested segment
impossible without a clear diagnostic.

The asymptotic term `O(T*S*K*F)` is for diagonal-GMM frame emissions; it is
common to both architectures. HSMM transition/duration work adds the factor
`D` (with `E=O(S)` for the current sparse topology). Exact `D=T` has quadratic
cost in phone length, so “phone spans are usually short” is not a safe
performance guarantee for sustained notes or pathological labels.

A NumPy-oriented implementation can compute `ll[T,S]` once, then a float64
prefix sum per state; for each end boundary and destination state, form the
candidate duration scores as a vector and reduce over durations (and only the
small allowed predecessor set). This avoids allocating a `T x T x S` tensor
and avoids Python work per `(t,d)` candidate, though Python loops over `t` and
`S` may remain. Store compact integer back-duration/back-state arrays (`O(TS)`)
and use rolling score rows only if recurrence dependencies permit; do not
promise a pure vectorized O(T) algorithm. Prefix subtraction can lose relative
precision for very long sums; test against direct sums on stress cases. For
forward probabilities use stable `logaddexp`/log-sum-exp, and for duration
interval probabilities avoid naive tail-CDF subtraction.

Training additionally pays for repeated GMM fitting and repeated segmental
alignment. Memory is O(TS) for emission prefixes and backpointers per phone
(with temporary candidate vectors O(T)), if processed one unit occurrence at a
time. Compare run-time and peak memory to the existing
`tools/bench_viterbi.py` workload and add a v2 benchmark with identical
synthetic calls, plus a long-duration stress workload.

## 5. Serialization and compatibility plan

### 5.1 Identification and dispatch

- V1 models written today lack an explicit architecture marker and use
  `format_version: 4`; absence of the marker must continue to mean **v1**.
- Preserve v1 serialization output and its current loader behavior. Do not
  reinterpret v1 self-loop/duration arrays as HSMM parameters.
- Implementation choice: use an entirely separate `hsmm.yaml` manifest and
  `hsmm.npz` payload, with `architecture: hsmm_gmm_v2` and an independent
  HSMM container `format_version` (currently 2). The v1 `model.yaml` and its
  formats 2–4 remain untouched. `load_model` dispatches by manifest and rejects
  a directory containing both manifests; `HMSModel.load` remains the v1-only
  loader. The HSMM format loader accepts its earlier v1 container revision for
  backward compatibility.
- Keep compatible feature metadata, normalization, phoneme inventory,
  phone-total duration, pitch/vibrato, voicing, GV/GM and optional tier indexes
  where semantics are unchanged. Store HSMM state-duration and transition data
  in an architecture-specific archive such as `hsmm.npz` with explicit
  per-unit indexes, estimator identifier, support/counts, and duration support
  policy. Existing emission arrays may be reused only where their shapes and
  semantics match exactly.
- Add schema validation for required archive files, array names, dimensions,
  finite values, normalized GMM weights/transition rows/duration PMFs, and
  feature dimensions. Never guess an architecture from arrays alone.

The exact filenames/version number are implementation decisions; the invariant
is strict architecture dispatch and no ambiguous model interpretation. Avoid
constructing an HSMM by passing its arrays through `LeftToRightHMM.from_arrays`
or representing v2 as an `HMSModel` whose callers silently assume v1 methods.
Use an explicit v2 model/unit type (or a narrow architecture-neutral interface
with explicit type checks) and make CLI/API dispatch visible. No loader should
silently convert, fallback, or rewrite a v2 unit as v1.

### 5.2 Conversion and migration

There is **no automatic v1 → v2 model conversion**. A v1 model's self-loop
probability and two log-duration moments do not preserve the aligned duration
histogram, explicit transition counts, or v2 estimator/shrinkage metadata. A
conversion would fabricate information while appearing lossless. Retrain from
the original labels and WAVs for v2. The same corpus, phoneme inventory,
feature configuration, and random seed are useful for controlled comparison,
but do not guarantee identical latent states or synthesized output.

Users keep v1 model directories and can continue loading, evaluating, and
synthesizing them. Train v2 to a separate output directory; never overwrite a
v1 directory by default. Common feature extraction, GMM implementations,
normalization and MLPG may be shared after exact compatibility checks. An
HSMM must not be loaded by a v1-only build, and a v1 model must not be
silently upgraded when loaded by v2.

The standalone `hms/source` model family currently reuses HMM machinery and
its own serialization. It is not automatically upgraded to HSMM semantics by
this proposal; any v2 source-model bridge is a separate compatibility design.

## 6. Evaluation, tests, and benchmarks

Maintain independent v1 and v2 test/benchmark tracks. Existing v1 tests are
regression protection, not HSMM coverage.

### Required v1 non-regression gates

- Run the full current pytest suite and keep the pinned training-equivalence,
  HMM Viterbi, model round-trip, synthesis, MLPG, and CLI tests passing.
- Verify a legacy format-2/3/4 model still loads as v1 and that save/load and
  default synthesis preserve current outputs/semantics.
- Keep `tools/bench_viterbi.py` results/hashes recorded as the v1 baseline; do
  not replace or relabel the benchmark.

### New v2 unit and integration tests

- Duration PMFs: support is positive integer, normalized, finite; parameters
  survive round-trip; extreme/tiny counts, tails, and fallback/shrinkage are
  deterministic and numerically safe.
- Decoder oracle: exhaustively enumerate every legal path for tiny sequences
  and compare best score/path to duration-aware Viterbi, including ties,
  `allow_skip`, impossible paths, one-state units, segment boundaries and
  short phones. Check duration-only constrained MAP against brute force too.
- Emissions: verify segment likelihood sums equal per-frame GMM scores and
  duration terms are included exactly once. Test transitions, end scores,
  and posterior/likelihood identities if forward-backward is implemented.
- Training: deterministic seeded embedded alignment; duration estimates match
  known synthetic run distributions; updates do not produce invalid PMFs;
  rare units exercise the documented shrinkage path; mixture/covariance and
  variance floors still hold.
- Serialization: v2 round-trip preserves scores, paths, durations, features,
  tiers and diagnostics. Wrong/missing architecture markers or archive
  corruption fail clearly. Cross-load tests assert v1 refuses v2 and v2
  dispatches legacy formats only to v1.
- End-to-end: train a tiny synthetic corpus, save/load v2, evaluate held-out
  aligned sequences, synthesize score-timed and model-timed scores through the
  built-in CPU-only vocoder, and verify output frame/sample geometry.
- Architecture boundaries: score F0, external F0, pitch bins, contexts,
  backoff, voicing, MLPG, GV/GM and source-model behavior either remain
  compatible or fail explicitly; no silent fallback to v1 state allocation.

### Fair v1/v2 comparisons

Use paired train/evaluation splits with identical corpora, labels, features,
normalization policy, inventory, state counts, mixture budgets, and seeds where
applicable. Report separate metrics, not one composite quality score:

- held-out phone-segment joint log probability per frame (including the
  segment-length probability, matching v1's termination convention), plus
  length-conditioned acoustic log likelihood when desired; never mix these
  likelihood conventions or substitute a Viterbi score,
- state-boundary/duration error against labels or controlled synthetic truth,
- total phone-length probability/calibration on labeled held-out segments;
  state-duration negative log likelihood/calibration only on controlled
  synthetic or independently state-annotated data,
- voicing agreement and tier/backoff usage,
- synthesis frame plan and optional audio measurements/listening results,
- training wall time, alignment wall time, inference wall time, and peak memory.

Create a separate seeded `tools/bench_hsmm.py` and benchmark both architectures
on matched calls, including standard demo-like phone lengths, sustained notes,
long durations, and multiple state/skip settings. Report Python/NumPy versions,
CPU, commit, workload sizes, warmups, repeats, medians/ranges, memory, and an
output digest. Avoid claiming HSMM quality or speed improvements until these
measurements exist.

## 7. Implementation status and next decisions

Completed in the current implementation:

1. Phase 1 duration PMFs and fitting (discretized log-normal; explicit sparse
   state priors/shrinkage metadata) in `hsmm_duration.py`.
2. Phase 2 START/state/END explicit-duration Viterbi decoding and strict full
   sequence coverage in `hsmm.py`.
3. Phase 3 per-unit NumPy HSMM-GMM Viterbi hard-EM training in
   `hsmm_training.py`; scores are best-path scores, not marginal likelihood.
4. Phase 4 real corpus-cache integration, architecture configuration/dispatch,
   separate `hsmm.yaml` + `hsmm.npz` versioned model persistence, and
   phone-bounded corpus evaluation in `hsmm_model.py` and `hsmm_evaluate.py`.
5. Phase 5 score-conditioned state-duration allocation and v2 synthesis through
   shared MLPG, FeatureSpec decoding, and WORLD backend dispatch. V1 remains
   the default; its loader and synthesis path are unchanged.
6. Phase 6 matched v1/v2 diagnostics: aligned state-duration histograms versus
   predicted PMFs, sparse-state visualization, pre/post-MLPG trajectory capture,
   objective runtime/output checks, and randomized level-matched blind pairs.
   Automated output preparation is complete; human listening observations are
   not yet collected.

Still deferred: segmental forward-backward and soft-EM; duration-context
conditioning; class/context backoff and cross-state tying for v2; broader
held-out duration calibration and human comparative listening.
The current per-phone duration
fallback prior is an explicitly recorded balanced partition of observed
phone-label lengths; it is a practical sparse-state initializer, not evidence
that each state has the same true duration distribution.

### Remaining research questions

1. Does the discretized log-normal family calibrate held-out state durations
   adequately across short and long phones, and are more families warranted?
2. Which cross-phone/state pooling policy, if any, improves sparse-state
   estimates without conflating state positions or phoneme classes?
3. Do stochastic constrained duration allocations improve results enough to
   justify a seeded sampling mode in addition to the implemented deterministic
   constrained-MAP allocator?
4. Do held-out results justify conditioning duration PMFs on phone length,
   note/tempo, or context, given the resulting data/support requirements?
5. What held-out quality and runtime differences appear when v1 and v2 are
   trained/evaluated on identical corpus material? No quality or speed claim is
   made yet.
