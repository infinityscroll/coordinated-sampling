# Checking the experiments

From the package root run `python3 study/report.py` to recompute the tables from the recorded numeric summaries. With NumPy installed, `python3 study/report.py --bootstrap` also repeats the original paired resampling. Use `sh check.sh core` for synthetic checks from first principles, including a small independently integrated conditional law and brute-force cuts for the centralized optimum. None of these read any stored model files.

## Test a different pair of models

For each row supply next-token scores after the **same prefix**, with columns in the same order on both sides. The tool accepts a local, unpickled NumPy archive with two matching matrices named p and q (nonnegative weights) or p_logits and q_logits (logits, with negative infinity for suppressed tokens). The target is p. Apply any intended temperature before saving. Use your own representative data. The commands below only write a toy file and a new CSV.

```sh
make all
python3 - <<'PY'
import numpy as np
with open('sample.npz','xb') as f:
    np.savez(f, p=[[.5,.5],[.4,.6]], q=[[.9,.1],[.4,.6]])
PY
python3 study/on_your_data.py sample.npz -k 4 --out sample.csv
```

The default comparison holds the entire draft support fixed. The optional `--draft-top 100` truncates and renormalizes q only. The estimator sorts ratios, groups nearby ones and retains the largest 192 proposal masses for full quantile evaluation. Others use Poisson increments. To disable grouping and this approximation on small inputs, set `--step 0 --keep V` with the actual vocabulary size in place of V. Cost grows rapidly with support. The two group bounds cover the tail and grouping approximations in exact time integration. The discrepancy between grids provides a separate sensitivity check. At a close comparison increase `--order` up to 256. If the discrepancy is large relative to the gain, investigate the individual rows.

The central benchmark uses a list verifier with both distributions. A comparison with a successive sample without replacement changes the problem. A rollout can also change under pruning, state-dependent draft selection or finite-precision model differences. Document any such changes.

## Speech scores from public inputs

The optional regeneration script takes [LibriSpeech test-other](https://openslr.org/12/) and local CTranslate2 builds of faster-whisper tiny.en and small.en. No audio, decoder prefixes or model data are distributed. [inputs.json](inputs.json) gives 33 ordered FLAC digests, the two model manifests and the raw float32 reference digests. The original archive SHA-256 for test-other.tar.gz is `d09c181bba5cf717b3dee7d4d592af11a3ee3a09e08ae025c5506f6ebe961c29`. Point AUDIO at the extracted directory and TINY and SMALL at the corresponding model folders. The program reads files in place.

Use a **separate** environment for generation. The historical versions are in [requirements-whisper.txt](requirements-whisper.txt). We used Python 3.13.7, CPU and three CTranslate2 threads. WHISPER_PY is the executable for this environment.

```sh
mkdir -p replay
"$WHISPER_PY" study/whisper_scores.py "$AUDIO" "$TINY" "$SMALL" replay/heldout.npz
```

The original score archive is `43fee5b16652fe8b76147ea2b336d103b15ef33a3b3a57b59be5157c44b16fbb`. In a different environment the masks, model scores and even archive bytes can vary. The historic scripts check the full file hash before analysis. If it differs, examine the printed per-array digests and run `study/on_your_data.py` for a new comparison. Do not label it the original replay.

The first six lexical predictions for the 33 recordings are paired on the greedy small.en path using the same acoustic features. No EOS occurs in the retained positions. Both models use the initial tokens 50257 and 50362, the default suppression set and suppression of IDs above 50256. The script checks the initial blank and end mask including the forced-prefix behavior. Each logits array has 198 rows and 51,864 columns. Analysis applies a float64 softmax at temperature one. In the separate 50-token comparison each distribution keeps its own top 50, renormalized on its support.

In the main environment with NumPy, SciPy and the C++ kernels built, run the following commands for the original panel. The full-vocabulary integration can take several minutes on CPU.

```sh
make all
mkdir -p replay
S=replay/heldout.npz
python3 study/voice.py "$S" replay
python3 study/distinct.py "$S" replay
python3 study/terminal_speech.py "$S" replay/terminal_speech.csv
python3 study/qspeech.py "$S" replay/qspeech12.csv 96 5e-5 12 0
python3 study/qspeech.py "$S" replay/qspeech40.csv 192 1.5e-5 40 1
python3 study/compare_speech.py "$S" replay
```

The columns named last record a separate last-slot experiment. The paper uses the gamma column. The full integration grid change also changes the grouping and the tail budget. That contrast measures the combined change of those settings. The file speech.csv retains each row. The grouping and tail results exclude floating and quadrature error.

## Expected target calls

The Qwen trajectory input SHA-256 is `5fd0112d58f61d3523ef7d60a04f49888b79a331187ec305dad9e1b64b94072f`. The archive is excluded. Generating matching byte-for-byte trajectories on a new system is not guaranteed. The prompt sources and model revisions are in [inputs.json](inputs.json). The historical collection used BF16 Qwen3-4B for the target, Qwen3-0.6B for the draft, MLX 0.32.5, mlx-lm 0.32.2, cached causal states, nonthinking mode and a single raw user message with the chat generation prompt.

Use the 164 HumanEval prompts in order, the first 100 GSM8K test questions, and the first turn of each of 80 MT-Bench prompts. Take 128 target-only steps irrespective of end markers. For each prompt use NumPy PCG64 seed 4593800 plus global zero-based index. Select tokens by inverse CDF on the full temperature-one softmax in increasing token order. At every step record the 100 highest draft probabilities, breaking ties by smaller token ID. Renormalize them and order columns by increasing ID. Retain the target probabilities on that support and aggregate the rest into a final target-only bin with proposal weight zero. Compute softmax in float64. These held paths were already available before the study.

The pinned compressed archive has weights shaped (344,128,2,101) ordered p then q, columns shaped (344,128) for the actual target output, and indices 0 through 343. To analyze a **different** panel use the kernels directly, keeping all rows. The historic scripts check the digest. The following commands take the original file path in Q.

```sh
make all
mkdir -p replay
python3 study/panel.py "$Q" replay/poisson.npy
python3 study/rounds.py replay/poisson.npy replay
python3 study/qpanel.py "$Q" replay/poisson.npy replay/gamma12.npy 12 0
python3 study/qpanel.py "$Q" replay/poisson.npy replay/gamma44.npy 44 1
python3 study/qcost.py replay/gamma12.npy replay/poisson.npy replay/cost12
python3 study/qcost.py replay/gamma44.npy replay/poisson.npy replay/cost44
python3 study/qstress.py "$Q" replay/poisson.npy replay/gamma44.npy replay/gamma12.npy replay/refined.npy
python3 study/terminal_calls.py "$Q" replay/terminal_calls.csv
```

The reported calls use cost44. The stress pass separately refines the 31 most negative rows below the specified tolerance. No clipping to theoretical order is used. The path computations report expected batched target calls from a forward distribution and a backward recursion. Bootstrap replicates reuse matched prompts within each dataset. One path per prompt leaves generation noise unmeasured by this resampling.

## Additional CPU experiments

```sh
# Optional native timings require Boost headers, and the next two scripts require PyTorch.
make native
python3 study/native_timing.py "$S" replay/native_timing.csv
python3 study/bench.py replay --data "$S" --passes 3
python3 study/quantile_timing.py "$S" replay/quantile_timing.csv
python3 study/variance.py replay/variance.csv "$S"
python3 study/conditional_bins.py "$S" replay/conditional_bins.csv
```

The two timing suites use different implementations and precisions. Measurements are process-local wall times with randomized method order. Background load, thermal state and power were uncontrolled. The exploratory histogram comparison includes a strong sequential-binomial alternative. Its error can be lower than shared quantiles, especially when it sees both distributions. This is why large factors against repeated independent or pairwise draws do not establish a general performance advantage.

## Failed checks and repairs

* Unshuffled arrival order fails the independent-list law. The public sampling function shuffles using fresh randomness.
* A naive adaptive integral over a single large interval missed narrow peaks at zero. The independent reference now uses logarithmically spaced near-zero breakpoints.
* On a new binary check, two 72-point rules in different variables disagreed by about 1.55e-6 in hit probability. Increasing the resolution to 256 reduced the difference to about 2.88e-8, inside the original 3e-7 tolerance. An independent closed form and an integral split at the positive-part corner agree to machine precision in the binary test suite. The paper reports only rounded model estimates.
* The implementation uses float64 inverses and assumes no exact ties in the probabilistic proof. Finite-precision errors and seed changes remain possible. The native and torch checks compare orders or count laws on specified test inputs.

The checks and digests are local. They do not constitute external evaluation, third-party use or evidence of a production speedup.
