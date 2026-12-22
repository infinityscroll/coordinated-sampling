# Coordinated sampling with a fixed number of draws

How many draws can two devices agree on when each sees only its own distribution? This research draft proposes a sharp worst-case guarantee, a shared-quantile sampler and a comparison with two published speculative decoding rules. Repeated tokens count. The results await independent review.

* Open [the offline example](example/index.html) in a browser. The page computes the two-token formulas and the overlap guarantee locally.
* Read [the 13-page note](manuscript/sampling.pdf). Pages 2–7 give the construction and proposed bounds. Pages 8–12 cover the decoding application, evaluations and costs.
* Run the example below, or [check your own paired probabilities](study/REPLAY.md). No model, API or network access is required for the included calculations once dependencies are installed.

## Try the sampler

From this directory, with Python 3.11 or later and NumPy and SciPy available, run `python3 demo.py`. For a new environment the tested package versions are in [requirements.txt](requirements.txt). The example uses an equally likely binary target, a 90/10 draft and four draft slots.

```python
import numpy as np
from sampler.quantile import sample, target

rng = np.random.default_rng(19)
proposals, clocks = sample([0.9, 0.1], 4, rng)
token = target([0.5, 0.5], clocks)
hit = (proposals == token).any()
print(proposals, token, hit)
```

Use the same label order and the same first clocks at both ends. Emit the chosen target token even if the draft misses. For a new prefix use fresh independent randomness. In a distributed implementation, synchronize the random stream by prefix and label, keeping any independent shuffling on a separate stream.

The API returns a uniformly shuffled list. The raw arrival order in `race` has the right **counts**, but its order can be dependent. With equal weights for A and B, ABB is impossible in raw time order. If the algorithm only needs counts, skip the shuffle. For large bags, `sampler.histogram.histogram` accepts a matrix of weights and a matrix of open-interval survival uniforms. It locates the cut without listing all the arrivals.

## What to check

| Comparison | Active rows | Shared Poisson | Shared quantiles | Best centralized iid |
|---|---:|---:|---:|---:|
| Binary example, exact hit probability rounded | 77.38% | 79.52% | 82.97% | 84.39% |
| Whisper, four proposals, full vocabulary, 198 predictions | 90.68% | 91.50% | 91.90% | 92.81% |
| Expected target calls over 128 Qwen positions, width and depth four | 33.146 | 32.916 | 32.691 | — |

The speech panel gives about 0.40 percentage points over shared Poisson. Selecting four **distinct** tokens gave 94.90% with another law. The Qwen panel gives 0.684% fewer predicted target calls than shared Poisson, with one fixed trajectory per prompt and equal weights for the three datasets. These comparisons hold the iid proposal law fixed and exclude pruning. No model inference was timed here. The CPU timings in the paper cover proposal generation alone. A competitive compact Poisson implementation is faster in several settings.

The more general result concerns matched counts of two lists. For lists of equal length k, the proposed best uniform ratio to centralized expected agreement is 1 − binomial(2k,k)/4^k. This is about 86% at k = 16. The proof treats worst-case inputs on arbitrarily large finite alphabets. It makes no universal optimality claim for a particular pair of distributions. The class-specific result requires independence across labels and the stated arrival marginals.

## Run the checks

Run these from the archive root without Python optimization. All suites work offline after dependencies are installed.

| Command | Requirements and coverage |
|---|---|
| `sh check.sh rational` | Python standard library. Rational identities, finite examples, the binary probabilities and the reported table summaries. |
| `sh check.sh core` | NumPy, SciPy, make and C++17. Adds compiled kernels, simulations, conditional probabilities, paired bootstrap and numerical cross-checks. |
| `sh check.sh native` | Also requires Boost.Math headers. For Homebrew on Apple Silicon, prefix with `BOOST_CPPFLAGS=-I/opt/homebrew/include`. |
| `sh check.sh torch` | Optional CPU PyTorch checks against dense, compact and incremental sampling. |
| `sh check.sh example` | Python and Node 18 or newer. Exercises every slider setting and checks the page against Python references. |
| `sh check.sh all` | Everything above. Set PYTHON to a specific executable if needed. |

The draft gives proofs. The checks can expose coding and arithmetic mistakes. Independent review and practical adoption remain open. No priority claim is made.

## Layout and limits

* [Reproduction instructions](study/REPLAY.md) give all input requirements and the two original archive digests. The public numeric tables allow reaggregation and paired resampling. Repeating the original inference or integration from scratch needs separate data. No audio, prompt text, generated text, model scores or weights are included.
* [Construction](notes/GAMMA.md), [overlap bounds](notes/BAGS.md), [earlier Poisson comparison](notes/MODEL.md), [numerical evaluation](notes/INTEGRATION.md) and [last-slot alternative](notes/TERMINAL.md) are dated working notes. The paper gives the integrated account. The last-slot experiment and histogram variance experiment are exploratory.
* [Exact reference](src/exact.py) uses rational arithmetic. In the tables and code, gls denotes the active-row rule, mpfr denotes shared Poisson processes and gamma denotes common quantiles. The centralized optimum is for iid proposals with replacement.
* All probabilistic statements use atomless real clocks. Implementations use finite precision. Extremely small weights, numerical ties and special-function limits require care. The sampler has no full model-serving integration or GPU validation.
* Rebuild the PDF from `manuscript` with `sh build.sh` using ReportLab, pdfLaTeX, TeX Gyre fonts and pdfinfo. The included PDF is sufficient for normal use.

For independent evaluation, the most useful report gives the model versions, temperatures, truncation and masks, width, paired sample count, hit difference and sampling time against compact Poisson. Do not share user prompts or production data.
