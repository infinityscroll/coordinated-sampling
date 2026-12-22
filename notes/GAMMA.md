# One exponential per token

22 December 2026. Discovery and test plan, before running the sampler. Private work. No priority or independent validation asserted.

Use the same E_i ~ Exp(1) independent over labels as for the ordinary target arg min E_i/p_i. For each q_i>0, let the m-th proposal time T_{i,m} solve

    Pr(Poisson(q_i T_{i,m}) < m) = exp(-E_i).

Thus T_{i,1}=E_i/q_i. This sets the m-th arrival to the matching quantile of Gamma(m, rate q_i) for all m. They are strictly increasing almost surely. Across labels the clocks are independent. Merge the first k arrivals, count copies of each label and, whenever an ordered iid list is needed, uniformly shuffle all k selected marks with independent randomness. This independent shuffle is important. Before it the counts have the right law but the time order need not be iid. Evaluation of an unpruned tree needs only multiplicities.

**Law.** Work more generally with independent random increasing sequences over labels with these gamma arrival marginals, retaining each E_i as first clock. At fixed t the label counts are independent Poisson(q_i t). For n_i with sum k, split by the label i contributing the last arrival. Given the time t of its n_i-th arrival, every other label must have count n_j at t. Integrate against the gamma density, then sum over i. This uses only the marginal distribution of one arrival per label. Thus the count vector is exactly as for the usual Poisson processes, multinomial(k,q). Shuffling restores iid. This argument does not condition on the first exponential clock values.

**Order.** Fix all labels other than i, leaving the pair (E_i,T_{i,l}) with its prescribed marginals. For Y=i and N_i>=m, both E_i and T_{i,m} must be below fixed thresholds. For Y=j!=i and N_j>=m, j must already win all non-i comparisons, E_i must exceed a fixed threshold and the l-th i arrival must be later than T_{j,m}, where l=1+k-m minus the total non-i,non-j arrivals before T_{j,m}. If l<=0 success is impossible. Both are upper intervals. The common-quantile coupling attains the smaller of the two event probabilities in either case, simultaneously. Replace one label at a time. This proves weak improvement conditional on every target token and for all multiplicity thresholds, over every mechanism in this class. No claim that it dominates every list coupling. Includes the Poisson sampler as a special comparison. Prefix counts are pathwise monotone in k, before or after the shuffle. The conditional target-call comparison follows exactly as for MPFR. For k=1 the two rules coincide.

**Sharp bounds.** In the continuous sharpness examples for the Poisson mechanism, q is uniform on n labels. Changing the rule can change which labels occur only if either procedure repeats a label. That event has probability at most k(k-1)/n by the two multinomial laws. Thus the sharp profile in terms of central optimum A and the minimax factor remain sharp for this improved scheme.

**Evaluation plan.** Use all 198 Whisper and 344x128 Qwen rows with the same specifications as in DESIGN.md, and compare all three iid procedures on hit and expected rounds. Check exact conditional probabilities by independent numerical integration and direct sampling, including ties of likelihood ratios, zero and degenerate support, and nontrivial multiplicities. Check disjoint target and draft support, and conditional distributions. Report the scale of improvements and CPU costs honestly. The dependence on independent shuffling and on a full unpruned tree must remain explicit.

**Conditional integrand.** Given Y=i and its unit-rate target time t, the m-th time of i is s=GammaSurvivalInv(m,exp(-p_i t))/q_i. Each j != i has an independent Poisson-count quantile with survival threshold exp(-p_j t-Exp(1)). Thus
    Pr(N_j(s) >= l | Y=i,t) = max(0, 1-exp(p_j t) Pr(Poisson(q_j s) < l)).
Multiply truncated generating functions and sum terms of degree up to k-m, integrate over t with weight exp(-t). For m=1, these counts are stochastically no larger than Poisson(t(r_i q_j-p_j)_+) and have exactly the same nonzero probability. This allows bounding the tail and a direct independent comparison for first-hit integrals.
