# Total overlap of coordinated samples

22 December 2026. Proof draft.

## A fixed-overlap guarantee and a matching upper bound

Two local devices receive p,q on a common finite alphabet. From shared random bits (and possibly private bits) they output internally iid samples of lengths k,l. They know the two lengths. Define
a = sum_i min(k p_i, l q_i),
H = E sum_i min(N_i,M_i), counting duplicates in the two samples,
and A the maximum of H under arbitrary joint sampling with the prescribed list marginals. Always A<=a. When k=l, A=a by taking iid maximal couplings.

**Claim.** For any b in [0,min(k,l)] the largest worst-case H over inputs promised to satisfy a>=b equals
    G_{k,l}(b)=b integral_0^infty Pr(C+X<k, C+Y<l) dt
where C, X, Y are independent Poisson with means bt, (k-b)t and (l-b)t. Vocabulary size is unbounded finite. This holds even if the devices know b. It gives the same sharp answer in terms of A for k=l. For k=1 and l arbitrary the curve in terms of actual A is different, since A need not equal a.

**Achievability.** Give each token an independent unit-rate Poisson process shared by both devices. Use the first k arrivals after scaling times by p and first l after scaling by q, omitting zero rates on each side. Each side has iid labels. For fixed i, any copy common to the samples is one and the same point in that token's process since both choices take prefixes. Write w_i=min(k p_i,l q_i) and omit terms with w_i=0. For a hypothetical point at time w_i t of the i process, the two devices count earlier points of every token j up to base times p_j w_i t/p_i and q_j w_i t/q_i. Enlargement to times k p_j t and l q_j t can only reduce the event of both ranks passing. The enlarged counts split into the C,X,Y above with b=a. Integrating over points gives H>=sum_i w_i integral probability = G(a) by the Poisson insertion formula (or first dividing the time axis into short intervals and taking limits). No self-count of the inserted point. The joint lower-tail probability is nondecreasing in a since its derivative at t is t Pr(C+X=k-1,C+Y=l-1). This follows by differentiating the pgf exp(t[k(z-1)+l(w-1)+a(z-1)(w-1)]) and summing coefficients. Thus H>=G(b). The quantile construction only improves H, as shown below.

**Converse.** Take independent random uniform sets of sizes m,n from [N], with m/N tending to b'/l and n/N to b'/k for b<b'<min(k,l). Use uniform laws on each set. The scaled overlap converges in probability to b', by the hypergeometric variance. With high probability the promise holds. Repetitions cost at most binom(k,2)/m extra expected overlap beyond counting distinct common labels, under *any* protocol. Fix the random tape including all private coins. A coordinate inclusion vector averaged over the first set is weakly majorized by the inclusion vector of its k smallest labels. The sum over any r coordinates is at most E min(k, number of input members in these r). The analogous bound holds for the other device. Independence of sets, rearrangement and two partial summations show that expected distinct overlap is at most the common-order rule. If the protocol is defined only on promised inputs, each set occurs in some promised pair for N large, so each output lies on its own support almost surely. All input sets form a finite family.

On these uniform inputs the Poisson rule attains G(a) exactly for each pair when k/m=l/n, by equality at every common point in the enlargement. Pick m=k h, n=l h with h/N tending to b'/(kl). Its first k and l discoveries are the two common-order subsets for the random ordering of all first base clocks. A repeat changes at most k+l entries and occurs with probability O(1/N). Thus the upper bound for the local protocol tends to G(b') by bounded convergence. Restricting to promised pairs changes the average by o(1), and sending b' down to b proves the upper bound. At b=min(k,l), take N=max(k,l)h, so one set is the whole universe and the promise always holds. The endpoint b=0 follows from disjoint support.

**Value.** Expanding the joint lower tail gives the finite expression
    G(b) = b sum_{c=0}^{min(k,l)-1} sum_{x=0}^{k-1-c} sum_{y=0}^{l-1-c}
              multinomial(c+x+y;c,x,y) b^c(k-b)^x(l-b)^y / (k+l-b)^(c+x+y+1).
For k=1 this simplifies to b[1-((l-b)/(l+1-b))^l]. As b falls to zero, G(b)/b tends to E min(Gamma(k,1)/k,Gamma(l,1)/l) with independent gamma variables. At equal k=l the constant is 1-binom(2k,k)/4^k. Use independence of sum and beta ratio and integrate the absolute imbalance over [0,1/2]. The equal-width constant approaches 1 with deficit asymptotic to 1/sqrt(pi k).

## One quantile per label also coordinates many samples

Let devices a=1..D use marginally correct increasing gamma times per token, with a block of clocks for each label, independent across labels. Any dependence within a block is allowed. After selecting the k_a earliest points, a uniform shuffle produces the desired iid sample. For fixed i and required counts m_a, the event that the i-count is at least m_a for every device has, conditional on all but one label j, one of two forms. For j=i it requires each device's m_a-th i time to be below a fixed threshold. For j!=i each device needs one j arrival to fall *after* a fixed i time, unless that constraint is either automatic or impossible. Sharing a single uniform quantile across all arrivals of each label simultaneously maximizes every such probability within this class by the Frechet upper bound. Summing over i and a common threshold m gives the maximal expected number of common copies with nonnegative label weights. In particular, for two histograms the same method minimizes expected L1 distance. For two equal-size histograms it also maximizes expected coordinate-wise products by summing nonuniform tail thresholds, so it minimizes expected squared L2 distance. The minimax conclusion above concerns expected overlap only.

For D devices with scaled overlap b=sum_i min_a k_a p_{a,i}, the same lower construction yields
    b integral E_C product_a Pr(Poisson((k_a-b)t)<k_a-C) dt,
C~Poisson(bt), by positive association of the residual events after extracting fully common clock intervals. The ratio limit as b falls to zero is E min_a Gamma(k_a,1)/k_a. Independent sparse uniform sets give a matching worst-case ratio relative to the joint optimum in the rare-single-intersection regime. Do not infer a matching D-way fixed-b upper bound from pairwise overlaps. Extra partial overlaps can affect the curve.
