# Conditional count probabilities

The labels below have nonzero target probability. Let p be the target, q the draft, k the list length and m the survivor-count threshold. A target-only label has zero probability of surviving. For all other targets i use

    r_i = p_i/q_i
    B(s) = sum_j (s q_j - p_j)_+
    D = B(r_i)
    Q(s) = right derivative of B at s

## Active rows

The winning target time among k iid rows has density k exp(-kt). Given the winning label i, time t and row, all other base clocks are independent unit exponentials shifted up by p_j t. The winning row also drafts i with probability a(t) = exp(-Dt). In every other row the draft chooses i with probability

    b(t) = q_i integral from r_i t to infinity of exp(-sum_j (q_j u - p_j t)_+) du
         = q_i sum_l [exp(-B(s_l)t)-exp(-B(s_{l+1})t)]/Q(s_l)

over consecutive breakpoints from r_i onwards, ending at infinity. This follows by integrating over the i clock and comparing it with all other clocks. Given t the survivor count is a sum of independent Bernoulli(a) and Binomial(k-1,b). The expression for b is a sum of exponentials with a positive initial coefficient q_i/Q(r_i), nonpositive later coefficients and coefficient sum q_i. Its absolute coefficient sum is at most two. The implementation in transitions.cpp uses a cancellation-resistant form factoring out exp(-Dt), with nonnegative corrections proportional to 1-exp(-(B(s_l)-D)t). A suffix sum in one_step.cpp evaluates all hit probabilities in one sweep per integration point after sorting. exact.py integrates finite products by binomial moments over rational inputs.

For clarity, the trapezoidal mesh here is in log t. For one component with density k exp(-lambda t), lambda>=k, the analytic integrand on the log axis is k exp(x) exp(-lambda exp(x)). Its absolute integral on either horizontal line at height +/-b is k/(lambda cos(b)). The infinite-mesh error is at most 2/(cos(b)(exp(2 pi b/h)-1)) by the strip trapezoidal bound. The same argument holds after the rate-k rescaling. An upper bound on absolute coefficient mass for all outcomes is 3 times 5^(k-1), multiplying the bounds for success and failure in each row. For k<=8 and h=.15 one can use b=1.45. At both truncated ends bound the discrete tails directly by their density since the probability being averaged lies in [0,1]. Before t=exp(-42) this costs at most k exp(-42). Beyond t=exp(4) it costs at most exp(-exp(4)). These are ideal-arithmetic estimates. They do not enclose rounding error.

## Independent Poisson increments

Conditional on the unit-rate target time t, i first appears at draft time r_i t. Competitors have residual clocks after p_j t, so their aggregate count before that time is Poisson(tD). Mixing in t shows that the conditional miss probability is (D/(1+D))^k. For m>=2 the wait x after the first i until its m-th copy has density Gamma(m-1,rate q_i). At s=r_i+x/t, the number of competitors is Poisson(t B(s)-q_i x). Sum probabilities for a=0,...,k-m, substitute x=t(s-r_i), and integrate t. Write

    u(s) = (s-r_i) q_i / (1+B(s))
    v(s) = B(s)/(1+B(s)) - u(s).

The desired probability becomes a sum over a of

    (m-1) binom(a+m-1,m-1) integral u^(m-2) v^a q_i ds/(1+B(s))^2.

On each linear segment of B, v is affine in u and the measure is constant times du. Its mass on [L,R] is q_i (R-L)/[(1+B(L))(1+B(R))], with terminal mass q_i/(1+B(L)) on the unbounded segment. The endpoint at infinity is (q_i,1-q_i). Four-node Gauss integration is exact on each polynomial of degree at most six for k<=8 in real arithmetic. The separate rational implementation integrates by expanding in the Bernstein basis.

## One shared quantile

Let s be the m-th time of i, obtained by inverting Gamma(m,1) at survival probability exp(-p_i t) and dividing by q_i. Given the target i and target time t, every other label j has independent first base clock p_j t + Exp(1). The CDF of its count by s at degree a is

    min(1, exp(p_j t - q_j s) sum_{h=0}^a (q_j s)^h/h!).

Take first differences and multiply the generating polynomials, keeping only degrees 0 through k-m. This directly produces all required tails for the given m. Average with weight exp(-t). Because of the caps, these integrands may have corners. The panel calculation uses composite Gauss-Legendre quadrature in t^(1/12) up to t=48. Two different node sets were compared. The highest sensitivity on any individual transition matters even when the expected call count is stable. The offline refinement recomputes the 31 positions with a gap below -5e-12 with a 120-point rule per panel, without projecting any probabilities onto the predicted order. The separate adaptive integration uses incomplete gamma CDFs, direct polynomial convolution and logarithmically spaced subdivisions. Its first version missed a narrow peak on the most extreme row when given only [0,42]. That failure is the reason for the mandatory near-zero subdivisions.

For m=1, conditional hit depends on the label only through r. The own-label entry contributes zero competing arrivals because p_i t = q_i r_i t. Every competitor's conditional count is nondecreasing in r. Therefore a group of consecutive ratios can be bounded by its two endpoints. Only groups of mass at most the selected partition step are collapsed. All larger atoms are kept separately.

For a full-vocabulary first-hit check, labels beyond the heaviest proposal weights may use ordinary Poisson increments. The common-quantile construction dominates this hybrid. Share the first arrivals. Whether the hit changes depends on whether a light label repeats. If the hybrid misses and the quantile version hits on one realization, the hybrid must have selected a repeat of a light label. Otherwise the unchanged heavy clocks and first discoveries already occupy all available earlier positions. Thus the one-sided error is at most binom(k,2) times the sum of squared proposal weights of light labels. The hybrid's light count is one Poisson variable with mean t times the sum of the light excess rates. For stability integrate in x=(1+B(r))t, with Gaussian quadrature between 0 and 48. The product of truncated coefficients in degree h is at most exp(-B(r)t)(rt)^h/h!, by the exponential series. Since r<=1+B(r), the integrated discarded tail is bounded by the sum of unit-rate gamma tails of shapes 1 through k from 48 onwards.

The reported grouping and light-label brackets apply to exact integrals. Numerical integration and rounding are assessed separately by repeating with a different grid, a larger retained set and a finer mass partition. No confidence interval for general speech or model behavior is implied.

## Four distinct proposals

This changes the marginal proposal law. The shifted competitor clocks have rates c_j=(r_i q_j-p_j)_+, racing a unit-rate stop clock. The first four distinct proposals include i exactly when fewer than four different competitors arrive before that stop. In distinct.cpp, let s0 be the draft mass left after removing the three heaviest labels. Rescale all rates by 1/s with s=max(1,r_i s0). The stop and remaining competitors then have total rate at least one after at most three different removals. The stop density restricted to success is a mixture of sums of up to four exponential waits with rates at least one. Conditioning on arrival identities justifies this representation. Its log-time strip bound uses cos(b)^(-4) in place of cos(b)^(-1) by scaling each positive simplex integral. The left truncation cost is at most exp(-32) since the stop rate is at most one. The right is bounded by the Gamma(4,1) tail from the last retained grid point, at least 52 exp(-.18) on the primary grid.

Heavy labels q_j>=s0/48 are handled directly. Each other rate u_j=c_j/s is at most 1/48 and their sum is at most one. The generating polynomial for these light first arrivals is

    exp(-t sum u_j) product_j (1 + z (exp(u_j t)-1)).

The first four coefficients use the first three power sums of the quantities exp(u_j t)-1 via Newton identities. Prefix mixed moments of q_j/s0 and p_j give the needed sums of powers of u_j through degree 32. For exponent multipliers 1,2,3 and t<=52 the absolute exponential Taylor tail summed over light labels is at most exp(3t/48)(3t)^33/(33! 48^32) per sum. This bound excludes floating cancellation when forming Newton sums. Independent direct-product quadrature was also run on selected labels of every row.
