# Checking the final-slot rule

## Integrating the gain for a new label

Use the notation in INTEGRATION.md. Write n=k-1. Under the original independent-increment method, the probability of target i and its *first* proposal occurring at position k equals

    w_i = p_i D_i^n / (1+D_i)^(n+1).

Conditional on this event, the target time T has a Gamma(k, rate L=1+D_i) distribution. The n unordered earlier marks have iid probabilities proportional to (r_i q_j-p_j)_+. Conditional on the labels, their backward distances from the first occurrence of i are independent uniforms on [0,c_j T], with c_j=r_i-r_j. Write M for the total q-mass of their distinct labels, W for the minimum backward distance, and h=-log(M)/(1-M). The density of a successful new final label under the modified rule relative to this original event is

    exp(M W) times the indicator W<=h.

This follows by removing the condition that no old-label repeat arrived in this gap and inserting the new decision. The target depends only on first clocks. The gain can therefore be averaged over n identities and i with all times integrated out.

Let c be the smallest c_j among the n draws, v=L/c and u_j=1-c/c_j. For fixed marks the survival probability of W at x is

    E product_j (1-x/(c_j T))_+
      = exp(-v x) sum_{d=0}^{n-1} a_d (v x)^d/d!,
    a_d = elementary_symmetric_d(u) / binomial(n,d).

Indeed integrate T from x/c upwards and expand the numerator after subtracting x/c. One u_j vanishes. Thus W is a mixture of gamma waits of rate v and shapes d+1 with weights a_d-a_{d+1}. For each shape m the conditional expectation of the relative density above is

    (v/(v-M))^m times gammaCDF(shape m, unit rate, (v-M)h).

The speech calculation draws i with probabilities proportional to w_i, then the n earlier marks at the prescribed law. The mean relative density minus one times the sum of w_i estimates the gain. Use 16,384 trials per row and width and independent seeds. The given standard errors measure only this numerical mixture sampling. For k=2 the function last.gain_two provides a separate summation over the first mark. In particular at fair target and draft (0.9,0.1), the ordinary hit rate with k=2 is 0.68 and the new rate is approximately 0.684422786.

## Conditional path evaluation

At each target position, fix target i and draw its first time t from Exp(1). Label i has first proposal time r_i t followed by rate q_i events. Other labels have cumulative intensity

    B(x)=sum_{j != i} (q_j x - p_j t)_+.

Simulate up to three earlier marks by inverting this piecewise linear function at Poisson arrivals. Given time x, choose a mark with weight q_j among labels already active at x. Merge these with i. Each prefix of length k-1 defines a last-slot comparison, for k in {2,3,4}. Let s be the time of its last point and M the mass of its unique labels.

When i is unseen let w=r_i t-s and x=B(s+w)-B(s). The old and new probabilities of a last i are exp(-x) and exp(-x+M w) times the indicator w<=h respectively. When i is seen, the two probabilities are

    q_i integral_0^infinity exp(-q_i w - B(s+w)+B(s)) dw,
    (q_i/M) exp(-B(s+h)+B(s)+(M-q_i)h).

The first integrates piecewise constant hazards. The second invokes the old-label lottery if no unseen point arrived by s+h. If M=1 use h=1 as the continuous limit, which has no effect on the decision. These choices affect only the transition tail one above the current count. The code uses the same prefix on both arms and averages valid survival vectors. It never forces their order. Integrate expected call counts by the same forward and backward recursions in rounds.py. The 12 estimates each use 96 independent histories per target position. The resulting differences have Monte Carlo uncertainty from those histories only.
