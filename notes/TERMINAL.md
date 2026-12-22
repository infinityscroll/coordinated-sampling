# A threshold for the last proposal

Pretest derivation. Take k >= 2. Generate the first k-1 events of the ordinary marked process and stop at time s. Let M be the total q-mass of seen labels. For 0<M<1 put U=1-M. In the underlying first clocks find the first unseen arrival J and waiting time W beyond s. Take J as the last proposal when

    W <= -log(M)/U

and otherwise sample an old label with weights q_i/M from independent randomness. If M=1, always sample an old label. Keep the target draw from the original first clocks. The denominator assumes normalized q. Use the old rule when k=1.

Given the history, W is Exp(U), J is independent with law q_i/U among the unseen. So the new event has probability U, and the last mark is independent q even given the full history. The overall draft sequence remains iid. Under the usual continuation the event W is smaller than an independent repeat clock has probability exp(-M W) conditional on W. Given that a repeat occurs its identity is independently q_i/M on the seen set.

Condition on history, J, the fresh residual waits after J of all other unseen labels, all target-only clocks and a prospective repeat label I. This leaves W independent. For Y=J to win the shared target race, the score of J must beat all old scores and target-only scores and each unseen competitor. Scores of new candidates have the form a_i(s+W+w_i), with w_J=0 and w_i>=0. If a_J<=a_i the condition against i is automatic, otherwise it gives an upper bound on W. Thus Y=J is a decreasing event in W. Y=I is an increasing event. Among selectors of fixed probability U, choosing the bottom U quantile therefore maximizes the probability of adding J when Y=J and maximizes the probability of adding I when Y=I. At every tail threshold, only those two labels can be newly counted. This proves joint dominance at every label and every count, even conditional on all the indicated variables. Null sets and zero proposal or target masses are handled by infinite scores.

Strictness witness to check. For k=2, p=(1/2,1/2), q=(9/10,1/10), when first mark is 0 at time s, old draft mass M=.9. A target 1 wins iff W<8s. The ordinary miss on label 1 is the probability of W<8s but a repeat before W. The new acceptance region is W<=min(8s,-log(.9)/.1). This is strictly better. For any k, if the first k-1 marks are all zero the same argument applies with s depending on k-1 clocks. Strictness suffices for this k=2 witness.

Caution. A threshold on W/s is tempting. If J competes with another unseen or target-only label its winning event can be correlated with the total scale even after this ratio is fixed. Do not make this substitution without a proof. Repeating the edit blindly at earlier steps also changes future candidate counts. No claim of optimality. Compare to the already known statistical methods, not the redraw failure.

## Measurements chosen before evaluating this rule
Use the existing 198 full-vocabulary Whisper rows and, separately, their top-50 variants. Compare first-hit probability relative to MPFR for k=2 and k=4, preserving the proposal and target laws. Use analytic integration, a separate Monte Carlo check and exact small cases. If possible compute the conditional multiplicity tails on all 344x128 Qwen positions and the resulting expected target calls in the fixed 4-by-4 design. Report gains and any violations even if tiny. No changes to historical experiments. Time this procedure separately from the MPFR generators.
