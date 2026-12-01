# RWMH Gaussian validation protocol

Scientific question:
Does the fixed-step Gaussian RWMH implementation reproduce standard
Gaussian moments and exhibit expected proposal-scale behavior?

Target: N(0, I_2).
Independent chains: 16.
Transitions per chain: 5000.
Discarded transitions: first 1000.
Proposal standard deviations: 0.25, 1.0, 2.0.
Seed: 42 for each configuration.

Predictions:
1. Retained coordinate means and raw second moments approach their
   analytical values, accounting for chain autocorrelation.
2. Acceptance decreases with increasing proposal scale.
3. Moderate proposals improve exploration over excessively small ones.
4. Each run records exactly 80016 target density evaluations.
5. Gradient and HVP evaluation counts remain zero.

Interpretation:
Failure of exact counter assertions indicates an implementation error.
Moment discrepancies should be interpreted using estimated Monte Carlo
uncertainty, rather than independent-sample standard errors.
Unexpected acceptance behavior triggers inspection of the proposal
and Metropolis decision before modifying the protocol.
