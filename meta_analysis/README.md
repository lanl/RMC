# Meta-analysis

The meta-analysis pipeline separates sampling from metric evaluation.

## Sampling artifacts

For each configured method and target, run_analysis.py writes
the following files into the target-specific output directory.

| File | Contents |
|---|---|
| samples_TARGET.npy | Terminal particles, shape (N, d) |
| counts_TARGET.json | Target evaluation counts |
| log_weights_TARGET.npy | Optional terminal log-weights, shape (N,) |
| normalization_TARGET.json | Optional log-normalizer estimate and metadata |

Terminal particles and log-weights share the same particle
ordering. Log-weights retain their original additive offsets.
The pipeline does not normalize weights or resample particles
during persistence.

## Supported diagnostics

| Method | Log-weights | Normalization estimate |
|---|---|---|
| HMC | Not applicable | Not applicable |
| SVGD | Not applicable | Not applicable |
| SMC | Sequential importance weights | Log-ratio |
| LFIS | Flow importance weights | Log-ratio |
| PIS | Path importance weights | Absolute log-Z |
| DDS | Path importance weights | Absolute log-Z |

The normalization JSON file contains three fields:

- log_z_estimate: finite scalar estimate.
- estimate_type: either ratio or absolute.
- estimator: identifier for the underlying estimator.

Estimator identifiers are sequential_importance_sampling,
thermodynamic_integration, and path_importance_sampling.

SMC estimates include contributions accumulated at resampling
events. The full normalization estimate cannot generally be
reconstructed from the terminal log-weights alone.

LFIS estimates use thermodynamic integration rather than
the log-mean-exp of terminal log-weights.

For PIS and DDS, the normalization estimate is the
log-mean-exp of the returned logarithmic importance weights.

For SMC and LFIS, the normalization ratio equals the absolute
target log-normalizer when the initial density has unit
normalizer and the intended target endpoint is reached.

## Evaluation accounting

The counts artifact preserves separate training, sampling,
and total counts for target density, gradient, and
Hessian-vector-product evaluations.

Requesting DDS importance weights requires one additional
target log-density evaluation per terminal particle.
These evaluations are included in the sampling counts.

PIS logarithmic weight output requires no additional target
evaluations relative to its default linear-weight interface.

## Diagnostic validation

Weighted methods must provide one log-weight per terminal
particle and a finite scalar normalization estimate.

Negative-infinite log-weights represent zero weights and
are permitted when at least one weight is finite.
NaN, positive infinity, and zero total weight mass are rejected.

Diagnostics are validated before new sampling artifacts
are written. Successful unweighted runs remove stale
weight and normalization files.

Artifact writes are not transactional. Failed runs may
leave artifacts from an earlier successful run.

## Historical artifacts

Historical HMC sample files containing leapfrog proposals
rather than Metropolis-corrected terminal states should
be regenerated.

Historical weighted sampler outputs without importance-weight
or normalization files generally do not contain sufficient
information to reconstruct these diagnostics.

## Metric interpretation

Diagnostic persistence does not prescribe whether downstream
distributional metrics should evaluate unweighted particles,
weighted empirical measures, or resampled ensembles.

Absolute normalization errors require compatible target
and sampler density-normalization conventions.

## Terminal density semantics

For geometric density paths, an omitted tempering argument
or tempering=None selects the terminal target density and
its spatial score.

An explicit tempering parameter beta selects the geometric
interpolation between the initial and terminal densities.
In particular, beta=0 selects the initial density and
beta=1 selects the terminal density.

The initial distribution used to initialize a classical
sampler does not introduce an additional factor into its
stationary target density.

Historical untempered HMC, RWMH, and SVGD runs using
LogDensityPath before the correction in issue #26 may
have used the product of the initial and terminal densities
as their target.

In particular, historical HMC and SVGD funnel benchmark
outputs generated under that convention should be
regenerated before comparative evaluation.

Explicitly tempered geometric paths are unchanged.

## Bayesian posterior density semantics

For LogDensityPosterior, log_target evaluates the full
unnormalized posterior log-density, including both the
prior and likelihood.

The log_likelihood method evaluates only the likelihood.
Explicit posterior tempering scales the log-likelihood
while preserving the full log-prior. LFIS uses the
log-likelihood directly in its temporal derivative.

Before the correction in issue #27, PIS and DDS training
objectives and importance weights omitted the prior for
posterior targets. Affected models require retraining
and their sampling results require regeneration.

Historical ROU posterior importance weights and dependent
resampling or training are also affected.

Posterior log-density metrics computed under the old
convention require recomputation, including for methods
whose sampling objectives were already correct.

The likelihood definitions and explicitly tempered
posterior paths are unchanged.

## Ordinary-density SMC and SVGD initialization

For ordinary density targets, SMC and SVGD use a Gaussian
initial distribution with mean mean0 in every coordinate
and covariance std0 squared times the identity matrix.
The defaults are mean0 = 0 and std0 = 1.

Explicit density paths and Bayesian posterior targets
continue to use their embedded initial distribution
or prior, respectively.

Ordinary-density SMC constructs a geometric density path
between its normalized reference and the target.
The same path is used for importance weighting and HMC
mutation. Its implementation is shared with LFIS.

At the library level, ordinary-density SMC requires
initial_sampler_cl to be a packed reference distribution,
rather than a sampling-only callable. The reference must
provide a normalized, differentiable joint density with
suitable support. Custom density objects defining their
own tempering paths retain their existing behavior.

SVGD uses the reference only for initialization and
continues to evaluate the terminal target score directly.

Historical ordinary-density SMC runs using the old power
tempering convention require regeneration. Existing
explicit density-path and posterior runs are unaffected
by this correction.

## Direct iid reference ensembles

Direct iid reference sampling is available for the
following benchmark targets:

- iso_10D
- aniso_10D
- funnel
- gmm_2D_9

Gaussian references use the packed target distribution.
Funnel references use the conditional Gaussian
construction with the target's first-coordinate standard
deviation. Gaussian mixture references use categorical
probabilities determined by the effective logweights,
including the density's epsilon adjustment.

The target density definitions and normalizers are
unchanged. Direct sampling from an unnormalized mixture
uses its normalized component probabilities.

The metric pipeline generates the same number of
reference particles as the actual saved terminal ensemble.

The optional sampler configuration field reference_seed
controls reference generation and defaults to zero.
Reference keys use a dedicated fold_in stream tag.
Funnel and mixture samplers split independent subkeys
for their constituent random draws.

Identical target parameters, sample counts, reference
seeds, and numerical environments reproduce the same
reference ensemble across sampling methods.

Historical Gaussian reference realizations differ under
the new domain-separated key convention. Reference-
dependent metric values should be recomputed when
combining historical and new benchmark results.

Direct iid reference generation is not currently
implemented for logistic regression, DW-4, or LJ-13.
Unsupported targets raise ReferenceUnavailableError,
a subclass of NotImplementedError, rather than
substituting approximate reference ensembles.

## Target normalization metrics

Analytical target log-normalizers are available through
get_reference_log_z in density_targets.py.

Gaussian and funnel targets have unit normalizer.
For Gaussian mixtures, the normalizer is the sum of
the effective epsilon-adjusted component weights
divided by the number of components.

The metric pipeline reads the existing normalization
diagnostic artifact and includes the following fields
when available:

- log_z_estimate: persisted sampler estimate.
- reference_log_z: analytical target log-normalizer.
- log_z_error: absolute difference between the two.

Relative SMC and LFIS estimates are compared under the
benchmark convention of normalized initial densities
and an intended terminal target.

The normalization comparison does not independently
certify terminal-path completion or historical sampler
correctness. LFIS time-grid limitations are tracked
separately in issue #33.

Unknown target normalizers and missing estimates are
omitted rather than represented by numerical zeros.

No estimated reference normalizers are currently
provided for logistic regression, DW-4, or LJ-13.

Normalization metrics currently share the metric
pipeline's execution and serialization workflow.
Their availability therefore remains subject to
successful completion of the preceding metrics.


## Reference-independent metrics

When direct reference generation is unavailable, the
metric pipeline omits reference-dependent comparisons
and continues with applicable reference-independent
metrics.

Mean target log-density and available normalization
diagnostics do not require reference samples.
Mode probabilities, coverage, and outside mass also
remain applicable when mode definitions are available.

Only ReferenceUnavailableError is handled as intentional
reference unavailability. Unexpected reference-generation
errors and metric computation failures still propagate.

Unavailable comparisons are omitted, not assigned zero.
Existing metric definitions and reference-dependent
comparisons are unchanged.

## Importance ESS and evaluation-count metrics

The metric pipeline consumes the persisted terminal
log-weights and evaluation-count artifacts when available.

The importance_ess field is computed using the existing
importance-weight ESS metric with logarithmic weights.
The pipeline requires one log-weight per terminal particle.

Importance ESS measures weight concentration. It does
not measure particle independence or MCMC autocorrelation.
No importance ESS is fabricated for unweighted methods.

Evaluation counts are exposed using nine scalar fields:

- training_density, training_gradient, training_hvp
- sampling_density, sampling_gradient, sampling_hvp
- total_density, total_gradient, total_hvp

Counts must be nonnegative integers, and each total must
equal the sum of its training and sampling contributions.

These counts measure logical target evaluations per point,
rather than wall-clock time or floating-point operations.
Different operation types are not combined into a scalar
computational cost.

Missing diagnostic artifacts result in omitted fields.
Invalid diagnostic artifacts raise errors.

Neither diagnostic requires reference samples.
The existing distributional metrics continue to evaluate
unweighted terminal particle ensembles.

The metric serializer currently represents scalar counts
as floating-point JSON values. The original counts
artifact preserves integer values.
