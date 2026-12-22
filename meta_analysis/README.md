# Meta-analysis

The meta-analysis pipeline separates sample generation
(`run_analysis.py`) from metric evaluation (`run_metrics.py`).
For mathematical definitions and metric APIs, see the
[Sampling Metrics documentation](../rmc/metrics/README.md).

## Nine-mode Gaussian benchmark

The `gmm_2D_9` configurations provide a common benchmark for
RWMH, HMC, SMC, SVGD, LFIS, PIS, and DDS. Each configuration
uses 2000 terminal particles, sampling seed 10, and reference
seed 0. Method-specific computational budgets are specified
in the corresponding configuration files.

From the repository root, with the RMC environment activated:

```bash
export PYTHONPATH="$PWD"
cd meta_analysis

for method in RWMH HMC SMC SVGD LFIS PIS DDS; do
    python run_analysis.py "config_${method}_gmm_2D_9.json"
done

for method in RWMH HMC SMC SVGD LFIS PIS DDS; do
    python run_metrics.py "config_${method}_gmm_2D_9.json"
done
```

To execute a single method, use its corresponding top-level
configuration file. Sampling and metric artifacts are written
under `results_gmm_2D_9/<method>/gmm_2D_9/`.

These configurations provide initial benchmark settings.
Computational budgets differ between methods, and the settings
are not intended to establish equal-cost or tuned comparisons.

## Sampling artifacts

Each configured method and target has a target-specific output directory.

| File | Contents |
|---|---|
| `samples_TARGET.npy` | Terminal particles, shape `(N, d)` |
| `counts_TARGET.json` | Target evaluation counts |
| `log_weights_TARGET.npy` | Optional terminal log-weights, shape `(N,)` |
| `normalization_TARGET.json` | Optional log-normalizer estimate and metadata |
| `eval_metrics_TARGET.json` | Evaluated benchmark metrics |

Terminal particles and log-weights share the same ordering.
Persistence preserves the original weights without normalization
or additional resampling.

Weighted methods must provide one log-weight per particle and a
finite scalar normalization estimate. Negative-infinite log-weights
are permitted when at least one weight is finite; NaN, positive
infinity, and zero total weight mass are rejected.

Diagnostics are validated before writing new sampling artifacts.
Successful unweighted runs remove stale weight and normalization
files. Artifact writes are not transactional.

## Target and initialization conventions

For `LogDensityPath`, omitted tempering selects the terminal
density and score. Explicit tempering selects the geometric
interpolation between the initial and terminal densities.

For `LogDensityPosterior`, `log_target` includes both prior and
likelihood. Explicit posterior tempering scales only the likelihood;
LFIS uses the likelihood in its temporal derivative.

For ordinary density targets, SMC and SVGD initialize from a Gaussian
with mean `mean0` in every coordinate and covariance `std0**2 * I`.
The defaults are zero mean and unit standard deviation.
Explicit paths and posterior targets retain their embedded
initial distributions or priors.

Ordinary-density SMC uses a geometric path from its normalized
reference to the target for both importance weighting and mutation.
At the library level, this requires a packed, normalized,
differentiable reference density with suitable support.
Custom tempering paths retain their existing behavior.
SVGD uses the reference only for initialization.

## Reference ensembles

| Target | Direct iid reference | Analytical normalizer |
|---|---|---|
| `iso_10D` | Yes | Yes |
| `aniso_10D` | Yes | Yes |
| `funnel` | Yes | Yes |
| `gmm_2D_9` | Yes | Yes |
| `logistic_sonar` | No | No |
| `DW-4` | No | No |
| `LJ-13` | No | No |

Reference ensembles match the actual terminal particle count.
The optional sampler configuration field `reference_seed` defaults
to zero and uses a dedicated random-key stream.
Identical target parameters, counts, seeds, and numerical
environments reproduce the same references across methods.

Funnel references use conditional Gaussian sampling.
Mixture references use normalized effective component weights,
including the density's epsilon adjustment.

Unsupported targets raise `ReferenceUnavailableError`, a subclass
of `NotImplementedError`. The metric pipeline handles this exception
by omitting reference-dependent comparisons. No approximate reference
ensemble is substituted.

## Metric outputs

Distributional comparisons currently use unweighted terminal particles.

| Metric fields | Required information |
|---|---|
| `mean_error`, `second_moment_error` | Reference samples |
| `mmd`, `wasserstein`, `sinkhorn` | Reference samples |
| `logd_generated_mean` | Target log-density |
| `logd_signed_difference`, `logd_absolute_error` | Target log-density and reference samples |
| `probabilities`, `coverage`, `outside_mass` | Mode definitions |
| `tv` | Mode definitions and reference samples |
| `importance_ess` | Terminal log-weights |
| `log_z_estimate` | Normalization artifact |
| `reference_log_z` | Analytical target normalizer |
| `log_z_error` | Estimated and reference log-normalizers |
| Evaluation counts | Counts artifact |

Mode-region metrics are currently evaluated for `gmm_2D_9`.

Importance ESS measures weight concentration, not particle
independence or MCMC autocorrelation. It is omitted when
log-weights are unavailable.

Evaluation counts use the nine fields formed by combining the
phases `training`, `sampling`, and `total` with the operations
`density`, `gradient`, and `hvp` (e.g., `total_gradient`).
Counts are nonnegative integers, with total equal to training
plus sampling for each operation.

These are logical target evaluations per point, not wall-clock
time or FLOPs. DDS importance weights require one additional
density evaluation per terminal particle; PIS logarithmic weight
output requires no additional evaluations.

Unavailable metrics are omitted rather than assigned zero.
Invalid artifacts and unexpected computation failures propagate.
Metric JSON preserves integer counts and serializes arrays
as lists or nested lists. Nonfinite values are rejected before
opening the output file.

### Sinkhorn configuration

Optional Sinkhorn parameters can be specified in each method-target
configuration:

```json
"sinkhorn": {
    "epsilon": 0.1,
    "objective_atol": 0.0001,
    "objective_rtol": 0.01,
    "max_iterations": 5000,
    "check_interval": 250
}
```

Omitted parameters use the library defaults shown above.
Use common regularization and accuracy conventions across samplers
evaluated on the same target.

If Sinkhorn fails numerically or does not achieve the requested
accuracy, the pipeline prints a warning, omits `sinkhorn`, and
retains the remaining metrics. Invalid parameters and unexpected
errors propagate.

## Normalization conventions

| Method | Log-weights | Estimate type | Estimator |
|---|---|---|---|
| RWMH | Not applicable | Not applicable | - |
| HMC | Not applicable | Not applicable | - |
| SVGD | Not applicable | Not applicable | - |
| SMC | Sequential importance | `ratio` | `sequential_importance_sampling` |
| LFIS | Flow importance | `ratio` | `thermodynamic_integration` |
| PIS | Path importance | `absolute` | `path_importance_sampling` |
| DDS | Path importance | `absolute` | `path_importance_sampling` |

Normalization metadata contains `log_z_estimate`, `estimate_type`,
and `estimator`.

SMC estimates include contributions from resampling events.
LFIS uses thermodynamic integration.
PIS and DDS use the log-mean-exp of terminal importance weights.

Relative estimates are compared with absolute target normalizers
under the benchmark convention of a normalized initial density
and an intended terminal target. This comparison does not certify
terminal-path completion or historical sampler correctness.

Gaussian and funnel targets have unit normalizer. Gaussian mixture
normalizers equal the sum of effective component weights divided
by the component count. Analytical values are provided by
`get_reference_log_z` in `density_targets.py`.

## Limitations and historical compatibility

Known outstanding issues include reference ensembles for
non-directly-sampleable targets (#31) and LFIS time-grid
consistency (#33). Sinkhorn may remain numerically difficult
for heavy-tailed targets at small regularization.

Before combining historical and current benchmark results:

- Regenerate HMC outputs containing leapfrog proposals instead of
  Metropolis-corrected terminal states (#24).
- Regenerate affected untempered density-path outputs, including
  historical HMC and SVGD funnel samples (#26).
- Retrain affected PIS and DDS posterior models and regenerate samples.
  Historical ROU posterior weights and dependent operations are also
  affected. Recompute historical posterior log-density metrics (#27).
- Regenerate ordinary-density SMC outputs using the old power
  tempering convention (#28).
- Recompute reference-dependent metrics using the current
  reference-key convention (#29).
- Historical weighted outputs without diagnostic artifacts generally
  cannot recover the missing weights or normalization estimates.
