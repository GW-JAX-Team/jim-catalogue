# Calculation notes

Performance summaries use the common event set for each waveform. The paper
configuration identifies the Bilby run used for timing comparisons.

Sampler efficiency is the sampler's likelihood evaluations per sampling second
divided by the highest benchmark likelihood throughput. The estimated
likelihood share uses benchmark timings at the sampler's own batch sizes.
It is an estimate, not a profiler measurement, and timing differences can give
values above 100%. Nearby benchmark grid sizes are paired, with the faster
member used for throughput summaries.

XPHM validation compares every parameter against the same member of the
reference ensemble. An event passes against any member when all marginal JSDs
are at most `max(X, k*N)`. `N` is the largest reference-pair JSD for that event
and parameter, using the default cap of 5000 samples per reference posterior.
Both `N` and `X` are shared by all samplers. The floor is the smallest value
that gives at most `jsd_floor_max_false_rejections`
expected false rejections when each Bilby run is held out in turn and judged
against the other four, at every sample count used in the comparisons.
In each held-out check, `N` uses the default-cap comparisons among the four
remaining runs, including when the held-out comparisons use fewer samples.
Settings live in `configs/paper.json`.

The same validation can be repeated against the distance-marginalised
reference repeats (`--reference distmarg` in `scripts.validation`), for the
events where all five of them have finished. `N` then comes from those runs,
and `X` stays that of the main runs.

Evidence comparisons use the Bilby run selected for timing comparisons and its
reported uncertainty. The evidence summaries use every event in the reference
ensemble.

Other waveforms use single-reference comparison tables. The XAS tables omit
aligned-spin parameter comparisons, so their validation flags apply to the
included marginals only.

## Periodic parameters

Circular JSDs use a von Mises KDE with the bandwidth rule of
[Taylor (2008)](https://doi.org/10.1016/j.csda.2007.11.003), Eqs. (7)-(8).
The concentration estimate uses the first three integer angular moments,
following `circular::bw.nrd.circular(kappa.est="trigmoments", P=3)`, and the
bandwidth uses the actual subsample size. Both densities are evaluated on the
same full-period grid, without duplicating its endpoint. `jsd_1d` defaults to
512 circular grid points and 100 non-periodic grid points; grid convergence
must be checked for narrow posteriors.

This replaces the upstream circular bandwidth search, which depends on the
angular origin, uses a fixed sample count of two, and ignores the supplied grid
coordinates. Non-periodic parameters retain the calculation of
[Williams et al. (2025)](https://arxiv.org/abs/2506.18977). The
vendored source is unchanged; attribution and licence details are in
[`vendor/NOTICE`](../scripts/shared/vendor/NOTICE).

Subsampling preserves the upstream RNG order: all reference draws, then all
candidate draws. The median and error offsets use the same ten repeats and
millibit conversion. Scaled Bessel functions and an equivalent relative-entropy
calculation avoid overflow and underflow for concentrated circular densities.
Cached comparisons from an earlier estimator must be recalculated, together
with their reference thresholds, before using the revised JSDs for validation.
