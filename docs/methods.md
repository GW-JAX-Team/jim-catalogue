# Calculation notes

Performance summaries use the common event set for each waveform. The separate
all-pass table uses the intersection of the samplers' passing events. The
paper configuration identifies the Bilby run used for timing comparisons.

Sampler efficiency is the sampler's likelihood evaluations per sampling second
divided by the highest benchmark likelihood throughput. The estimated
likelihood share uses benchmark timings at the sampler's own batch sizes,
capped at 100%; it is an estimate, not a profiler measurement. Nearby benchmark
grid sizes are paired, with the faster member used for throughput summaries.

XPHM validation compares every parameter against the same member of the
reference ensemble. An event passes against any member when all marginal JSDs
are at most `max(X, k*N)`. `N` is the largest reference-pair JSD for that event
and parameter; `X` is a catalogue percentile of reference-pair JSDs. Both use
the matching sample count. Settings live in `configs/paper.json`.

Evidence comparisons use the ensemble mean log Bayes factor and the mean of
the runs' reported errors. The latter is a single-run uncertainty scale, not
the uncertainty of the ensemble mean. The evidence summaries use every event in the reference ensemble.

Other waveforms use single-reference comparison tables. The XAS tables omit
aligned-spin parameter comparisons, so their validation flags apply to the
included marginals only.

## Periodic parameters

The SMC-GW estimator has two periodic-KDE issues. In `estimate_kappa`, the bandwidth search uses
`cos(kappa * angles - mu_k)` with generally non-integer trial values of `kappa`.
Rotating and rewrapping an angle can therefore change the selected bandwidth.
Also, the circular KDE evaluates on a full-prior grid while its caller supplies
a grid over the empirical overlap; the returned values do not correspond to
the caller's grid coordinates. Upstream source and licence details are in
[`vendor/NOTICE`](../scripts/shared/vendor/NOTICE).

The angle-shift check rotates both GW170818 NS AW azimuth samples by half a
period, retaining the original bounds, sample counts, comparison settings,
and event RNG. This preserves the physical comparison. The unshifted JSD is
115.8630 mbits; the diagnostic gives 1.0142 mbits. The check measures sensitivity to the angular origin; it does not separate
the contributions of the two estimator issues.

Reproduce it with:

```bash
python -m scripts.tables.generate_validation_macros --tex-dir outputs
```
Inspect the `half_period_shift` row in `accuracy_diagnostics.csv` and
`valValidationNsAwShiftedAzimuthJsd` in `accuracy.tex`. The same command records
the time-outlier sample-removal checks. Sample removal applies only to the diagnostic calculations.
