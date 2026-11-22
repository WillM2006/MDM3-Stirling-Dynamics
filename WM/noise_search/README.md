# Sensor noise and wave recovery

A paired sensitivity test on the team's archived 15 m recordings, using the inversion and scoring functions from main at `853d548`. The study compares white sensor noise, slow sensor drift and relative clock offsets. Every fit uses the original nine channels and the strip-theory transfer functions. The simulated sea and the Capytaine recordings stay fixed within each comparison.

## Design

- The primary test uses original seeds 0, 5, 10 and 15 (120 recordings, 184 wave systems). Each recording is evaluated at its original noise level and at 10× and 100× the nominal amplitude of one error source at a time. A separate check uses seeds 2 and 12 (60 recordings). It tests white noise in the six pressure channels, the three motion channels and both groups together. MLM is also evaluated at 2×, 3× and 5×.
- Noise is added at the native sampling rate. White noise follows the channel densities in [sensors.py](../sensors.py). Drift follows that file's Gauss–Markov processes for roll, pitch and pressure and its random walk for vertical acceleration. The clock test shifts each archived channel by a fixed independent offset using cubic interpolation. It approximates acquisition-time error by shifting a recording that already includes nominal sensor noise. The archived recordings are already quantised. Added noise is applied to those readings.
- At multiplier k the extra independent component has amplitude sqrt(k²−1) times nominal, allowing for the existing noise. The noise draw is shared across amplitudes for a given record, channel and error type. Tenfold pressure noise, for example, corresponds to 50 Pa/√Hz, while tenfold clock error corresponds to 50 ms standard deviation. The factors measure departures from each sensor specification. The three error types contribute different amounts of power inside the fitted band.
- Preprocessing, the 0.05–0.31 Hz band, the estimator implementations and the reference spectrum come from [the project comparison](../results/compare_methods.py). NNLS is run at both prior scales found in the project: τ = 5 in the report and τ = 0.1 on main. M stays at 2.5. Truth is used only to evaluate completed fits, including assignment to the two simulated systems in crossing and mixed seas.
- Main summary values are median absolute errors across wave systems. A system's height is the total significant height times the square root of its wave-power share. The full directional-spectrum error and total height use one value per recording. The project excludes peak period, direction and spread for systems assigned at most 5% of recovered power. The summary tables count these misses. The peak-period check scores the same fits against both the realised Welch peaks and the input periods.
- Paired tables first take each system's change in absolute error from its own baseline, then the median within each sea state and across the 30 states. Intervals resample whole states within each of the four families (10,000 draws). They describe variation across the simulated cases, conditional on the tested seeds. The shaded band in the white-noise figure is the middle 50% of recordings.
## Reproduce

Extract the team's sensor archive and set `records` below to the folder containing `seastate_A_wind` and its neighbours. Use the project's scientific Python environment with NumPy, pandas (2.2+), SciPy, Matplotlib (3.7+) and Capytaine. Run from this directory. Use a fresh output directory when changing the code or source recordings, since individual fits are cached for restart.

```sh
records=/path/to/sensor_data_states
out=/path/to/noise_results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python run_study.py --data "$records" --out "$out" --stage prepare
python run_study.py --data "$records" --out "$out" --stage fast
python run_study.py --data "$records" --out "$out" --stage mem
python confirm.py --data "$records" --out "$out"
python white_levels.py --data "$records" --out "$out"
python check_period.py --data "$records" --out "$out"
python summarise.py --out "$out"
```

`python verify_baseline.py --data "$records" --out "$out"` also checks the published repository cache. This check uses all 20 original A wind seeds.

The score tables, bootstrap intervals and figures are written to the specified output directory.
