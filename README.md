# Cognitive Beamforming for 5G Using Machine Learning

An interactive Streamlit dashboard for a 5G base-station antenna array that adapts its beams to the environment. It steers toward a user, places nulls on interferers, serves several users at once, and uses a machine learning model to find the best beam from a few measurements. Every number shown is computed from the simulation, nothing is hard-coded.

## Features

| Tab | What it does |
|---|---|
| Beam patterns | Uniform, Hamming, Dolph-Chebyshev (SciPy) and MVDR weights on a uniform linear array. Reports array gain, -3 dB beamwidth, peak sidelobe, level at interferers, output SINR and spectral efficiency. Steering can be set manually or from base-station and user locations. |
| Multi-user | Maximum-ratio versus zero-forcing precoding for up to 8 users, with SINR and rate per user. |
| ML beam search | Trains an extra-trees model on simulated channels to pick the best narrow beam from wide-beam measurements, and compares it with exhaustive search, two-stage search and a no-model baseline. |
| About | Assumptions and limits. |

## Example results

Settings: N = 16 antennas, SNR 10 dB per antenna, half-wavelength spacing.

**Interference rejection** (steering 20°, interferers at -40° and 50°, each 20 dB above noise)

| Technique | Peak sidelobe (dB) | Level at interferers (dB) | Output SINR (dB) |
|---|---|---|---|
| Uniform | -13.15 | -20.41 | 9.88 |
| Hamming | -39.37 | -39.98 | 19.98 |
| Dolph-Chebyshev (35 dB) | -35.00 | -35.83 | 19.68 |
| MVDR | -12.89 | -84.26 | 22.00 |

MVDR senses the interferer directions and recovers almost all of the interference-free SINR (22.04 dB).

**Multi-user** (users at -35°, 5° and 40°): sum rate 15.78 bit/s/Hz with maximum-ratio, 17.26 bit/s/Hz with zero-forcing.

**ML beam search** (8 wide-beam measurements, 32 narrow beams, 2,000 test users, fixed seed)

| Method | Measurements | Mean SNR loss (dB) |
|---|---|---|
| Exhaustive search | 32 | 0.01 |
| Two-stage search | 13 | 0.04 |
| ML from wide beams | 8 | 0.39 |
| Strongest wide beam only | 8 | 7.49 |
| Fixed broadside beam | 0 | 22.81 |

The model needs 4x fewer measurements than exhaustive search and loses 0.39 dB on average. Two-stage search is more accurate but needs 13 measurements. At 0 dB SNR per antenna the model degrades to about 10 dB loss, no better than the no-model baseline, so it only helps when the SNR is high enough to give clean measurements.

## How the ML experiment works

1. The array has N antennas and a codebook of 2N narrow beams spread over all angles.
2. Test users sit at random angles within a chosen field of view. The channel is line-of-sight with complex noise.
3. Wide beams are formed from a small sub-array. Their relative powers are the model's only input.
4. An extra-trees regressor, trained on simulated users, predicts the user's direction, and the nearest narrow beam is chosen.
5. Performance is the gain of the chosen beam compared with the best beam, measured on noise-free channels with a separate test set.

## Limitations

- Uniform linear array, line-of-sight channel, azimuth only. No fading, reflections, mutual coupling or hardware errors.
- The model is trained and tested on the same simulated channel type, so its scores do not predict real-network performance.
- Perfect channel knowledge is assumed for spectral efficiency and for the multi-user precoders.
- Location steering uses a flat compass bearing and ignores terrain.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tools

Python, NumPy, SciPy, scikit-learn, Plotly, Streamlit.
