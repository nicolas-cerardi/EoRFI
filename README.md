
# EoRFI

## Summary
EoRFI is a simulation pipeline for radio-interferometric observations, dedicated to the study of the Radio-Frequency Interference (RFI) impact from satellite mega constellations on Epoch of Reionization science. It binds together 4 underlying codes:
- Modelling and sampling from satellite constellations: Analytical-Satsky
- Radio-interferometric simulations: tab-sim
- Visibilities Gridding & Imaging: jax-nufft
- Filtering and Power Spectrum estimation: ps_eor

## Installation
...work in progress...

## Pipeline description

Input: a config `.yaml` file that set the parameters used at any pipeline step

In a nutshell:
1. Satellite sampling. It requires the observation geometry, defined in the `observation` and `satcat_sampling` parameter groups.
2. Interferometry and imaging. It requires spectral models, observational and gridding parameters: see the `imaging_params`, `telescope`, `observation` and `output` sections in the config.
3. PS estimation, using the `imaging_params` and `ps_params` parameter groups.

## Usage example

### Single OB mode

### Multi OB mode

## Docs
...work in progress...

