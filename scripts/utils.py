import numpy as np


def get_n_pix(config):
    """Image size in pixels: the nearest integer to fov/dx.

    Rounding (instead of int()) makes it robust to float noise, e.g. 4 deg / 20 arcsec
    evaluates to 719.9999999999999 and must give 720. Shared by the imaging and the
    power spectrum scripts so both always agree on the grid size.
    """
    fov = np.deg2rad(config["imaging_params"]["fov_deg"])
    dx = np.deg2rad(config["imaging_params"]["dx_arcsec"] / 3600)
    return int(round(fov / dx))
