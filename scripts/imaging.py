"""
Imaging code shared by make_imagecube.py and run_tabsim.py:
reading visibilities from zarr / MS, gridding one channel, writing per-channel FITS.
Does not import tabsim.
"""
from pathlib import Path

import jax
import numpy as np
import xarray as xr

jax.config.update("jax_enable_x64", True)

from casacore.tables import table
import astropy.constants as const
import astropy.units as u
import astropy.io.fits as fits

from jax_nufft import make_plan, vis2dirty

# Tag used in the FITS filenames for each known visibility column (zarr and MS names).
# Other columns are tagged with their own name.
COLUMN_TAGS = {
    "vis_rfi": "rfi",
    "RFI_MODEL_DATA": "rfi",
    "vis_calibrated": "cal",
    "CAL_DATA": "cal",
    "noise": "noise",
    "noise_data": "noise",
}
# FITS header key holding each image's RMS, by tag.
RMS_KEYS = {
    "rfi": "RFIRMS",
    "cal": "CALRMS",
    "noise": "NOISERMS",
}


def column_tag(column):
    return COLUMN_TAGS.get(column, column)


def get_columns(config):
    """
    Visibility columns to image, from imaging_params.columns.
    Without it, fall back to the former behaviour: cal_column and rfi_column for MS,
    vis_calibrated and vis_rfi for zarr.
    """
    imaging_params = config["imaging_params"]
    if imaging_params.get("columns"):
        return list(imaging_params["columns"])
    if config["global"]["keep_ms"] is True:
        return [imaging_params["cal_column"], imaging_params["rfi_column"]]
    return ["vis_calibrated", "vis_rfi"]


def expected_fits_paths(output_dir, freq, columns):
    """FITS files written for one frequency: one image per column, plus the PSF."""
    paths = {column: output_dir / f"image_{column_tag(column)}_{(freq/1e6):.1f}.fits" for column in columns}
    paths["psf"] = output_dir / f"psf_{(freq/1e6):.1f}.fits"
    return paths


class ReaderOB:
    """
    Common part of the MS and zarr readers: Hermitian symmetrisation, u_max cut and removal
    of NaN visibilities, applied to the declared columns only. Subclasses implement _read, which
    returns uvw (n_vis, 3) and a dict column -> visibilities (n_vis,) for one frequency.
    """
    def __init__(self, u_max_lambda, columns, baseline_step, pol_idx):
        self.u_max_lambda = u_max_lambda
        self.columns = list(columns)
        self.baseline_step = baseline_step
        self.pol_idx = pol_idx

    def read_obs(self, file_path, freq, freq_idx):
        uvw, vis = self._read(file_path, freq_idx)

        uvw_sym = np.concatenate([uvw, -uvw], axis=0)
        vis_sym = {
            column: np.concatenate([v, np.conj(v)], axis=0).astype(np.complex128)
            for column, v in vis.items()
        }
        print(uvw_sym.shape, {column: v.shape for column, v in vis_sym.items()})

        if self.u_max_lambda is not None:
            u_max_m = self.u_max_lambda * (const.c.to(u.m/u.s).value / freq)
            uvw_norm = np.linalg.norm(uvw_sym, axis=1)
            print("U_max [m]:", u_max_m)
            keep = uvw_norm <= u_max_m
            print("Number of baselines kept:", np.sum(keep), "out of", len(keep))
        else:
            keep = np.ones(len(uvw_sym), dtype=bool)

        uvw_filtered = uvw_sym[keep]
        vis_filtered = {column: v[keep] for column, v in vis_sym.items()}

        # Drop the visibilities that are NaN in any imaged column (same mask on uvw, so the PSF follows).
        nan_mask = np.zeros(len(uvw_filtered), dtype=bool)
        for v in vis_filtered.values():
            nan_mask |= np.isnan(v)
        if nan_mask.any():
            print(f"NaNs at freq {freq} Hz in {file_path}:", {column: int(np.isnan(v).sum()) for column, v in vis_filtered.items()},
                  "-> dropping", nan_mask.sum(), "/", nan_mask.size, "visibilities")
            vis_filtered = {column: v[~nan_mask] for column, v in vis_filtered.items()}
            uvw_filtered = uvw_filtered[~nan_mask]

        return uvw_filtered, vis_filtered

class MSReaderOB(ReaderOB):
    def _read(self, file_path, freq_idx):
        ms = table(file_path+"ms", readonly=True, ack=False)
        try:
            missing = [column for column in self.columns if column not in ms.colnames()]
            if missing:
                raise ValueError(f"Columns {missing} not in {file_path}ms. Available: {ms.colnames()}")
            uvw = ms.getcol("UVW", rowincr=self.baseline_step)
            vis = {
                column: ms.getcol(column, rowincr=self.baseline_step)[:, freq_idx, self.pol_idx]
                for column in self.columns
            }
        finally:
            ms.close()
        return uvw, vis

class ZarrReaderOB(ReaderOB):
    def _read(self, file_path, freq_idx):
        xds = xr.open_zarr(file_path+"zarr", consolidated=True)
        try:
            missing = [column for column in self.columns if column not in xds.data_vars]
            if missing:
                raise ValueError(f"Columns {missing} not in {file_path}zarr. Available: {list(xds.data_vars)}")
            n_int_samples = xds.n_int_samples
            n_time_fine = xds.n_time_fine
            t_idx = np.arange(n_int_samples // 2, n_time_fine, n_int_samples)
            uvw = xds["bl_uvw"].values[t_idx][::self.baseline_step].reshape(-1, 3)
            # Select the channel (last dimension) before loading: only this channel is read.
            vis = {
                column: xds[column].isel({xds[column].dims[-1]: freq_idx}).values.flatten()
                for column in self.columns
            }
        finally:
            xds.close()
        return uvw, vis


def get_reader_class(config):
    """MS reader if keep_ms, else zarr reader if keep_zarr."""
    if config["global"]["keep_ms"] is True:
        return MSReaderOB
    if config["global"]["keep_zarr"] is True:
        return ZarrReaderOB
    raise ValueError("Either keep_ms or keep_zarr must be True in the config.")


def image_channel(uvw, vis, freq, n_pix, dx, epsilon=1e-6):
    """
    Grid one channel: PSF and one dirty image per column, all divided by the PSF peak (Jy/beam).

    uvw: (n_vis, 3), Hermitian-symmetrised. vis: dict column -> (n_vis,).
    Returns (images: dict column -> (1, n_pix, n_pix), psf: (1, n_pix, n_pix), weight), where
    weight = n_vis / 2 is the number of visibilities before Hermitian doubling (FITS WEIGHT).
    """
    plan = make_plan(
        uvw,
        np.atleast_1d(freq),
        (n_pix, n_pix),
        dx,
        dx,
        epsilon=epsilon,
    )

    unit_vis = np.ones(uvw.shape[0], dtype=np.complex128)
    psf = vis2dirty(plan, unit_vis[:, None])
    psf_real = np.real(psf)
    psf_peak = np.max(psf_real, axis=(1, 2))
    psf_jy_beam = psf_real / psf_peak[:, None, None]

    print(f"PSF peak: {psf_peak}, nvis: {uvw.shape[0]}", "PSF abs max:", np.max(np.abs(psf)))

    images = {}
    for column, v in vis.items():
        dirty = vis2dirty(plan, v[:, None])
        images[column] = np.real(dirty) / psf_peak[:, None, None]

    return images, psf_jy_beam, uvw.shape[0] / 2


def write_channel_fits(output_dir, freq, images, psf, weight, dx, int_time, total_time):
    """
    Write one channel's FITS files (one image per column, plus the PSF), named by expected_fits_paths.
    Each image's RMS (sqrt(mean(image²)), Jy/beam) goes in its header under RMS_KEYS[tag].
    Returns dict column -> RMS.
    """
    fits_paths = expected_fits_paths(output_dir, freq, list(images))
    common = dict(
        frequencies_hz=np.atleast_1d(freq),
        pixel_size_rad=dx,
        ra_rad=0.0,
        dec_rad=0.0,
        bunit="Jy/beam",
        weight=weight,
        int_time=int_time,
        total_time=total_time,
    )

    rms = {}
    for column, image in images.items():
        rms[column] = float(np.sqrt(np.mean(image**2)))
        rms_key = RMS_KEYS.get(column_tag(column))
        save_image_cube_to_fits(
            image_cube=image,
            output_path=fits_paths[column],
            extra_header={rms_key: rms[column]} if rms_key else None,
            **common,
        )

    save_image_cube_to_fits(image_cube=psf, output_path=fits_paths["psf"], **common)
    return rms


def image_chunk(file_path, reader, freqs, n_pix, dx, output_dir, int_time, total_time):
    """
    Image every channel of one chunk: channel k of the store at file_path (path ending with '.',
    the reader appends 'zarr' or 'ms') has frequency freqs[k].
    Writes one FITS per column per channel, plus one PSF per channel, into output_dir.
    Returns dict column -> list of per-channel RMS.
    """
    rms = {column: [] for column in reader.columns}
    for freq_idx, freq in enumerate(freqs):
        uvw, vis = reader.read_obs(file_path=file_path, freq=freq, freq_idx=freq_idx)
        images, psf, weight = image_channel(uvw, vis, freq, n_pix, dx, epsilon=1e-8)
        channel_rms = write_channel_fits(Path(output_dir), freq, images, psf, weight, dx, int_time, total_time)
        for column, value in channel_rms.items():
            rms[column].append(value)
    print("Imaged with epsilon", 1e-8)
    return rms


def save_image_cube_to_fits(
    image_cube,
    output_path,
    frequencies_hz,
    pixel_size_rad,
    ra_rad,
    dec_rad,
    bunit,
    int_time,
    total_time,
    weight=None,
    extra_header=None,
    overwrite=True,
):
    """
    Save a real-valued image cube to FITS.

    Parameters
    ----------
    image_cube : ndarray
        Image cube with shape (n_freq, ny, nx).

    output_path : str or pathlib.Path
        Destination FITS filename.

    frequencies_hz : array-like
        Frequency associated with every cube slice, in Hz.

    pixel_size_rad : float
        Angular pixel size in radians.

    ra_rad, dec_rad : float
        Coordinates of the image reference point in radians.
        They are converted to degrees for the FITS header.

    bunit : str
        FITS image unit, for example ``"Jy/beam"`` or ``"1"``.

    int_time, total_time : float
        Integration time and total observing time in seconds (PEINTTIM, PETOTTIM, read by ps_eor).

    extra_header : dict, optional
        Additional header keys, e.g. the image RMS.

    overwrite : bool
        Overwrite an existing file.
    """
    cube = np.asarray(image_cube)
    frequencies_hz = np.asarray(frequencies_hz, dtype=np.float64).reshape(-1)

    if np.iscomplexobj(cube):
        raise ValueError("The FITS image cube must be real-valued, but complex data were provided.")

    if cube.ndim == 2:
        cube = cube[None, :, :]
    elif cube.ndim != 3:
        raise ValueError("image_cube must have shape (ny, nx) or " + f"(n_freq, ny, nx); received {cube.shape}.")

    n_freq, ny, nx = cube.shape

    if frequencies_hz.size != n_freq:
        raise ValueError(
            "The number of frequencies must match the first cube dimension: "
            f"{frequencies_hz.size} frequencies for cube shape {cube.shape}."
        )

    if not np.all(np.isfinite(frequencies_hz)):
        raise ValueError("frequencies_hz contains non-finite values.")

    # The loader assumes a linear frequency axis:
    # Therefore, require regular channel spacing.
    if n_freq > 1:
        frequency_steps = np.diff(frequencies_hz)
        chan_width_hz = np.median(frequency_steps)
    else:
        # CDELT3 is not physically constrained for a one-channel cube.
        chan_width_hz = 1e5

    start_freq_hz = frequencies_hz[0]

    pixel_size_deg = np.degrees(pixel_size_rad)
    ra_deg = np.degrees(ra_rad)
    dec_deg = np.degrees(dec_rad)

    header = fits.Header()

    # Spatial x axis
    header["CTYPE1"] = "RA---SIN"
    header["CUNIT1"] = "deg"
    header["CRPIX1"] = (nx + 1) / 2.0
    header["CRVAL1"] = float(ra_deg)
    header["CDELT1"] = -abs(float(pixel_size_deg))

    # Spatial y axis
    header["CTYPE2"] = "DEC--SIN"
    header["CUNIT2"] = "deg"
    header["CRPIX2"] = (ny + 1) / 2.0
    header["CRVAL2"] = float(dec_deg)
    header["CDELT2"] = abs(float(pixel_size_deg))

    # Frequency axis
    header["CTYPE3"] = "FREQ"
    header["CUNIT3"] = "Hz"
    header["CRPIX3"] = 1.0
    header["CRVAL3"] = float(start_freq_hz)
    header["CDELT3"] = float(chan_width_hz)

    header["BUNIT"] = bunit
    header["OBJECT"] = "target"
    header["TELESCOP"] = "SKA-Low-AA*"
    header["PEINTTIM"] = float(int_time)
    header["PETOTTIM"] = float(total_time)
    header["WEIGHT"] = 1.0 if weight is None else weight
    for key, value in (extra_header or {}).items():
        header[key] = value

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fits.writeto(
        output_path,
        cube.astype(np.float32),
        header=header,
        overwrite=overwrite,
    )

    print(f"Saved: {output_path}")
    print(f"  cube shape: {cube.shape}")
    print(
        "  frequency range [MHz]: "
        f"{frequencies_hz[0] / 1e6:.6f} to "
        f"{frequencies_hz[-1] / 1e6:.6f}"
    )
    print(f"  channel width [MHz]: {chan_width_hz / 1e6:.6f}")

    return output_path
