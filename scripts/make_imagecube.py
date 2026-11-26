import os
import sys
from decimal import Decimal
from pathlib import Path
import argparse
import shutil

from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Circle
import numpy as np
import yaml

from tabsim.config import load_config, load_obs, get_telescope_definitions, deep_update

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import astropy.io.fits as fits

from utils import get_n_pix
from make_configs import format_frequency, ob_template_path, imagecube_dir
from imaging import column_tag, get_columns, expected_fits_paths, get_reader_class, image_channel, write_channel_fits

def prepare_freqs_and_paths(config, config_path=None):
    """
    returns:
    - freqs: list of frequencies in Hz, of each channel.
      build from config parameters: start_freq, total_bandwidth, n_freq, chan_width
    - ms_paths: dict of lists  of paths to the MS files. Each list is of same length as freqs.
      So have to duplicate MS paths that have multiple channels.
      The dict key is the res_dir of each OB in imaging_params.combine_OB. If it is absent, take the res_dir param.
    - configs: dict res_dir -> OB config.
    - chunk_freqs: dict res_dir -> list of the start frequency of the chunk read for each freq
      (same length as freqs).
    """
    name_template = "SKALowAAstar_obs_{}A_{}T-0000-{}_{}I_0{:02d}F-{}e+08-{}e+08_000PAST_000GAST_000EAST_0SAT_0GRD"
    start_freq_hz = float(config["observation"]["start_freq"]) 
    end_freq_hz = start_freq_hz + float(config["global"]["total_bandwidth"])
    chan_width_hz = float(config["observation"]["chan_width"])
    n_ant = int(config["telescope"]["n_ant"])
    freqs = np.arange(start_freq_hz, end_freq_hz, chan_width_hz)
    print((start_freq_hz, end_freq_hz, chan_width_hz))

    file_paths = {}
    configs = {}
    chunk_freqs = {}
    if config["imaging_params"].get("combine_OB") is not None:
        for ob in config["imaging_params"]["combine_OB"]:
            ob_config = yaml.safe_load(open(ob_template_path(config_path, ob)))
            res_dir = ob_config["global"]["res_dir"]
            configs[res_dir] = ob_config
            n_freqs = ob_config["observation"]["n_freq"]
            n_int = ob_config["observation"]["n_int"]
            t_int = ob_config["observation"]["int_time"]
            n_time = ob_config["observation"]["n_time"]
            df_ms = chan_width_hz*n_freqs
            freqs_trunc = ((freqs - freqs[0])//df_ms)*df_ms + freqs[0]
            chunk_freqs[res_dir] = list(freqs_trunc)
            file_paths[res_dir] = [f"./results/{res_dir}/{name_template.format(n_ant, n_time, int((n_time-1)*t_int), n_int+1, n_freqs, f"{(freq/1e8):.3f}", f"{(freq/1e8)+((n_freqs-1)*chan_width_hz/1e8):.3f}")}"
                            f"/{name_template.format(n_ant, n_time, int((n_time-1)*t_int), n_int+1, n_freqs, f"{(freq/1e8):.3f}", f"{(freq/1e8)+((n_freqs-1)*chan_width_hz/1e8):.3f}")}." for freq in freqs_trunc]
    else:
        res_dir = config["global"]["res_dir"]
        configs[res_dir] = config
        n_freqs = config["observation"]["n_freq"]
        n_int = config["observation"]["n_int"]
        t_int = config["observation"]["int_time"]
        n_time = config["observation"]["n_time"]
        df_ms = chan_width_hz*n_freqs
        freqs_trunc = ((freqs - freqs[0])//df_ms)*df_ms + freqs[0]
        ## (((freqs - startf)//dfms)*dfms) + startf
        #print("chan_width_hz:", chan_width_hz)
        #print("df_ms:", df_ms)
        #print("freqs_trunc:", freqs_trunc)
        chunk_freqs[res_dir] = list(freqs_trunc)
        file_paths[res_dir] = [f"./results/{res_dir}/{name_template.format(n_ant, n_time, int((n_time-1)*t_int), n_int+1, n_freqs, f"{(freq/1e8):.3f}", f"{(freq/1e8)+((n_freqs-1)*chan_width_hz/1e8):.3f}")}"
                    f"/{name_template.format(n_ant, n_time, int((n_time-1)*t_int), n_int+1, n_freqs, f"{(freq/1e8):.3f}", f"{(freq/1e8)+((n_freqs-1)*chan_width_hz/1e8):.3f}")}." for freq in freqs_trunc]

    return freqs, file_paths, configs, chunk_freqs

def make_images(file_paths, fov, dx, freqs, config, ob_configs, columns, output_dir):
    n_l = n_m = get_n_pix(config)

    print("Fov [deg], dx [arcsec]:", np.rad2deg(fov), np.rad2deg(dx) * 3600)
    print("n_l, n_m:", n_l, n_m)
    print("Imaged columns:", columns)

    all_images = {column: [] for column in columns}
    all_rms = {column: [] for column in columns}
    all_psf = []

    output_dir.mkdir(parents=True, exist_ok=True)

    ob_keys = list(file_paths.keys())

    # Integration time, and total observing time summed over the combined OBs (FITS PEINTTIM, PETOTTIM).
    int_time = float(config["observation"]["int_time"])
    total_time = sum(
        float(c["observation"]["n_time"]) * float(c["observation"]["int_time"]) for c in ob_configs.values()
    )

    reader_class = get_reader_class(config)
    file_readers = {
        ob: reader_class(
            u_max_lambda=config["imaging_params"]["u_max"],
            columns=columns,
            baseline_step=config["imaging_params"]["baseline_step"],
            pol_idx=0,
        ) for ob in ob_keys
    }

    for ifreq, freq in enumerate(freqs):
        all_uvw = []
        all_vis = {column: [] for column in columns}

        print(freq)

        #First collect all the uvw and visibilities for this freq from all the OBs
        for ob in ob_keys:
            # Channel index inside the chunk, counted from the first frequency (as freqs_trunc).
            chan_width_ob = float(ob_configs[ob]["observation"]["chan_width"])
            freq_idx = int(round((freq - freqs[0]) / chan_width_ob)) % int(ob_configs[ob]["observation"]["n_freq"])
            uvw_ms, vis_ms = file_readers[ob].read_obs(file_path=file_paths[ob][ifreq], freq=freq, freq_idx=freq_idx)
            all_uvw.append(uvw_ms)
            for column in columns:
                all_vis[column].append(vis_ms[column])

        #Second concatenate all the uvw and visibilities for this freq from all the OBs
        all_uvw = np.concatenate(all_uvw, axis=0)
        all_vis = {column: np.concatenate(v, axis=0) for column, v in all_vis.items()}

        images, psf_jy_beam, weight = image_channel(all_uvw, all_vis, freq, n_l, dx)
        rms = write_channel_fits(output_dir, freq, images, psf_jy_beam, weight, dx, int_time, total_time)

        for column in columns:
            all_images[column].append(images[column])
            all_rms[column].append(rms[column])
        all_psf.append(psf_jy_beam)

    # Stack all frequency channels into one frequency axis.
    image_cubes = {column: np.concatenate(images, axis=0) for column, images in all_images.items()}
    psf_cube = np.concatenate(all_psf, axis=0)

    print(" Final cube shapes:")
    for column, cube in image_cubes.items():
        print(f"  image_{column_tag(column)}:", cube.shape)
    print("  psf:", psf_cube.shape)

    # All-channel RMS: RMS over the whole cube (every channel has the same number of pixels).
    for column, rms in all_rms.items():
        rms_all = np.sqrt(np.mean(np.square(rms)))
        print(f"All-channel RMS {column_tag(column)}: {rms_all:.6e} Jy/beam")

    return {
        "psf_first": psf_cube[0],
        "image_first": {column: cube[0] for column, cube in image_cubes.items()},
        "image_mean": {column: np.mean(cube, axis=0) for column, cube in image_cubes.items()},
        "rms_all": {column: np.sqrt(np.mean(np.square(rms))) for column, rms in all_rms.items()},
    }

def load_image_cubes(ob_dirs, freqs, columns):
    """
    Load the per-channel FITS of the OB folders ob_dirs (a single OB: a list of one folder) and combine
    the OBs channel by channel, weighted by the FITS WEIGHT (n_vis / 2). Images are dirty / n_vis, so the
    weighted mean is sum(dirty) / sum(n_vis): the image of all OBs gridded jointly. Only 2D arrays are
    kept in memory. Prints each column's all-channel RMS of the combined images.
    Returns the same structure as make_images: the PSF at the first channel, and per column the image
    at the first channel and averaged over all channels.
    """
    def combine(freq, key):
        weighted_sum, weight_sum = 0.0, 0.0
        for ob_dir in ob_dirs:
            with fits.open(expected_fits_paths(ob_dir, freq, columns)[key]) as hdul:
                weight = hdul[0].header["WEIGHT"]
                weighted_sum = weighted_sum + weight * hdul[0].data[0].astype(np.float64)
                weight_sum += weight
        return weighted_sum / weight_sum

    image_first, image_sum = {}, {column: 0.0 for column in columns}
    sq_rms = {column: [] for column in columns}
    for ifreq, freq in enumerate(freqs):
        for column in columns:
            image = combine(freq, column)
            if ifreq == 0:
                image_first[column] = image
            image_sum[column] = image_sum[column] + image
            sq_rms[column].append(np.mean(image**2))

    for column in columns:
        print(f"All-channel RMS {column_tag(column)} ({len(ob_dirs)} OB(s) combined): "
              f"{np.sqrt(np.mean(sq_rms[column])):.6e} Jy/beam")

    return {
        "psf_first": combine(freqs[0], "psf"),
        "image_first": image_first,
        "image_mean": {column: s / len(freqs) for column, s in image_sum.items()},
        "rms_all": {column: np.sqrt(np.mean(sq_rms[column])) for column in columns},
    }

def make_plot(images, frequencies_hz, config, output_name=None, n_obs=1):
    """
    One-row plot: PSF at the first freq channel, then for each imaged column its image at the first
    freq channel and averaged over all freq channels (images = output of make_images / load_image_cubes).
    n_obs: number of OBs combined, shown in the titles if > 1.
    Have colorbars for each image. Save the plot to output_name if provided, otherwise show the plot.
    Have the images in mJy/beam
    """
    #fov = np.deg2rad(config["imaging_params"]["fov_deg"])
    dx = np.deg2rad(config["imaging_params"]["dx_arcsec"]/3600)
    d_sampling = np.deg2rad(config["satcat_sampling"]["Lfov"])

    n_panels = 1 + 2 * len(images["image_first"])
    fig, axs = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5), squeeze=False)
    axs = axs[0]
    obs_label = f" ({n_obs} OBs)" if n_obs > 1 else ""
    n_l = n_m = get_n_pix(config)
    print("n_l, n_m:", n_l, n_m)
    ll, mm = (np.arange(n_l)-n_l//2)*dx, (np.arange(n_m)-n_m//2)*dx
    print("ll min max:", np.min(ll), np.max(ll))

    extent = [ll[0] - dx/2, ll[-1] + dx/2,   # horizontal: left, right
              mm[0] - dx/2, mm[-1] + dx/2]   # vertical: bottom, top
    print("extent:", extent)
    to_deg = FuncFormatter(lambda v, pos: f"{np.degrees(np.arcsin(v)):.1f}")

    im_psf = axs[0].imshow(images["psf_first"].T, extent=extent)
    axs[0].set_title(f"PSF at {frequencies_hz[0]/1e6:.3f} MHz{obs_label}")
    plt.colorbar(im_psf, ax=axs[0], label="Jy/beam")

    for i, column in enumerate(images["image_first"]):
        label = column_tag(column).upper()
        ax_first, ax_avg = axs[1 + 2 * i], axs[2 + 2 * i]

        im_first = ax_first.imshow(images["image_first"][column].T*1e3, extent=extent)
        ax_first.set_title(f"{label} Image at {frequencies_hz[0]/1e6:.3f} MHz{obs_label}")
        plt.colorbar(im_first, ax=ax_first, label="mJy/beam")

        im_avg = ax_avg.imshow(images["image_mean"][column].T*1e3, extent=extent)
        ax_avg.set_title(f"{label} Image Averaged over all Frequencies{obs_label}")
        plt.colorbar(im_avg, ax=ax_avg, label="mJy/beam")

        # RMS (sqrt(mean(image²)), whole field) written on each image, near the bottom edge.
        rms_first = np.sqrt(np.mean(images["image_first"][column]**2))
        rms_mean = np.sqrt(np.mean(images["image_mean"][column]**2))
        text_style = dict(color="white", ha="center", va="bottom", fontsize=11)
        ax_first.text(0.5, 0.03, f"RMS = {rms_first:.2e} Jy/PSF", transform=ax_first.transAxes, **text_style)
        ax_avg.text(0.5, 0.03, f"RMS = {rms_mean:.2e} Jy/PSF\nall-channel RMS = {images['rms_all'][column]:.2e} Jy/PSF",
                    transform=ax_avg.transAxes, **text_style)

    sinr_sampling = np.sin(d_sampling / 2)
    #print("d_sampling in rad and deg:", d_sampling, np.degrees(d_sampling))
    #print("sinr_sampling:", sinr_sampling, "in deg:", np.degrees(np.arcsin(sinr_sampling)))

    for ax in axs:
        ax.xaxis.set_major_formatter(to_deg)
        ax.yaxis.set_major_formatter(to_deg)
        ax.set_xlabel("arcsin(l) [deg]")
        ax.set_ylabel("arcsin(m) [deg]")
        circ_sampling = Circle((0, 0), sinr_sampling, fill=False, color="white", lw=1.2, ls="--")
        ax.add_patch(circ_sampling)

    plt.tight_layout()

    if output_name:
        plt.savefig(output_name)
        print(f"Saved plot to {output_name}")
    else:
        plt.show()


def template_name(config_filename):
    """OB name used by make_configs.py: the template filename without '_template.yaml'."""
    name = Path(config_filename).name
    return name[: -len("_template.yaml")] if name.endswith("_template.yaml") else Path(name).stem


def delete_imaged_zarrs(file_paths, chunk_freqs, ob_templates, freqs, columns, output_dir):
    """
    Delete the zarr stores read by this imaging run, once every FITS file exists.
    ob_templates: dict res_dir -> path of the OB template.
    For each zarr, the chunk's .done marker (<template dir>/<name>/<name>_<freq>.done) is deleted
    first, so a later tabsim array run re-simulates the chunk instead of skipping it.
    """
    missing = [
        path for freq in freqs for path in expected_fits_paths(output_dir, freq, columns).values()
        if not path.exists()
    ]
    if missing:
        print(f"delete_zarr: {len(missing)} expected FITS files missing (e.g. {missing[0]}), no zarr deleted.")
        return

    results_dir = Path("./results").resolve()
    seen = set()
    n_deleted = 0
    for ob, paths in file_paths.items():
        template = Path(ob_templates[ob])
        name = template_name(template)
        for path, chunk_freq in zip(paths, chunk_freqs[ob]):
            zarr_path = Path(path + "zarr")
            if zarr_path in seen:
                continue
            seen.add(zarr_path)

            if zarr_path.suffix != ".zarr" or results_dir not in zarr_path.resolve().parents:
                print(f"delete_zarr: skipped {zarr_path} (not a .zarr inside {results_dir})")
                continue
            if not zarr_path.is_dir():
                print(f"delete_zarr: skipped {zarr_path} (not found)")
                continue

            freq_string = format_frequency(Decimal(int(round(chunk_freq))) / Decimal(10**6))
            done_flag = template.parent / name / f"{name}_{freq_string}.done"
            if done_flag.exists():
                done_flag.unlink()
                print(f"delete_zarr: removed marker {done_flag}")
            else:
                print(f"delete_zarr: WARNING no marker {done_flag}")

            shutil.rmtree(zarr_path)
            print(f"delete_zarr: removed {zarr_path}")
            n_deleted += 1

    print(f"delete_zarr: {n_deleted} zarr stores deleted.")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="YAML configuration file")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    obs_config = load_config(args.config)
    tel_def = get_telescope_definitions(obs_config["telescope"]["name"])
    ant_itrf = np.loadtxt(tel_def["itrf_path"])
    #print(ant_itrf.shape)
    config["telescope"]["n_ant"] = ant_itrf.shape[0]

    freqs, file_paths, ob_configs, chunk_freqs = prepare_freqs_and_paths(config, args.config)
    columns = get_columns(config)

    print("Frequencies [MHz]:", freqs)

    fov = np.deg2rad(config["imaging_params"]["fov_deg"]) #rad
    dx = np.deg2rad(config["imaging_params"]["dx_arcsec"]/3600) #rad
    output_dir = imagecube_dir(config, Path(args.config).parent)
    plot_name = output_dir / "image_cubes_plot.png"

    # Master / PS-combine config (ps_params.combine_OB, no imaging_params.combine_OB): no imaging, combine
    # the OBs' own per-channel FITS and plot into the master's folder (zarrs are not touched).
    combine_ps = (config.get("ps_params") or {}).get("combine_OB")
    if combine_ps is not None and config["imaging_params"].get("combine_OB") is None:
        templates = [ob_template_path(args.config, ob) for ob in combine_ps]
        ob_dirs = [imagecube_dir(yaml.safe_load(open(t)), t.parent) for t in templates]
        incomplete = []
        for ob_dir in ob_dirs:
            expected = [path for freq in freqs for path in expected_fits_paths(ob_dir, freq, columns).values()]
            missing = [path for path in expected if not path.exists()]
            if missing:
                incomplete.append(ob_dir)
                print(f"{ob_dir}: {len(missing)} of {len(expected)} expected FITS missing (e.g. {missing[0]}).")
        if incomplete:
            print(f"{len(incomplete)} of {len(ob_dirs)} OBs incomplete: nothing done.")
            sys.exit(1)
        print(f"Combining the FITS of {len(ob_dirs)} OBs: plot only.")
        images = load_image_cubes(ob_dirs, freqs, columns)
        output_dir.mkdir(parents=True, exist_ok=True)
        make_plot(images, freqs, config, output_name=plot_name, n_obs=len(ob_dirs))
        return

    # overwrite: image everything. Otherwise image only if no FITS exists, plot only if all exist,
    # and do nothing if some are missing (should not happen).
    expected = [path for freq in freqs for path in expected_fits_paths(output_dir, freq, columns).values()]
    present = [path for path in expected if path.exists()]
    print(f"Expected {len(expected)} FITS in {output_dir}, found {len(present)} present.")
    if config["imaging_params"].get("overwrite", False) or not present:
        dict_res = make_images(file_paths, fov, dx, freqs, config, ob_configs, columns, output_dir)
        print(f"Saved image cubes ({', '.join(column_tag(c) for c in columns)}) and PSF to: {output_dir}")
    elif len(present) == len(expected):
        print(f"All {len(expected)} expected FITS present in {output_dir}: plot only.")
        dict_res = load_image_cubes([output_dir], freqs, columns)
    else:
        missing = next(path for path in expected if not path.exists())
        print(f"{len(present)} of {len(expected)} expected FITS present in {output_dir} (e.g. missing {missing}): nothing done.")
        sys.exit(1)

    #make a plot
    make_plot(dict_res, freqs, config, output_name=plot_name)

    if config["imaging_params"].get("delete_zarr", False):
        if config["global"]["keep_ms"] is True:
            print("delete_zarr: images were made from MS, no zarr deleted.")
        else:
            combine_ob = config["imaging_params"].get("combine_OB")
            if combine_ob is not None:
                # ob_configs is filled in the combine_OB order.
                ob_templates = {res_dir: ob_template_path(args.config, ob) for res_dir, ob in zip(ob_configs, combine_ob)}
            else:
                ob_templates = {config["global"]["res_dir"]: args.config}
            delete_imaged_zarrs(file_paths, chunk_freqs, ob_templates, freqs, columns, output_dir)

if __name__ == "__main__":
    main()

#./results/skalow_1h_noiseonly/SKALowAAstar_obs_307A_360T-0000-3590_201I_0080F-1.570e+08-1.649e+08_000PAST_000GAST_000EAST_0SAT_0GRD/SKALowAAstar_obs_307A_360T-0000-3590_201I_0080F-1.570e+08-1.649e+08_000PAST_000GAST_000EAST_0SAT_0GRD.ms
#./results/skalow_1h_noiseonly/SKALowAAstar_obs_307A_360T-0000-3590_201I_080F-1.570e+08-1.649e+08_000PAST_000GAST_000EAST_0SAT_0GRD/SKALowAAstar_obs_307A_360T-0000-3590_201I_080F-1.570e+08-1.649e+08_000PAST_000GAST_000EAST_0SAT_0GRD.ms