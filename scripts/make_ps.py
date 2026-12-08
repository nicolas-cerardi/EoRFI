import os
from pathlib import Path
import argparse
import numpy as np
import xarray as xr
import yaml

import ps_eor.datacube as psdc
from ps_eor.datacube import CartDataCube
from ps_eor import pspec, obssimu, psutil, datacube
from ps_eor.datacube import DataCubeCombiner

from tabsim.config import load_config, load_obs, get_telescope_definitions

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import astropy.io.fits as pf
import astropy.constants as const
from utils import get_n_pix
from make_configs import ob_template_path, imagecube_dir
from imaging import column_tag, RMS_KEYS

class TabsimSkaLow(obssimu.SkaLow):
    """SKA-Low station model (SEFD, beam, location) from ps_eor, with the station positions of a tabsim telescope (ITRF = ECEF)."""
    coord_type = obssimu.CoordinateType.ECEF
    tabsim_name = None

    def get_stat_pos_file(self):
        return get_telescope_definitions(self.tabsim_name)["itrf_path"]

class TabsimSkaLowAAstar(TabsimSkaLow):
    """All AA* stations (tabsim SKA-Low-AA*)."""
    name = 'tabsim_ska_low_aastar'
    tabsim_name = 'SKA-Low-AA*'

class TabsimSkaLowAAstar2000m(TabsimSkaLow):
    """AA* stations within 2000 m (tabsim SKA-Low-AA*-2000m)."""
    name = 'tabsim_ska_low_aastar_2000m'
    tabsim_name = 'SKA-Low-AA*-2000m'

# ps_eor telescope model for each tabsim telescope.name (lower case, as tabsim matches names)
PS_TELESCOPES = {klass.tabsim_name.lower(): klass for klass in (TabsimSkaLowAAstar, TabsimSkaLowAAstar2000m)}

def prepare_freqs_and_paths(config, config_path=None, tag="rfi"):
    """
    tag: FITS filename tag of the imaged column used for the PS (imaging.column_tag), e.g. rfi, cal, noise.
    returns:
    - freqs: list of frequencies in Hz, of each channel. 
      build from config parameters: start_freq, total_bandwidth, n_freq, chan_width
    - ms_paths: dict of lists  of paths to the MS files. Each list is of same length as freqs. 
      So have to duplicate MS paths that have multiple channels. 
      The dict key is the res_dir of each OB in ps_params.combine_OB. If it is absent, take the res_dir param.
    """
    start_freq_hz = float(config["observation"]["start_freq"]) 
    end_freq_hz = start_freq_hz + float(config["global"]["total_bandwidth"])
    chan_width_hz = float(config["observation"]["chan_width"])
    n_ant = int(config["telescope"]["n_ant"])
    freqs = np.arange(start_freq_hz, end_freq_hz, chan_width_hz)
    print((start_freq_hz, end_freq_hz, chan_width_hz))

    file_img_paths, file_psf_paths = {}, {}
    configs, image_dirs = {}, {}
    if config["ps_params"].get("combine_OB") is not None:
        for ob in config["ps_params"]["combine_OB"]:
            template = ob_template_path(config_path, ob)
            ob_config = yaml.safe_load(open(template))
            configs[ob_config["global"]["res_dir"]] = ob_config
            image_dirs[ob_config["global"]["res_dir"]] = imagecube_dir(ob_config, template.parent)
    else:
        configs[config["global"]["res_dir"]] = config
        image_dirs[config["global"]["res_dir"]] = imagecube_dir(config, Path(config_path).parent)
    for res_dir, image_dir in image_dirs.items():
        file_img_paths[res_dir] = [str(image_dir / f"image_{tag}_{freq/1e6:.1f}.fits") for freq in freqs]
        file_psf_paths[res_dir] = [str(image_dir / f"psf_{freq/1e6:.1f}.fits") for freq in freqs]

    return freqs, file_img_paths, file_psf_paths, configs

def print_all_channel_rms(file_img_paths, tag):
    """Print each OB's all-channel image RMS, sqrt(mean(rms²)), from the per-channel RMS headers (RMS_KEYS[tag])."""
    rms_key = RMS_KEYS.get(tag)
    for res_dir, files in file_img_paths.items():
        rms = [pf.getheader(file).get(rms_key) for file in files] if rms_key else [None]
        if None in rms:
            print(f"All-channel RMS {tag} ({res_dir}): not available (images without {rms_key} header)")
        else:
            print(f"All-channel RMS {tag} ({res_dir}): {np.sqrt(np.mean(np.square(rms))):.6e} Jy/beam")

def horizon_factor(ob_configs, n_samples=100):
    """Slope of the full-sky horizon line relative to the flat-sky one, for a phase-tracking array
    (Munshi et al. 2025, A&A 693, A276, Eq. 15; same as pslines.get_horizon(kind='lst')):
    k_par = F * wedge_fct(90 deg, z, k_per), with F = (1 + cos a0) / sin a0 = cot(a0/2) and
    a0 the phase-centre altitude. F = 1 at zenith and grows as the phase centre gets lower.
    F is taken at the lowest altitude reached by any OB (pslines: max over the observation;
    here over all combined OBs, since the combined cube holds all their data).

    The hour angle runs from start_time_lha (tabsim, degrees) over n_time * int_time at the
    sidereal rate. Returns (F, lowest altitude in degrees).
    """
    sidereal_deg_per_s = 360 / 86164.0905
    alt_min = np.inf
    for ob_config in ob_configs:
        obs = ob_config["observation"]
        lat = PS_TELESCOPES[ob_config["telescope"]["name"].lower()].location.lat.rad
        dec = np.radians(obs["dec"])
        duration_s = obs["n_time"] * obs["int_time"]
        ha = np.radians(obs["start_time_lha"] + np.linspace(0, duration_s, n_samples) * sidereal_deg_per_s)
        alt = np.arcsin(np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha))
        alt_min = min(alt_min, alt.min())
    if alt_min <= 0:
        print(f"WARNING: phase centre below the horizon (altitude {np.degrees(alt_min):.1f} deg), full-sky horizon line undefined")
        return np.nan, np.degrees(alt_min)
    return (1 + np.cos(alt_min)) / np.sin(alt_min), np.degrees(alt_min)

def make_noise_ps_cube(config, ps_params=None, min_weight=10):
    """Emulates a ps_eor only cube, so to apply filtering later on a true tab-sim generated cube.

    config: OB config (observation, telescope, imaging). ps_params: the PS config's ps_params
    (uv range, filters, window); defaults to config["ps_params"]. In combine mode config is an OB
    template, whose own ps_params are those of the master it was generated from, not those of the
    PS config being run.
    """
    if ps_params is None:
        ps_params = config["ps_params"]
    TIME_RES = 10  # s
    TOT_TIME_SEC = config["observation"]["n_time"] * config["observation"]["int_time"]  # s
    # The two packages use different units: tabsim's start_time_lha is in degrees,
    # ps_eor's hal/har are in hours.
    HAL = config["observation"]["start_time_lha"] / 15
    HAR = HAL + TOT_TIME_SEC/3600
    FREQ_START = float(config["observation"]["start_freq"])
    FREQ_END = FREQ_START + float(config["global"]["total_bandwidth"])
    DF = float(config["observation"]["chan_width"])
    N_POL_AVG = 2
    FILTER_KPAR_MIN = float(ps_params.get("filter_kpar_min", 0.05))  # h cMpc^-1, modes excluded from the spherical average
    FILTER_WEDGE_THETA = float(ps_params.get("filter_wedge_theta", 0.0))  # deg
    print(FREQ_START, type(FREQ_START), FREQ_END, type(FREQ_END), DF, type(DF))
    print(f"PS filters: filter_kpar_min = {FILTER_KPAR_MIN}, filter_wedge_theta = {FILTER_WEDGE_THETA} deg")
    oversampling_factor = 1 / (ps_params["u_max"] * np.radians( config["imaging_params"]["dx_arcsec"] / 3600))
    n_pix = get_n_pix(config)
    dx_deg = config["imaging_params"]["dx_arcsec"] / 3600
    fov_deg = (n_pix - 0.5) * dx_deg
    
    freqs = np.arange(FREQ_START, FREQ_END, DF)
    telescope = PS_TELESCOPES[config["telescope"]["name"].lower()]()
    observation = obssimu.TelescopeSimu(
        telescope, freqs, dec_deg=config["observation"]["dec"], hal=HAL, har=HAR,
        umin=ps_params["u_min"], umax=ps_params["u_max"], timeres=TIME_RES
    )

    coverage = observation.image_gridding(
        fov_deg=fov_deg, min_weight=min_weight, oversampling_factor=oversampling_factor
        )
    pseor_noisecube = coverage.get_noise_std_cube(
        total_time_sec=TOT_TIME_SEC, n_pol_averaged=N_POL_AVG,
    )
    ps_gen = coverage.get_ps_gen(
        filter_kpar_min=FILTER_KPAR_MIN,
        filter_wedge_theta=FILTER_WEDGE_THETA
    )
    ps_gen.config.window_fct = ps_params.get("window_fct", "boxcar")
    print("PS gen window function:", ps_gen.config.window_fct)
    return pseor_noisecube, ps_gen

def compute_datacube(files_image, files_psf, config, ps_params):
    """config: the OB's config; ps_params: the PS config's ps_params (see make_noise_ps_cube)."""
    u_min = ps_params["u_min"]
    u_max = ps_params["u_max"]
    theta_fov = np.deg2rad(config["imaging_params"]["fov_deg"])
    print("theta fov:", theta_fov)
    # ps_eor defaults: 0.5, 0.01 
    # flat1Jy clearly 0.01 is not enough / 0.03 is good enough
    # flatb needs more 0.04
    datacube_cal = CartDataCube.load_from_fits_image_and_psf(
        files_image, files_psf, 
        u_min, u_max, theta_fov, 
        abs_min_weight=0.4, min_weight_ratio=0.03, 
    )
    assert datacube_cal.meta.shape[0] == get_n_pix(config), f"image is {datacube_cal.meta.shape[0]} px but config implies {get_n_pix(config)}: re-image"

    pseor_noisecube, ps_gen = make_noise_ps_cube(config, ps_params)
    datacube_cal_flagged, _ = datacube.get_common_cube(datacube_cal, pseor_noisecube)
    return datacube_cal, datacube_cal_flagged, ps_gen

def compute_power_spectra(dcube, dcube_flagged, ps_gen, config, plot_weights=False):
    if plot_weights:
        print(f'Image: {dcube.weights.meta.shape} pixels, '
            f'{np.degrees(dcube.weights.meta.res) * 60:.2f} arcmin resolution')
        print(f'{dcube.weights.data.shape[1]} uv-cells, '
            f'|u| = {dcube.weights.ru.min():.0f} - {dcube.weights.ru.max():.0f} lambda')
        fig, axes = plt.subplots(1,2, figsize=(10, 4.2))
        dcube.weights.plot_uv(uv_lines=[250, 500, 750, 1000], ax=axes[0], norm='log', vmin=1e1, vmax=3e4)
        axes[0].set_xlabel(r'$u$ [$\lambda$]')
        axes[0].set_ylabel(r'$v$ [$\lambda$]')
        axes[0].set_title(f'Gridded UV coverage')
        dcube_flagged.weights.plot_uv(uv_lines=[250, 500, 750, 1000], ax=axes[1], norm='log', vmin=1e1, vmax=3e4)
        axes[1].set_xlabel(r'$u$ [$\lambda$]')
        axes[1].set_ylabel(r'$v$ [$\lambda$]')
        axes[1].set_title(f'Gridded UV coverage')
        fig.tight_layout()
        plt.savefig(f"./powerspectra/{config['global']['res_dir']}/uv_coverage.png")

    print("PS gen kmin:", ps_gen.kmin)
    kbins = np.logspace(np.log10(ps_gen.kmin), np.log10(1), 10)

    resdict = {
        'unflagged': {
            'spatial': ps_gen.get_ps(dcube),
            '2d': ps_gen.get_ps2d(dcube),
            'spherical': ps_gen.get_ps3d(kbins, dcube)
        },
        'flagged': {
            'spatial': ps_gen.get_ps(dcube_flagged),
            '2d': ps_gen.get_ps2d(dcube_flagged),
            'spherical': ps_gen.get_ps3d(kbins, dcube_flagged)
        }
    }
    return resdict

def make_plot(spatial_ps_cal, ps2d_cal, ps2d_rfi, spherical_ps_cal, spherical_ps_rfi, kbins, output_name="./imagecubes/ps_plot.png"):
    """Make a 2x2 figure.
    Top row is spatial PS (cal, imshow with f as y axis and k_perp as x axis) and Spherical PS (cal and rfi, k as x axis and P(k) as y axis)
    Bottom row is 2D PS (cal, left) and (rfi,  right) (k_perp as x axis and k_par as y axis)
    """
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    #print min max of the data
    print(spatial_ps_cal.data.min(), spatial_ps_cal.data.max())
    # Top left: Spatial PS
    im0 = axs[0, 0].imshow(np.clip(spatial_ps_cal.data, a_min=1e-5, a_max=None), aspect="auto", origin="lower", norm=LogNorm())
    axs[0, 0].set_xlabel("k_perp [1/Mpc]")
    axs[0, 0].set_ylabel("Frequency [MHz]")
    axs[0, 0].set_title("Spatial PS (Calibrated)")
    fig.colorbar(im0, ax=axs[0, 0], label="P(k) [mK^2]")

    # Top right: Spherical PS
    axs[0, 1].semilogy(kbins[:-1], spherical_ps_cal.data, label="Calibrated")
    axs[0, 1].semilogy(kbins[:-1], spherical_ps_rfi.data, label="RFI")
    axs[0, 1].set_xlabel("k [1/Mpc]")
    axs[0, 1].set_ylabel(r"$\Delta^2(k)$ [mK²]")
    axs[0, 1].set_title("Spherical PS")
    axs[0, 1].legend()

    # Bottom left: 2D PS (Calibrated)
    im1 = axs[1, 0].imshow(np.clip(ps2d_cal.data, a_min=0, a_max=None), aspect="auto", origin="lower", norm=LogNorm())
    axs[1, 0].set_xlabel("k_perp [1/Mpc]")
    axs[1, 0].set_ylabel("k_par [1/Mpc]")
    axs[1, 0].set_title("2D PS (Calibrated)")
    fig.colorbar(im1, ax=axs[1, 0], label="P(k) [mK^2]")

    # Bottom right: 2D PS (RFI)
    im2 = axs[1, 1].imshow(np.clip(ps2d_rfi.data, a_min=0, a_max=None).T, aspect="auto", origin="lower", norm=LogNorm())
    axs[1, 1].set_xlabel("k_perp [1/Mpc]")
    axs[1, 1].set_ylabel("k_par [1/Mpc]")
    axs[1, 1].set_title("2D PS (RFI)")
    fig.colorbar(im2, ax=axs[1, 1], label="P(k) [mK^2]")

    #save the figure
    plt.tight_layout()
    plt.savefig(output_name)

def save2txt(ps2d_obj, filename):
        """Write a plain-text table (one row per k_par x k_per cell: k_par,
        k_per, delay, baseline, P and error in K^2 h^-3 cMpc^3, N_eff). See
        :meth:`load`."""
        k_pers, k_pars = np.meshgrid(ps2d_obj.k_per, ps2d_obj.k_par)
        ru, delay = np.meshgrid(ps2d_obj.el / (2 * np.pi), ps2d_obj.delay)
        array_data = np.array([k_pars.flatten(), k_pers.flatten(),
                               delay.flatten(), ru.flatten(),
                               ps2d_obj.data.flatten(), ps2d_obj.err.flatten(),
                               ps2d_obj.n_eff.flatten()]).T
        header = (f'Cylindrically averaged Power Spectra n_kper={len(ps2d_obj.k_per)}, '
                  f'n_kpar={len(ps2d_obj.k_par)}\n')
        header += ('k_par (h cMpc^-1), k_per (h cMpc^-1), Delay (us), Baseline (lambda), '
                   'P (K^2 h^-3 cMpc^3), P_err (K^2 h^-3 cMpc^3), N_eff\n')
        np.savetxt(filename, array_data, fmt='%18.8e', header=header, delimiter=' ')



def plot_and_save(ps_obj, config, z, ps_dim='Spatial', ps_kind='CAL', savetxt=False, horizon=None):
    """z: redshift of the cube's mean frequency, for the horizon wedge lines of the PS2D.
    horizon: (F, lowest altitude in deg) from horizon_factor; the PS2D then also shows the
    full-sky horizon line F * flat-sky line."""
    #print(ps_obj.data)
    if np.all(ps_obj.data == 0):
        print(f"{ps_kind} data is only 0, ps not plotted nor saved")
    else:
        if ps_dim == '2D': #ps_eor's ps2d plot in linear scale is flipped in k_par, so here is a custom plot
            fig, ax = plt.subplots(1,1, figsize=(8,6))
            vmin, vmax = 1e-15, 5e-1 #for smooth:1e-10, 5e-1; for noise 1e-3, 2e1

            im = ax.pcolormesh(ps_obj.k_per, ps_obj.k_par, np.where(ps_obj.data > 0, ps_obj.data, np.nan), norm=LogNorm(vmin=vmin, vmax=vmax), shading='nearest')
            flat_horizon = psutil.wedge_fct(np.radians(90), z, ps_obj.k_per)
            ax.plot(ps_obj.k_per, flat_horizon, c='white', ls=':', lw=0.8, label='flat-sky horizon')
            if horizon is not None and np.isfinite(horizon[0]):
                ax.plot(ps_obj.k_per, horizon[0] * flat_horizon, c='white', ls='-', lw=0.8,
                        label=f'full-sky horizon ($a_{{min}}$ = {horizon[1]:.1f}°)')
            ax.legend(loc='upper left', fontsize=8, facecolor='grey', framealpha=0.5, labelcolor='white')
            ax.axhline(y=float(config["ps_params"].get("filter_kpar_min",0.05)), c='white', ls='-', lw=0.8)
            ax.axhline(y=ps_obj.k_par.min(), c='r', ls=':', lw=0.8)
            fig.colorbar(im, ax=ax, label=r'P [K$^2$ h$^{-3}$ cMpc$^3$]')
            ax.set_xlabel(r'$k_\perp$ [h/cMpc]')
            ax.set_title(f'PS2D {ps_kind}')
            ax.set_ylabel(r'$k_\parallel$ [h/cMpc]')
            ax.set_ylim(ps_obj.k_par.min(), ps_obj.k_par.max())
            fig.savefig(f"./powerspectra/{config['global']['res_dir']}/ps_{ps_dim}_{ps_kind}.pdf")
        else:
            ps_obj.plot(title=f"{ps_dim} power spectra ({ps_kind})")
            plt.savefig(f"./powerspectra/{config['global']['res_dir']}/ps_{ps_dim}_{ps_kind}.pdf")
        if savetxt:
            if ps_dim == '2D':
                save2txt(ps_obj, f"./powerspectra/{config['global']['res_dir']}/ps_{ps_dim}_{ps_kind}.txt")
            elif ps_dim == 'Spherical':
                ps_obj.save_to_txt(f"./powerspectra/{config['global']['res_dir']}/ps_{ps_dim}_{ps_kind}.txt")

def main():
    
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="YAML configuration file")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    obs_config = load_config(args.config)
    tel_def = get_telescope_definitions(obs_config["telescope"]["name"])
    ant_itrf = np.loadtxt(tel_def["itrf_path"])
    config["telescope"]["n_ant"] = ant_itrf.shape[0]

    # Imaged column the PS is computed from (ps_params.column, default vis_rfi): its tag picks the
    # image_<tag>_<f>.fits files and names the outputs (cube_<tag>.h5, ps_*_<TAG>[_flag].*).
    tag = column_tag(config["ps_params"].get("column", "vis_rfi"))
    kind = tag.upper()
    freqs, file_img_paths, file_psf_paths, ob_configs = prepare_freqs_and_paths(config, args.config, tag)

    print_all_channel_rms(file_img_paths, tag)

    output_path = Path(f'./powerspectra/{config["global"]["res_dir"]}/')
    output_path.mkdir(parents=True, exist_ok=True)
    cube_path, cube_flag_path = output_path / f"cube_{tag}.h5", output_path / f"cube_{tag}_flag.h5"

    #check if the cube exists, if yes, load it (unless ps_params.overwrite)
    overwrite = config["ps_params"].get("overwrite", False)
    if not overwrite and os.path.exists(cube_path) and os.path.exists(cube_flag_path):
        dcube = CartDataCube.load(cube_path)
        dcube_flag = CartDataCube.load(cube_flag_path)
        print(f"Loaded existing datacube from {cube_path} and {cube_flag_path}")
        pseor_noisecube, ps_gen = make_noise_ps_cube(config)

    else:
        combiner = DataCubeCombiner(
            umin=config["ps_params"]["u_min"],
            umax=config["ps_params"]["u_max"],
            weighting_mode="full",
        )
        combiner_flag = DataCubeCombiner(
            umin=config["ps_params"]["u_min"],
            umax=config["ps_params"]["u_max"],
            weighting_mode="full",
        )
        for ob_config in ob_configs.values():
            dcube_tmp, dcube_tmp_flag, ps_gen = compute_datacube(file_img_paths[ob_config['global']['res_dir']], file_psf_paths[ob_config['global']['res_dir']], ob_config, config["ps_params"])
            #print(type(dcube_tmp.copy()), type(dcube_tmp_flag.copy().filter_uvrange(config["ps_params"]["u_min"], config["ps_params"]["u_max"])))
            combiner.add(dcube_tmp.copy(),
                        ob_config['global']['res_dir']
            )
            combiner_flag.add(dcube_tmp_flag.copy(),
                        ob_config['global']['res_dir']
            )
        dcube = combiner.get(min_n_nights=1)
        dcube_flag = combiner_flag.get(min_n_nights=1)

        print(f"Saving datacube to {cube_path} and {cube_flag_path}")

        dcube.save(cube_path)
        dcube_flag.save(cube_flag_path)
    
    # Redshift of the cube's mean frequency (ps_eor's own definition: freq_to_z of the band centre),
    # used for the horizon wedge line of the PS2D plots.
    z = psutil.freq_to_z(np.mean(dcube.freqs))
    print(f"Mean frequency {np.mean(dcube.freqs)/1e6:.3f} MHz, z = {z:.4f}")
    horizon = horizon_factor(ob_configs.values())
    print(f"Full-sky horizon line: {horizon[0]:.3f} x flat-sky line (lowest phase-centre altitude {horizon[1]:.1f} deg)")

    resdict_rfi = compute_power_spectra(dcube, dcube_flag, ps_gen, config, plot_weights=True)
    #print shapes
    print("Spatial power spectrum shape:", resdict_rfi['unflagged']['spatial'].data.shape)
    print("2D power spectrum shape:", resdict_rfi['unflagged']['2d'].data.shape)
    print("3D power spectrum shape:", resdict_rfi['unflagged']['spherical'].data.shape)

    #check if how many nans in the data
    print(f"{kind} Spatial PS nans:", np.isnan(resdict_rfi['unflagged']['spatial'].data).sum(), "out of", resdict_rfi['unflagged']['spatial'].data.size)
    print(f"{kind} 2D PS nans:", np.isnan(resdict_rfi['unflagged']['2d'].data).sum(), "out of", resdict_rfi['unflagged']['2d'].data.size)
    print(f"{kind} 3D PS nans:", np.isnan(resdict_rfi['unflagged']['spherical'].data).sum(), "out of", resdict_rfi['unflagged']['spherical'].data.size)

    plot_and_save(resdict_rfi['unflagged']['spatial'], config, z, ps_dim='Spatial', ps_kind=kind, savetxt=True)
    plot_and_save(resdict_rfi['flagged']['spatial'], config, z, ps_dim='Spatial', ps_kind=f'{kind}_flag', savetxt=True)
    #plot_and_save(spatial_ps_rfi, config, scale, ps_dim='Spatial', ps_kind='RFI', savetxt=False)
    plot_and_save(resdict_rfi['unflagged']['2d'], config, z, ps_dim='2D', ps_kind=kind, savetxt=True, horizon=horizon)
    plot_and_save(resdict_rfi['flagged']['2d'], config, z, ps_dim='2D', ps_kind=f'{kind}_flag', savetxt=True, horizon=horizon)
    #plot_and_save(ps2d_rfi, config, scale, ps_dim='2D', ps_kind='RFI', savetxt=False)
    plot_and_save(resdict_rfi['unflagged']['spherical'], config, z, ps_dim='Spherical', ps_kind=kind, savetxt=True)
    plot_and_save(resdict_rfi['flagged']['spherical'], config, z, ps_dim='Spherical', ps_kind=f'{kind}_flag', savetxt=True)
    #plot_and_save(spherical_ps_rfi, config, scale, ps_dim='Spherical', ps_kind='RFI', savetxt=False)

    #make_plot(spatial_ps_cal, ps2d_cal, ps2d_rfi, spherical_ps_cal, spherical_ps_rfi, kbins, output_name=f"./imagecubes/{config['global']['res_dir']}/ps_plot.png")

if __name__ == "__main__":
    main()