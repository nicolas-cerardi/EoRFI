import jax
import numpy as np
import os
import gc
from pathlib import Path
import shutil
import pickle
import argparse
import yaml

jax.config.update('jax_enable_x64', True)

from tabsim.config import load_config, load_obs, get_telescope_definitions, deep_update
from tabsim.config import mk_obs_name, mk_obs_dir, plot_diagnostics, save_data, save_inputs
from tabsim.write import add_to_ms

import astropy.units as u

from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm

import pandas as pd
import xarray as xr

from imaging import ZarrReaderOB, get_columns, column_tag, image_chunk
from utils import get_n_pix
from make_configs import imagecube_dir, satcat_path

print(jax.numpy.array([1,]).device)

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="YAML configuration file")
    args = parser.parse_args()

    with open(args.config) as f:
        yaml_config = yaml.safe_load(f)
    # Chunk configs sit in <template folder>/<ob>/: the template folder sets the imagecubes/ and
    # sat_catalogues/ subfolder (make_configs.group_dir).
    template_folder = Path(args.config).parent.parent

    obs_config = load_config(args.config)
    tel_def = get_telescope_definitions(obs_config["telescope"]["name"])
    obs_config["telescope"] = deep_update(obs_config["telescope"], tel_def)
    print("start LHA", obs_config["observation"]["start_time_lha"])
    obs = load_obs(obs_config)

    print("FoV [deg]", obs.fov)
    print("dish_d [m]", obs.dish_d.compute())
    print("Synthesized beam [deg]", obs.syn_bw, " / Synthesized beam [arcsec]", obs.syn_bw*3600)

    #only if [satcat_sampling][constellations] is not empty:
    if len(yaml_config["satcat_sampling"]["constellations"]) > 0:
        satellite_catalogue = pd.read_csv(satcat_path(yaml_config, template_folder))

        #Now deal with the spectral dimension
        n_freq = obs_config["observation"]["n_freq"]
        if yaml_config["global"]["input_spectra"] is not None:
            #load the pickle file with the input spectra
            with open(yaml_config["global"]["input_spectra"], 'rb') as f:
                input_spectra = pickle.load(f)
            f_out = input_spectra["f_out"]
            if not yaml_config["global"]["use_no_flux"]:
                #then use only the norads in 'norads_w_flux'
                norads = input_spectra["norads_w_flux"]
            else:
                norads = input_spectra["norads_no_flux"] + input_spectra["norads_w_flux"]
            #sample len(satellite_catalogue) norads from norads, with replacement
            rng = np.random.default_rng(yaml_config["satcat_sampling"]["seed"])
            norads_sampled = rng.choice(norads, size=len(satellite_catalogue), replace=True)

            df = f_out[1] - f_out[0]

            f_out_bins = np.floor(f_out / df + 1e-9).astype(np.int64)
            obs_bins = np.rint(obs.freqs.compute() / df).astype(np.int64)

            keep = np.isin(f_out_bins, obs_bins)

            spectra_sampled = [
                np.asarray(input_spectra["spectra"][norad])[keep]
                for norad in norads_sampled
            ]
            
            print("idx:", keep, "obs.freqs.compute():", obs.freqs.compute(), "f_out:", f_out)
            
            spectra_sampled = np.array(spectra_sampled)
            #extend to (len(satellite_catalogue), obs.times_fine.shape[0], n_freq)
            spectra_sampled = np.repeat(spectra_sampled[:, None, :], obs.times_fine.shape[0], axis=1)
            #load distances from input_spectra
            distances = [input_spectra["distances"][norad] for norad in norads_sampled]
            #put to shape (len(satellite_catalogue), 1, 1)
            distances = np.array(distances)[:, None, None]*1e3 #convert from km to m
            #convert from Jy to W/m^2/Hz by dividing by 4*pi*distances^2
            Pv = spectra_sampled * (4 * np.pi * distances**2) * 1e-26
            print("Pv shape:", Pv.shape, "expected shape:", (len(satellite_catalogue), obs.times_fine.shape[0], n_freq))
        else:
            #provide a flat 1Jy spectrum for all satellites.
            #roughly take distances as the orbit altitude
            distances = u.Quantity(satellite_catalogue['h'].to_numpy(), u.km).to(u.m).value[:, None, None]
            Pv = np.ones((len(satellite_catalogue), obs.times_fine.shape[0], n_freq)) * (4 * np.pi * distances**2) * 1e-26
            #Pv *= (np.sin(np.linspace(0, 2*np.pi, n_freq))*0.2+1)[None, None, :]
        #print(f"f_out: {f_out.shape}, {f_out}")

        Omega_N = u.Quantity(satellite_catalogue['long_asc_node'].to_numpy(), u.deg)
        periapsis_N = u.Quantity(satellite_catalogue['periapsis'].to_numpy(), u.deg)
        i = u.Quantity(satellite_catalogue['i'].to_numpy(), u.deg)
        hsat = u.Quantity(satellite_catalogue['h'].to_numpy(), u.km)

        obs.addSatelliteRFI(
            Pv=Pv,
            elevation=hsat.to(u.m).value,
            inclination=i.to(u.deg).value,
            lon_asc_node=Omega_N.to(u.deg).value,
            periapsis=periapsis_N.to(u.deg).value,
        )
    obs_name = mk_obs_name(
        obs_config["output"]["prefix"], obs, obs_config["output"]["suffix"]
    )
    save_path, zarr_path, ms_path = mk_obs_dir(
        obs_config["output"]["path"], obs_name, obs_config["output"]["overwrite"]
    )

    input_path = os.path.join(save_path, "input_data")

    os.makedirs(input_path, exist_ok=True)
    save_inputs(obs, obs_config, input_path)

    print()
    print(f"Writing data to : {save_path}")

    plot_cond = np.array(
        [
            obs_config["diagnostics"]["rfi_seps"],
            obs_config["diagnostics"]["src_alt"],
            obs_config["diagnostics"]["uv_cov"],
        ]
    )
    if np.any(plot_cond):
        plot_diagnostics(obs, obs_config, save_path)
    else:
        print("\nNo diagnostic plots.")

    save_data(obs, obs_config, zarr_path, ms_path)

    if obs_config["output"]["accumulate_ms"] is not None:
        xds = xr.open_zarr(zarr_path)
        add_to_ms(xds, obs_config["output"]["accumulate_ms"])
    
    if False: #len(yaml_config["satcat_sampling"]["constellations"]) > 0:
        # Save selected Zarr arrays, so they survive the deletion of the Zarr store
        downsample_factor = 8

        xds = xr.open_zarr(zarr_path)
        time_mjd_fine_ds = xds.time_mjd_fine[::downsample_factor].compute().values
        rfi_sat_xyz_ds = xds.rfi_sat_xyz[:,::downsample_factor, :].compute().values
        rfi_sat_ang_sep_ds = xds.rfi_sat_ang_sep[:,::downsample_factor].compute().values

        satellite_positions_path = Path(save_path) / "rfi_satellite_positions.npz"

        np.savez_compressed(
            satellite_positions_path,
            time_mjd_fine=time_mjd_fine_ds,
            rfi_sat_xyz=rfi_sat_xyz_ds,
            rfi_sat_ang_sep=rfi_sat_ang_sep_ds,
            downsample_factor=downsample_factor,
        )

        print(f"Saved downsampled satellite positions to: {satellite_positions_path}")
        print("rfi_sat_xyz shape:", rfi_sat_xyz_ds.shape)
        xds.close()

    keep_zarr = yaml_config["global"]["keep_zarr"]
    within_sim = yaml_config.get("imaging_params", {}).get("within_sim", False)
    if not within_sim and not keep_zarr:
        print("WARNING: within_sim and keep_zarr are both false: the zarr is deleted and this chunk is not imaged.")

    if within_sim:
        # Image the zarr just written, in this process. Free tabsim's GPU buffers first.
        freqs = obs.freqs.compute()
        del obs
        gc.collect()

        imaging_params = yaml_config["imaging_params"]
        reader = ZarrReaderOB(
            u_max_lambda=imaging_params["u_max"],
            columns=get_columns(yaml_config),
            baseline_step=imaging_params["baseline_step"],
            pol_idx=0,
        )
        int_time = float(yaml_config["observation"]["int_time"])
        rms = image_chunk(
            file_path=str(zarr_path)[:-len("zarr")],
            reader=reader,
            freqs=freqs,
            n_pix=get_n_pix(yaml_config),
            dx=np.deg2rad(imaging_params["dx_arcsec"] / 3600),
            output_dir=imagecube_dir(yaml_config, template_folder),
            int_time=int_time,
            total_time=float(yaml_config["observation"]["n_time"]) * int_time,
        )
        for column, values in rms.items():
            print(f"RMS {column_tag(column)} per channel [Jy/beam]:", values)

    # delete the zarr file if the config says so
    if not keep_zarr:
        if os.path.exists(zarr_path):
            print(f"Removing {zarr_path}")
            shutil.rmtree(zarr_path)
        else:
            print(f"Zarr path {zarr_path} does not exist, skipping deletion.")

    # Last step: marker read by tabsim_array.sh (skip) and make_imagecube.py (zarr path).
    Path(args.config).with_suffix(".done").write_text(f"{zarr_path}\n")

if __name__ == "__main__":
    main()