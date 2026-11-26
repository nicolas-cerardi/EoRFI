import jax
import numpy as np
import os 
from pathlib import Path
import shutil
import pickle
import argparse
import yaml

from tabsim.config import load_config, load_obs, get_telescope_definitions, deep_update
from analytical_satsky import load_constellation
from analytical_satsky.shell_obs import IntegralObsModel

from astropy.time import Time
import astropy.units as u

from make_configs import satcat_path

jax.config.update('jax_enable_x64', True)

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="YAML configuration file")
    args = parser.parse_args()

    with open(args.config) as f:
        yaml_config = yaml.safe_load(f)

    ##########
    # TABSIM # 
    ##########
    #use tabsim only to manage time coherently
    obs_config = load_config(args.config)
    tel_def = get_telescope_definitions(obs_config["telescope"]["name"])
    obs_config["telescope"] = deep_update(obs_config["telescope"], tel_def)
    print("start LHA", obs_config["observation"]["start_time_lha"])
    obs = load_obs(obs_config)
    t_mid = np.argmin(np.abs(obs.times_fine.compute()))

    #####################
    # Analytical Satsky # 
    #####################
    satcons_df = load_constellation(*yaml_config["satcat_sampling"]["constellations"])
    
    ndec, nra = yaml_config["satcat_sampling"]["ndec"], yaml_config["satcat_sampling"]["nra"]
    npoints = yaml_config["satcat_sampling"]["npoints"]
    Lfov = (yaml_config["satcat_sampling"]["Lfov"]*u.deg).to(u.rad)
    obs_init_mjd = Time(obs.times_mjd_fine.compute()[t_mid], format='mjd')
    obs_end_mjd = Time(obs.times_mjd_fine.compute()[-1], format='mjd')
    t_exp_mjd = (obs_end_mjd - obs_init_mjd).to(u.day).value
    print(f"Observation duration: {t_exp_mjd:.2f} days")
    dt = yaml_config["satcat_sampling"]["dt"] * u.s

    integral_obs_model = IntegralObsModel(obs, satcons_df, Lfov, t_exp_mjd, obs_init_mjd, ndec, nra, npoints, dt)
    satellite_catalogue = integral_obs_model.sample_satellites(seed=yaml_config["satcat_sampling"]["seed"])

    # The config is an OB template: its folder sets the sat_catalogues/ subfolder (make_configs.group_dir).
    catalogue_path = satcat_path(yaml_config, Path(args.config).parent)
    catalogue_path.parent.mkdir(parents=True, exist_ok=True)
    satellite_catalogue.to_csv(catalogue_path, index=False)
    print(f"Saved satellite catalogue to {catalogue_path}")

if __name__ == "__main__":
    main()