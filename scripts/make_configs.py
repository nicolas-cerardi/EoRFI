#!/usr/bin/env python3
"""
Split observing-block (OB) config templates into frequency-chunk configs,
and write task lists for the satcat and tabsim array jobs.

Two modes, chosen by the argument filename:

* Templates: one or more <dir>/<name>_template.yaml. Each gives N chunk configs in
  <dir>/<name>/<name>_<freq>.yaml.
* Master: a single configs/<master>.yaml (not ending in _template.yaml) holding
  ps_params.combine_OB. OB i (1-based position in combine_OB, name = entry without
  _template.yaml) gets the template configs/<master>/<name>_template.yaml: a copy of the
  master with
      global.res_dir              = name
      output.path                 = parent folder of the master's output.path / name
      satcat_sampling.seed        = master seed * i
      observation.random_seed     = master seed * i
      observation.start_time_lha  = global.start_times_lha[(i-1) % len], or 0.0 if absent
  and without ps_params.combine_OB and global.start_times_lha. Its chunk configs go to
  configs/<master>/<name>/. The master itself stays the PS config of the whole run.
  The generated templates lose the master's comments: edit the master, not them.

N = total_bandwidth / (chan_width * n_freq). Chunk k starts at
start_freq + k * chan_width * n_freq and gets observation.random_seed = template seed + k.
These seeds must be unique across all chunks written to the same task file.

Outputs, paths relative to the project root, one per line:
  --tasks file            every chunk config (tabsim_array.sh)
  <tasks>_templates.txt   every OB template (satcat_array.sh)
Do not edit them once their array job is submitted.

Run from the project root:
    python scripts/make_configs.py configs/A_template.yaml [configs/B_template.yaml ...] \
        --tasks tasks/<run_name>.txt [--overwrite]
    python scripts/make_configs.py configs/<master>.yaml --tasks tasks/<run_name>.txt [--overwrite]
"""

import argparse
import copy
from decimal import Decimal
from pathlib import Path
import re
import sys

import yaml


CONFIGS_DIR = Path("configs")
TEMPLATE_SUFFIX = "_template.yaml"


class TabsimLoader(yaml.SafeLoader):
    """SafeLoader that reads '157e6' as a float, as tabsim's own loader does (tabsim/config.py)."""


TabsimLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"""^(?:
     [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\.[0-9_]+(?:[eE][-+][0-9]+)?
    |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$""",
        re.X,
    ),
    list("-+0123456789."),
)


def ob_template_path(config_path, ob) -> Path:
    """
    Path of the OB template named `ob` in the combine_OB list of the config at `config_path`:
    configs/<config name>/<ob> if it exists (master layout), else configs/<ob> (flat layout).
    """
    if config_path is not None:
        nested = Path(config_path).with_suffix("") / ob
        if nested.is_file():
            return nested
    return CONFIGS_DIR / ob


# imagecubes/ and sat_catalogues/ mirror configs/: an OB whose template is configs/<group>/<ob>_template.yaml
# (master layout, group = master name) gets imagecubes/<group>/<res_dir>/ and
# sat_catalogues/<group>/<res_dir>_<seed>.csv; a template directly in configs/ keeps the flat paths.
# The template folder is the parent of a template, and the grandparent of a chunk config.

def group_dir(template_folder) -> Path:
    """Folder of an OB template relative to configs/ (Path('.') for a template directly in configs/)."""
    return Path(template_folder).resolve().relative_to(CONFIGS_DIR.resolve())


def imagecube_dir(config, template_folder) -> Path:
    """Folder of an OB's per-channel FITS: imagecubes/<group>/<res_dir>."""
    return Path("imagecubes") / group_dir(template_folder) / config["global"]["res_dir"]


def satcat_path(config, template_folder) -> Path:
    """Satellite catalogue of an OB: sat_catalogues/<group>/<res_dir>_<satcat seed>.csv."""
    name = f"{config['global']['res_dir']}_{config['satcat_sampling']['seed']}.csv"
    return Path("sat_catalogues") / group_dir(template_folder) / name


def plan_master(master_path: Path) -> list:
    """
    Build the OB templates of a master config, without writing anything.
    Returns a list of (template path, yaml text), in combine_OB order.
    """
    master = yaml.load(master_path.read_text(encoding="utf-8"), Loader=TabsimLoader)
    obs_list = master["ps_params"]["combine_OB"]
    lhas = master["global"].get("start_times_lha", [0.0])
    satcat_seed = int(master["satcat_sampling"]["seed"])
    noise_seed = int(master["observation"]["random_seed"])
    output_root = Path(str(master["output"]["path"])).parent
    master_dir = master_path.with_suffix("")
    header = f"# Generated from {master_path} by scripts/make_configs.py. Edit the master, not this file.\n"
    if master["global"]["res_dir"] != master_dir.name:
        # The OBs' images go to imagecubes/<master file name>/, the master's own plot to imagecubes/<res_dir>/.
        print(f"WARNING: {master_path}: res_dir '{master['global']['res_dir']}' differs from the file name "
              f"'{master_dir.name}': the master's plot and its OBs' images will be in different imagecubes/ folders.")

    templates = []
    for i, ob in enumerate(obs_list, start=1):
        if not ob.endswith(TEMPLATE_SUFFIX):
            raise ValueError(f"combine_OB entry '{ob}' must end with '{TEMPLATE_SUFFIX}'.")
        name = ob[: -len(TEMPLATE_SUFFIX)]
        config = copy.deepcopy(master)
        config["global"]["res_dir"] = name
        config["global"].pop("start_times_lha", None)
        config["output"]["path"] = str(output_root / name)
        config["satcat_sampling"]["seed"] = satcat_seed * i
        config["observation"]["random_seed"] = noise_seed * i
        config["observation"]["start_time_lha"] = float(lhas[(i - 1) % len(lhas)])
        del config["ps_params"]["combine_OB"]
        text = header + yaml.safe_dump(config, sort_keys=False, default_flow_style=False)
        templates.append((master_dir / ob, text))
    return templates


def format_frequency(freq_mhz: Decimal) -> str:
    """
    Convert a frequency in MHz to the desired filename/YAML notation.

    Examples
    --------
    Decimal("157.0") -> "157e6"
    Decimal("157.2") -> "157.2e6"
    Decimal("164.8") -> "164.8e6"
    """
    if freq_mhz == freq_mhz.to_integral_value():
        return f"{int(freq_mhz)}e6"

    return f"{freq_mhz.normalize()}e6"


def update_yaml_template(
    template_text: str,
    start_freq: str,
    random_seed: int,
) -> str:
    """
    Update observation.start_freq and observation.random_seed.

    Other random_seed entries, such as those under ast_sources or gains,
    are left unchanged.
    """
    lines = template_text.splitlines(keepends=True)

    in_observation = False
    found_start_freq = False
    found_random_seed = False

    updated_lines = []

    for line in lines:
        # Detect top-level YAML sections.
        top_level_match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(?:#.*)?$", line.strip("\n"))

        if top_level_match and not line.startswith((" ", "\t")):
            section_name = top_level_match.group(1)
            in_observation = section_name == "observation"

        if in_observation:
            start_freq_match = re.match(
                r"^(\s*start_freq\s*:\s*)([^#\n]+)(.*)$",
                line,
            )

            if start_freq_match:
                newline = "\n" if line.endswith("\n") else ""
                suffix = start_freq_match.group(3).rstrip("\n")

                line = (
                    f"{start_freq_match.group(1)}"
                    f"{start_freq}"
                    f"{suffix}"
                    f"{newline}"
                )
                found_start_freq = True

            random_seed_match = re.match(
                r"^(\s*random_seed\s*:\s*)([^#\n]+)(.*)$",
                line,
            )

            if random_seed_match:
                newline = "\n" if line.endswith("\n") else ""
                suffix = random_seed_match.group(3).rstrip("\n")

                line = (
                    f"{random_seed_match.group(1)}"
                    f"{random_seed}"
                    f"{suffix}"
                    f"{newline}"
                )
                found_random_seed = True

        updated_lines.append(line)

    if not found_start_freq:
        raise ValueError(
            "Could not find 'observation.start_freq' in the YAML template."
        )

    if not found_random_seed:
        raise ValueError(
            "Could not find 'observation.random_seed' in the YAML template."
        )

    return "".join(updated_lines)


def as_decimal(value) -> Decimal:
    """YAML gives '157e6' as a string and 1.0e5 as a float: read both exactly."""
    return Decimal(str(value).strip())


def plan_template(template_path: Path, template_text: str = None) -> dict:
    """
    Compute the chunk configs of one template, without writing anything. The template is
    read from template_path unless its text is given (master mode, not written yet).
    Returns the template name, res_dir, n_freq and a list of
    (output path, start_freq string, seed, yaml content) per chunk.
    """
    if not template_path.name.endswith(TEMPLATE_SUFFIX):
        raise ValueError(f"{template_path}: template filename must end with '{TEMPLATE_SUFFIX}'.")

    name = template_path.name[: -len(TEMPLATE_SUFFIX)]
    if template_text is None:
        template_text = template_path.read_text(encoding="utf-8")
    config = yaml.load(template_text, Loader=TabsimLoader)

    obs = config["observation"]
    start_freq_hz = as_decimal(obs["start_freq"])
    chan_width_hz = as_decimal(obs["chan_width"])
    n_freq = int(obs["n_freq"])
    total_bandwidth_hz = as_decimal(config["global"]["total_bandwidth"])
    base_seed = int(obs["random_seed"])

    if total_bandwidth_hz < chan_width_hz:
        raise ValueError(
            f"{template_path}: total_bandwidth ({total_bandwidth_hz}) is smaller than "
            f"chan_width ({chan_width_hz}). Both must be in Hz."
        )

    chunk_width_hz = chan_width_hz * n_freq
    n_chunks = total_bandwidth_hz / chunk_width_hz
    if n_chunks != n_chunks.to_integral_value():
        raise ValueError(
            f"{template_path}: total_bandwidth ({total_bandwidth_hz}) is not a multiple of "
            f"chan_width * n_freq ({chunk_width_hz})."
        )
    n_chunks = int(n_chunks)

    output_dir = template_path.parent / name
    chunks = []
    for index in range(n_chunks):
        freq_string = format_frequency((start_freq_hz + index * chunk_width_hz) / Decimal(10**6))
        seed = base_seed + index
        content = update_yaml_template(template_text, start_freq=freq_string, random_seed=seed)
        chunks.append((output_dir / f"{name}_{freq_string}.yaml", freq_string, seed, content))

    return {
        "template": template_path,
        "template_text": template_text,
        "name": name,
        "res_dir": config["global"]["res_dir"],
        "output_path": config["output"]["path"],
        "n_freq": n_freq,
        "output_dir": output_dir,
        "chunks": chunks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split OB config templates (or a master config) into frequency-chunk configs and write task lists."
    )
    parser.add_argument(
        "templates", nargs="+", type=Path,
        help="OB templates (<dir>/<name>_template.yaml), or one master config (configs/<master>.yaml)",
    )
    parser.add_argument("--tasks", required=True, type=Path, help="task file to write (e.g. tasks/<run_name>.txt)")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing existing OB templates, chunk configs and task files",
    )
    args = parser.parse_args()

    if not CONFIGS_DIR.is_dir():
        sys.exit(f"ERROR: no '{CONFIGS_DIR}' folder here. Run from the project root.")

    # -----------------------------------------------------------------
    # Plan everything first: nothing is written unless all checks pass.
    # -----------------------------------------------------------------
    errors = []
    master_mode = not args.templates[0].name.endswith(TEMPLATE_SUFFIX)
    if master_mode:
        if len(args.templates) > 1:
            sys.exit(f"ERROR: a master config ({args.templates[0]}) must be the only argument.")
        if not args.templates[0].is_file():
            sys.exit(f"ERROR: master config not found: {args.templates[0]}")
        try:
            sources = plan_master(args.templates[0])
        except (ValueError, KeyError) as error:
            sys.exit(f"ERROR: {args.templates[0]}: {error}")
        for template_path, _ in sources:
            if template_path.exists() and not args.overwrite:
                errors.append(f"OB template {template_path} already exists (use --overwrite to replace it).")
    else:
        sources = []
        for template_path in args.templates:
            if template_path.is_file():
                sources.append((template_path, None))
            else:
                errors.append(f"template not found: {template_path}")

    plans = []
    for template_path, template_text in sources:
        try:
            plans.append(plan_template(template_path, template_text))
        except (ValueError, KeyError) as error:
            errors.append(f"{template_path}: {error}")

    if errors:
        sys.exit("ERROR:\n  " + "\n  ".join(errors))

    templates_list = args.tasks.with_name(args.tasks.stem + "_templates.txt")

    # Each OB must stay self-contained: one config folder and one res_dir per template.
    for key in ("name", "res_dir"):
        values = [plan[key] for plan in plans]
        for value in sorted(set(values)):
            if values.count(value) > 1:
                errors.append(f"several templates share {key} '{value}'.")

    for task_file in (args.tasks, templates_list):
        if task_file.exists() and not args.overwrite:
            errors.append(f"task file {task_file} already exists (use --overwrite to replace it).")

    for plan in plans:
        if plan["output_dir"].is_dir() and any(plan["output_dir"].glob("*.yaml")) and not args.overwrite:
            errors.append(
                f"{plan['output_dir']} already contains configs (use --overwrite to replace them)."
            )

    # observation.random_seed must be unique across all chunks of this task file.
    taken = {}
    for plan in plans:
        for path, _, seed, _ in plan["chunks"]:
            if seed in taken:
                errors.append(f"seed {seed} of {path} is already used by {taken[seed]}.")
            else:
                taken[seed] = path

    if errors:
        sys.exit("ERROR:\n  " + "\n  ".join(errors))

    # Non-blocking checks.
    for plan in plans:
        if plan["name"] != plan["res_dir"]:
            print(f"WARNING: {plan['template']}: res_dir '{plan['res_dir']}' differs from template name '{plan['name']}'.")
        if Path(str(plan["output_path"])).name != plan["res_dir"]:
            print(f"WARNING: {plan['template']}: output.path '{plan['output_path']}' does not end with res_dir '{plan['res_dir']}'.")
        if plan["output_dir"].is_dir():
            regenerated = {path.name for path, _, _, _ in plan["chunks"]}
            stale = [path for path in sorted(plan["output_dir"].glob("*.yaml")) if path.name not in regenerated]
            if stale:
                print(
                    f"WARNING: {plan['output_dir']} keeps {len(stale)} older configs that are not regenerated "
                    f"(e.g. {stale[0].name}); they are not in the task file."
                )

    n_freqs = sorted({plan["n_freq"] for plan in plans})
    if len(n_freqs) > 1:
        print(f"WARNING: templates use different n_freq values: {n_freqs}.")

    # -----------------------------------------------------------------
    # Write configs and the task file.
    # -----------------------------------------------------------------
    task_lines = []
    for plan in plans:
        if master_mode:
            plan["template"].parent.mkdir(parents=True, exist_ok=True)
            plan["template"].write_text(plan["template_text"], encoding="utf-8")
        plan["output_dir"].mkdir(parents=True, exist_ok=True)
        for path, _, _, content in plan["chunks"]:
            path.write_text(content, encoding="utf-8")
            task_lines.append(str(path))

        chunks = plan["chunks"]
        print(
            f"{plan['name']}: {len(chunks)} chunks of {plan['n_freq']} channel(s), "
            f"start_freq {chunks[0][1]} to {chunks[-1][1]}, "
            f"seeds {chunks[0][2]} to {chunks[-1][2]} -> {plan['output_dir']}/"
        )

    args.tasks.parent.mkdir(parents=True, exist_ok=True)
    args.tasks.write_text("\n".join(task_lines) + "\n", encoding="utf-8")
    templates_list.write_text("\n".join(str(plan["template"]) for plan in plans) + "\n", encoding="utf-8")
    print(f"\nWrote {len(task_lines)} chunk configs to task file {args.tasks}")
    print(f"Wrote {len(plans)} OB templates to task file {templates_list}")


if __name__ == "__main__":
    main()
