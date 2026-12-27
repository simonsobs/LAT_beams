import os
import sys
from functools import partial
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from sotodlib.core import AxisManager

from fit_stacked_map import (
    get_jobdict,
    get_jobit,
    get_jobstr,
    get_tags,
)
from lat_beams.plotting import auto_relplot
from lat_beams.utils import (
    get_args_cfg,
    init_log,
    setup_cfg,
    setup_jobs,
    setup_paths,
)


def plot_daynight_profiles(
    jobs,
    data_dir,
    split,
    output_dir,
    cfg,
    test_append="",
):
    components = split.split("+")
    if "daynight" not in components:
        print(f"Skipping {split!r}: no daynight component")
        return

    rows = {
        "r": [],
        "profile": [],
        "error": [],
        "dataset": [],
        "daynight": [],
        "det_split": [],
        "epoch": [],
    }
    window_rows = {
        "ell": [],
        "bl": [],
        "bl_error": [],
        "dataset": [],
        "daynight": [],
        "det_split": [],
        "epoch": [],
    }
    for component in components:
        rows[component] = []
        window_rows[component] = []

    for job in jobs:
        tags = job.tags
        if tags["split"] != split:
            continue

        split_str = tags["split_str"]
        values = split_str.split("+")
        if len(values) != len(components):
            print(f"Skipping {split_str!r}: component counts differ")
            continue

        component_values = dict(zip(components, values))
        daynight_value = component_values["daynight"]
        if daynight_value not in ("day", "night"):
            continue

        det_split = tags["det_split"]
        epoch_start = tags["epoch_start"]
        epoch_end = tags["epoch_end"]
        epoch = f"{epoch_start}_{epoch_end}"

        prof_dir = os.path.join(
            data_dir, f"stack_profiles{test_append}", split, split_str
        )
        stem = f"{split_str}_{det_split}_{epoch_start}_{epoch_end}"
        data_path = os.path.join(prof_dir, f"profile_{stem}.txt")
        h5_path = os.path.join(prof_dir, f"beam_profiles_{stem}.h5")

        if not os.path.isfile(data_path) or not os.path.isfile(h5_path):
            print(f"Skipping {stem}: profile or HDF5 file is missing")
            continue

        try:
            data_profile = np.atleast_2d(np.loadtxt(data_path))
            if data_profile.shape[1] < 3:
                print(f"Skipping {data_path}: expected at least 3 columns")
                continue

            data_r = np.asarray(data_profile[:, 0], dtype=float)
            data_y = np.asarray(data_profile[:, 1], dtype=float)
            data_err = 0 * np.abs(np.asarray(data_profile[:, 2], dtype=float))

            prof_full = AxisManager.load(h5_path)
            data_prof = prof_full.data_prof_cov
            prof = (
                prof_full.empir_prof_cov
                if getattr(cfg, "plot_empir", False) and "empir_prof_cov" in prof_full
                else prof_full.prof_cov
            )

            model_r = np.asarray(prof.r, dtype=float)
            model_y = np.asarray(prof.profile, dtype=float)
            model_err = np.abs(np.asarray(prof.profile_sigma, dtype=float))

            ell = np.asarray(prof.ell, dtype=float)
            data_bl = np.asarray(data_prof.bl, dtype=float)
            model_bl = np.asarray(prof.bl, dtype=float)
            model_bl_err = np.abs(np.asarray(prof.bl_sigma, dtype=float))
        except Exception as exc:
            print(f"Skipping {stem}: could not load profile/window data: {exc}")
            continue

        fscale_fac = 1.0
        if cfg.apply_fscale and "band" in component_values:
            band = component_values["band"]
            try:
                fscale_fac = 90.0 / float(band[1:])
            except (TypeError, ValueError, ZeroDivisionError):
                print(f"Could not determine frequency scale from band {band!r}")

        band_mask_size = np.deg2rad(fscale_fac * cfg.mask_size)
        max_r = 3600.0 * np.rad2deg(band_mask_size)

        for radius, profile, error, dataset in (
            (data_r, data_y, data_err, "data"),
            (model_r, model_y, model_err, "model"),
        ):
            valid = (
                np.isfinite(radius)
                * np.isfinite(profile)
                * np.isfinite(error)
                * (radius < max_r)
            )
            n = np.count_nonzero(valid)
            if not n:
                continue

            rows["r"].extend(radius[valid])
            rows["profile"].extend(profile[valid])
            rows["error"].extend(error[valid])
            rows["dataset"].extend([dataset] * n)
            rows["det_split"].extend([det_split] * n)
            rows["epoch"].extend([epoch] * n)
            for component in components:
                rows[component].extend([component_values[component]] * n)

        for window, window_error, dataset in (
            (data_bl, np.zeros_like(data_bl), "data"),
            (model_bl, model_bl_err, "model"),
        ):
            if len(window) != len(ell) or len(window_error) != len(ell):
                print(
                    f"Skipping {stem} {dataset} window: "
                    f"ell/bl/error lengths differ "
                    f"({len(ell)}/{len(window)}/{len(window_error)})"
                )
                continue

            valid = (
                np.isfinite(ell)
                * np.isfinite(window)
                * np.isfinite(window_error)
                * (window > 0.01 * np.max(window))
            )
            n = np.count_nonzero(valid)
            if not n:
                continue

            window_rows["ell"].extend(ell[valid])
            window_rows["bl"].extend(window[valid])
            window_rows["bl_error"].extend(window_error[valid])
            window_rows["dataset"].extend([dataset] * n)
            window_rows["det_split"].extend([det_split] * n)
            window_rows["epoch"].extend([epoch] * n)
            for component in components:
                window_rows[component].extend([component_values[component]] * n)

    if not rows["r"]:
        print(f"No day/night profiles found for split={split!r}")
        return

    os.makedirs(output_dir, exist_ok=True)

    row = "tube_slot" if "tube_slot" in components else None
    col = "band" if "band" in components else None
    combine = (
        [("tube_slot", "band")]
        if "tube_slot" in components and "band" in components
        else None
    )

    all_rows = {key: np.asarray(value) for key, value in rows.items()}
    all_window_rows = {key: np.asarray(value) for key, value in window_rows.items()}

    def plot_faceted(data, x, y, errorbar, ylabel, title, filename, log_y=False):
        grid = auto_relplot(
            data,
            x=x,
            y=y,
            errorbar=errorbar,
            kind="line",
            estimator=None,
            hue="daynight" if "daynight" in data else "dataset",
            style="dataset" if "daynight" in data else None,
            row=row,
            col=col,
            combine=combine,
            facet_kws={"sharex": False, "sharey": False},
        )
        if log_y:
            for ax in grid.axes.flat:
                ax.set_yscale("log")
        grid.set_axis_labels(x, ylabel)
        grid.figure.suptitle(title, wrap=True, y=1.02)
        grid.figure.savefig(os.path.join(output_dir, filename), bbox_inches="tight")
        plt.close(grid.figure)

    det_splits = sorted(set(all_rows["det_split"]))
    for det_split in det_splits:
        profile_mask = all_rows["det_split"] == det_split
        profile_data = {
            key: value[profile_mask]
            for key, value in all_rows.items()
            if key != "det_split"
        }
        plot_faceted(
            profile_data,
            x="r",
            y="profile",
            errorbar="error",
            ylabel="Beam Profile",
            title=f"Day and Night Beam Profiles: {split} ({det_split})",
            filename=f"profile_{split}_{det_split}.png",
            log_y=True,
        )
        pair_keys = [key for key in components if key != "daynight"] + [
            "epoch",
            "dataset",
        ]
        lookup = {}
        for i, daynight in enumerate(det_rows["daynight"]):
            if daynight not in ("day", "night"):
                continue
            key = tuple(
                (
                    det_rows[k][i].item()
                    if hasattr(det_rows[k][i], "item")
                    else det_rows[k][i]
                )
                for k in pair_keys
            )
            lookup.setdefault(key, {}).setdefault(daynight, []).append(i)

        derived = {
            "r": [],
            "profile": [],
            "error": [],
            "quantity": [],
            "dataset": [],
            "det_split": [],
            "epoch": [],
        }
        for component in components:
            if component != "daynight":
                derived[component] = []
        for key, pair in lookup.items():
            if "day" not in pair or "night" not in pair:
                continue

            def sorted_profile(indices):
                indices = np.asarray(indices, dtype=int)
                order = np.argsort(det_rows["r"][indices])
                indices = indices[order]

                r = np.asarray(det_rows["r"][indices], dtype=float)
                y = np.asarray(det_rows["profile"][indices], dtype=float)
                err = np.asarray(det_rows["error"][indices], dtype=float)

                unique_r, inverse = np.unique(r, return_inverse=True)
                if len(unique_r) != len(r):
                    y_sum = np.bincount(inverse, weights=y)
                    err2_sum = np.bincount(inverse, weights=err**2)
                    counts = np.bincount(inverse)
                    y = y_sum / counts
                    err = np.sqrt(err2_sum) / counts
                    r = unique_r

                return r, y, err, indices

            r_day, y_day, err_day, day_indices = sorted_profile(pair["day"])
            r_night, y_night, err_night, night_indices = sorted_profile(pair["night"])

            if len(r_day) < 2 or len(r_night) < 2:
                continue

            common = (r_day >= r_night[0]) & (r_day <= r_night[-1])
            if not np.any(common):
                continue

            r_common = r_day[common]
            y_day_common = y_day[common]
            err_day_common = err_day[common]

            y_night_interp = np.interp(r_common, r_night, y_night)
            err_night_interp = np.interp(r_common, r_night, err_night)

            difference = y_day_common - y_night_interp
            difference_err = np.hypot(err_day_common, err_night_interp)

            day_i = day_indices[0]

            for j, radius in enumerate(r_common):
                derived_values = [("difference", difference[j], difference_err[j])]
                if (
                    np.isfinite(y_day_common[j])
                    and np.isfinite(y_night_interp[j])
                    and y_day_common[j] > 0
                    and y_night_interp[j] > 0
                ):
                    ratio = y_day_common[j] / y_night_interp[j]
                    ratio_err = abs(ratio) * np.hypot(
                        err_day_common[j] / y_day_common[j],
                        err_night_interp[j] / y_night_interp[j],
                    )
                    derived_values.append(("ratio", ratio, ratio_err))

                for quantity, value, error in derived_values:
                    if not (np.isfinite(value) and np.isfinite(error)):
                        continue

                    derived["r"].append(radius)
                    derived["profile"].append(value)
                    derived["error"].append(error)
                    derived["quantity"].append(quantity)
                    derived["dataset"].append(det_rows["dataset"][day_i])
                    derived["det_split"].append(det_split)
                    derived["epoch"].append(det_rows["epoch"][day_i])

                    for component in components:
                        if component != "daynight":
                            derived[component].append(det_rows[component][day_i])

            if not derived["r"]:
                print(
                    f"No matched day/night pairs for split={split!r}, det_split={det_split!r}"
                )
                continue

        derived = {key: np.asarray(value) for key, value in derived.items()}
        for quantity in ("difference", "ratio"):
            quantity_mask = derived["quantity"] == quantity
            if not np.any(quantity_mask):
                continue

            plot_data = {
                key: value[quantity_mask]
                for key, value in derived.items()
                if key != "quantity"
            }
            plot_faceted(
                plot_data,
                x="r",
                y="profile",
                errorbar="bl_error",
                ylabel=(
                    r"$profile^{day}-profile^{night}$"
                    if quantity == "difference"
                    else r"$profile^{day}/profile^{night}$"
                ),
                title=(
                    f"Day − Night Profile Difference: " f"{split} ({det_split})"
                    if quantity == "difference"
                    else f"Day / Night Profile Ratio: " f"{split} ({det_split})"
                ),
                filename=f"profile_{quantity}_{split}_{det_split}.png",
            )

        if not len(all_window_rows["ell"]):
            continue

        window_mask = all_window_rows["det_split"] == det_split
        if not np.any(window_mask):
            continue

        window_data = {
            key: value[window_mask]
            for key, value in all_window_rows.items()
            if key != "det_split"
        }
        plot_faceted(
            window_data,
            x="ell",
            y="bl",
            errorbar="bl_error",
            ylabel=r"$B_\ell$",
            title=f"Day and Night Window Functions: {split} ({det_split})",
            filename=f"window_{split}_{det_split}.png",
            log_y=False,
        )

        window_lookup = {}
        pair_keys = [
            component for component in components if component != "daynight"
        ] + ["epoch", "dataset"]
        for i in np.where(window_mask)[0]:
            daynight_value = all_window_rows["daynight"][i]
            if daynight_value not in ("day", "night"):
                continue

            key = tuple(
                (
                    all_window_rows[k][i].item()
                    if hasattr(all_window_rows[k][i], "item")
                    else all_window_rows[k][i]
                )
                for k in pair_keys
            )
            window_lookup.setdefault(key, {}).setdefault(daynight_value, []).append(i)

        derived = {
            "ell": [],
            "bl": [],
            "bl_error": [],
            "quantity": [],
            "dataset": [],
        }
        for component in components:
            if component != "daynight":
                derived[component] = []

        for pair in window_lookup.values():
            if "day" not in pair or "night" not in pair:
                continue

            def sorted_window(indices):
                indices = np.asarray(indices, dtype=int)
                order = np.argsort(all_window_rows["ell"][indices])
                indices = indices[order]

                x = np.asarray(all_window_rows["ell"][indices], dtype=float)
                y = np.asarray(all_window_rows["bl"][indices], dtype=float)
                e = np.asarray(all_window_rows["bl_error"][indices], dtype=float)

                unique_x, inverse = np.unique(x, return_inverse=True)
                if len(unique_x) != len(x):
                    counts = np.bincount(inverse)
                    y = np.bincount(inverse, weights=y) / counts
                    e = np.sqrt(np.bincount(inverse, weights=e**2)) / counts
                    x = unique_x

                return x, y, e, indices

            ell_day, bl_day, err_day, day_indices = sorted_window(pair["day"])
            ell_night, bl_night, err_night, _ = sorted_window(pair["night"])

            if len(ell_day) < 2 or len(ell_night) < 2:
                continue

            common = (ell_day >= ell_night[0]) & (ell_day <= ell_night[-1])
            if not np.any(common):
                continue

            ell_common = ell_day[common]
            day_values = bl_day[common]
            day_errors = err_day[common]
            night_values = np.interp(ell_common, ell_night, bl_night)
            night_errors = np.interp(ell_common, ell_night, err_night)

            difference = day_values - night_values
            difference_error = np.hypot(day_errors, night_errors)
            day_i = day_indices[0]

            for j, ell_value in enumerate(ell_common):
                quantities = [
                    ("difference", difference[j], difference_error[j]),
                ]

                if (
                    np.isfinite(day_values[j])
                    and np.isfinite(night_values[j])
                    and day_values[j] > 0
                    and night_values[j] > 0
                ):
                    ratio = day_values[j] / night_values[j]
                    ratio_error = abs(ratio) * np.hypot(
                        day_errors[j] / day_values[j],
                        night_errors[j] / night_values[j],
                    )
                    quantities.append(("ratio", ratio, ratio_error))

                for quantity, value, error in quantities:
                    if not (np.isfinite(value) and np.isfinite(error)):
                        continue

                    derived["ell"].append(ell_value)
                    derived["bl"].append(value)
                    derived["bl_error"].append(error)
                    derived["quantity"].append(quantity)
                    derived["dataset"].append(all_window_rows["dataset"][day_i])
                    for component in components:
                        if component != "daynight":
                            derived[component].append(all_window_rows[component][day_i])

        if not derived["ell"]:
            print(f"No matched day/night window functions for {det_split}")
            continue

        derived = {key: np.asarray(value) for key, value in derived.items()}

        for quantity in ("difference", "ratio"):
            quantity_mask = derived["quantity"] == quantity
            if not np.any(quantity_mask):
                continue

            plot_data = {
                key: value[quantity_mask]
                for key, value in derived.items()
                if key != "quantity"
            }
            plot_faceted(
                plot_data,
                x="ell",
                y="bl",
                errorbar="bl_error",
                ylabel=(
                    r"$B_\ell^{day}-B_\ell^{night}$"
                    if quantity == "difference"
                    else r"$B_\ell^{day}/B_\ell^{night}$"
                ),
                title=(
                    f"Day − Night Window-Function Difference: " f"{split} ({det_split})"
                    if quantity == "difference"
                    else f"Day / Night Window-Function Ratio: " f"{split} ({det_split})"
                ),
                filename=f"window_{quantity}_{split}_{det_split}.png",
            )


def main():
    logger = init_log()

    args, cfg_dict = get_args_cfg()
    cfg, _cfg_str = setup_cfg(
        args,
        cfg_dict,
        {
            "fit_source_list": "source_list",
            "map_mask_size": "mask_size",
            "fwhm_tol_map": "fwhm_tol",
        },
    )

    plot_dir, data_dir = setup_paths(
        cfg.root_dir,
        "beams",
        cfg.tel,
        f"{cfg.pointing_type}"
        f"{(cfg.append != '') * '_'}{cfg.append}"
        f"{(cfg.single_det) * '_single_det'}",
    )

    _jdb, jobs = setup_jobs(
        None,
        data_dir,
        "fit_stacks",
        get_jobdict,
        partial(get_jobit, cfg=cfg),
        get_jobstr,
        get_tags,
        [],
        args.overwrite,
        args.retry_failed,
        args.job_memory,
        args.job_memory_buffer,
        True,
        logger,
        cfg.test_append,
    )

    matching_splits = sorted(
        {
            job.tags["split"]
            for job in jobs
            if "daynight" in job.tags["split"].split("+")
            and any(
                value in ("day", "night") for value in job.tags["split_str"].split("+")
            )
        }
    )

    if not matching_splits:
        logger.warning("No day/night jobs found.")
        return

    for split in matching_splits:
        logger.info("Plotting profiles for split=%s", split)
        plot_daynight_profiles(
            jobs=jobs,
            data_dir=data_dir,
            split=split,
            output_dir=os.path.join(plot_dir, "comparisons", "daynight"),
            cfg=cfg,
            test_append=cfg.test_append,
        )


if __name__ == "__main__":
    main()
