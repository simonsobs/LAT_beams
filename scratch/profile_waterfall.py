import os
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from sotodlib.core import AxisManager, Context

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from lat_beams import beam_utils as bu
from lat_beams.plotting import plot_profile_waterfall
from lat_beams.utils import get_args_cfg, make_jobdb, setup_cfg, setup_paths


def load_stack_profile(data_dir, cfg, stack_job):
    tags = stack_job.tags
    path = os.path.join(
        data_dir,
        f"stack_profiles{cfg.test_append}",
        tags["split"],
        tags["split_str"],
        (
            f"beam_profiles_{tags['split_str']}_{tags['det_split']}_"
            f"{tags['epoch_start']}_{tags['epoch_end']}.h5"
        ),
    )
    prof = AxisManager.load(path)
    nominal = prof.prof_cov if cfg.abscal_from_model else prof.data_prof_cov
    return np.asarray(nominal.r, dtype=float), np.asarray(nominal.profile, dtype=float)


def get_observation_profile(aman, use_model):
    if use_model:
        model_name = str(aman.final_model)
        profile = np.asarray(aman[model_name].mprof.to_value("pW"), dtype=float)
    else:
        profile = np.asarray(aman.rprof.to_value("pW"), dtype=float)
    return np.asarray(aman.r.to_value("arcsec"), dtype=float), profile


def job_key(tags):
    return (
        tags["obs_id"],
        tags["wafer_slot"],
        tags["stream_id"],
        tags["array"],
        tags["band"],
    )


def main():
    args, cfg_dict = get_args_cfg()
    cfg, _ = setup_cfg(args, cfg_dict, {"map_mask_size": "mask_size"})

    setup_name = (
        f"{cfg.pointing_type}"
        f"{('_' + cfg.append) if cfg.append else ''}"
        f"{'_single_det' if cfg.single_det else ''}"
    )
    plot_dir, data_dir = setup_paths(cfg.root_dir, "beams", cfg.tel, setup_name)
    output_dir = os.path.join(plot_dir, f"profile_waterfalls{cfg.test_append}")
    os.makedirs(output_dir, exist_ok=True)

    jdb = make_jobdb(None, data_dir, cfg.test_append)
    all_fit_jobs = jdb.get_jobs(jclass="fit_map", jstate="done")
    all_stack_jobs = jdb.get_jobs(jclass="fit_stacks", jstate="done")

    split_set = set(cfg.split_by)
    det_split_set = {"full", *cfg.det_splits}

    configured_epochs = {(float(start), float(end)) for start, end in cfg.epochs}
    stack_jobs = [
        job
        for job in all_stack_jobs
        if job.tags["split"] in split_set
        and job.tags["det_split"] in det_split_set
        and (
            float(job.tags["epoch_start"]),
            float(job.tags["epoch_end"]),
        )
        in configured_epochs
    ]
    if not stack_jobs:
        print(
            "No completed stack jobs match cfg.split_by and configured "
            "detector splits."
        )
        return

    stack_groups = {
        (
            job.tags["split"],
            job.tags["split_str"],
            job.tags["det_split"],
            float(job.tags["epoch_start"]),
            float(job.tags["epoch_end"]),
        )
        for job in stack_jobs
    }

    fit_jobs = [
        job
        for job in all_fit_jobs
        if job.tags["split"] in det_split_set
        and any(
            job.tags["split"] == det_split
            and start <= float(job.tags["obs_id"].split("_")[1]) < end
            for split, split_str, det_split, start, end in stack_groups
        )
    ]

    print(
        f"Jobs: {len(all_fit_jobs)} fit_map, {len(all_stack_jobs)} fit_stacks; "
        f"selected {len(fit_jobs)} fits and {len(stack_jobs)} stacks."
    )

    if not fit_jobs:
        print("No fit jobs match the selected stacks.")
        return

    fit_file = os.path.join(data_dir, f"beam_pars{cfg.test_append}.h5")
    if not os.path.isfile(fit_file):
        raise FileNotFoundError(f"Fit file not found: {fit_file}")

    fits = bu.load_beam_fits_from_jobs(fit_file, fit_jobs)
    aman_fits = fits["aman"]
    ctx = Context(cfg.ctx_path)
    times = np.asarray(bu.get_split_vec(fits, "time", ctx), dtype=float)
    hours = np.asarray(bu.get_split_vec(fits, "hour", ctx))

    if not (len(fit_jobs) == len(aman_fits) == len(times) == len(hours)):
        raise ValueError(
            "Loaded fit jobs, AxisManagers, times, and hours have " "different lengths."
        )

    print(f"Loaded {len(aman_fits)} fit records.")

    job_index = {job_key(job.tags): i for i, job in enumerate(fit_jobs)}

    ext_rad = np.deg2rad(cfg.extent / 3600) * 0.5
    residuals_by_split = {}
    radii_by_split = {}
    hours_by_split = {}

    counts = {
        "stack_jobs": 0,
        "matched_fits": 0,
        "normalization_failed": 0,
        "empty_profiles": 0,
        "cut_avg_ratio": 0,
        "cut_max_ratio": 0,
        "cut_first_diff": 0,
        "cut_rms": 0,
        "passed": 0,
    }

    for stack_job in stack_jobs:
        tags = stack_job.tags
        split = tags["split"]
        split_str = tags["split_str"]
        det_split = tags["det_split"]
        epoch_start = float(tags["epoch_start"])
        epoch_end = float(tags["epoch_end"])
        counts["stack_jobs"] += 1
        band_idx = np.where(np.array(split.split("+")) == "band")[0][0]
        band = split_str.split("+")[band_idx]
        fscale_fac = 90.0 / float(band[1:]) if cfg.apply_fscale else 1

        print(
            f"Stack {counts['stack_jobs']}/{len(stack_jobs)}: "
            f"{split}/{split_str}/{det_split} "
            f"{epoch_start:g}-{epoch_end:g}"
        )

        try:
            stack_r, stack_profile = load_stack_profile(data_dir, cfg, stack_job)
        except Exception as exc:
            print(f"  Skipping stack profile: {exc}")
            continue

        if len(stack_r) != len(stack_profile) or len(stack_r) < 2:
            print("  Skipping stack: invalid profile dimensions.")
            continue

        stack_r_rad = np.deg2rad(stack_r / 3600)
        valid_stack = np.isfinite(stack_r_rad) & np.isfinite(stack_profile)
        if np.count_nonzero(valid_stack) < 2:
            print("  Skipping stack: fewer than two valid samples.")
            continue

        order = np.argsort(stack_r_rad[valid_stack])
        interp_r = stack_r_rad[valid_stack][order]
        interp_profile = stack_profile[valid_stack][order]
        interp_r, unique_idx = np.unique(interp_r, return_index=True)
        interp_profile = interp_profile[unique_idx]
        if len(interp_r) < 2:
            print("  Skipping stack: fewer than two unique radii.")
            continue

        stack_interp = PchipInterpolator(interp_r, interp_profile, extrapolate=False)

        split_vec = bu.get_split_vec(fits, split, ctx, metasplits=cfg.metasplits)
        indices = np.flatnonzero(
            (split_vec == split_str)
            * np.array([job.tags["split"] == det_split for job in fit_jobs])
            * (times >= epoch_start)
            * (times < epoch_end)
        )

        print(f"  Matching fit records: {len(indices)}")

        for i in indices:
            counts["matched_fits"] += 1
            job = fit_jobs[i]

            if job.tags["array"] == "ln4":
                continue

            try:
                obs_r, obs_profile = get_observation_profile(
                    aman_fits[i], cfg.abscal_from_model
                )
            except Exception as exc:
                print(f"  Fit {i}: cannot read profile: {exc}")
                continue

            if len(obs_r) != len(obs_profile):
                print(f"  Fit {i}: radius/profile lengths differ.")
                continue

            obs_r_rad = np.deg2rad(obs_r / 3600)
            try:
                (
                    amp,
                    offset,
                    r_off,
                    r_scale,
                    r_lim,
                    prof_norm,
                    stack_norm,
                ) = bu.norm_prof_to_ref(
                    obs_r_rad,
                    obs_profile,
                    stack_interp,
                    ext_rad,
                    include_off=False,
                )
            except Exception as exc:
                counts["normalization_failed"] += 1
                print(f"  Fit {i}: normalization failed: {exc}")
                continue

            if len(stack_norm) == 0:
                counts["empty_profiles"] += 1
                continue

            k = max(1, round(len(stack_norm) / 12))
            n = len(stack_norm) // k * k
            if n == 0:
                counts["empty_profiles"] += 1
                continue

            r_lim, prof_norm, stack_norm = (
                np.asarray(x[:n]).reshape(-1, k).mean(axis=1)
                for x in (r_lim, prof_norm, stack_norm)
            )

            core = stack_norm > 0.3 * np.max(stack_norm)
            if not np.any(core):
                counts["empty_profiles"] += 1
                continue

            prof_ratio = prof_norm / stack_norm
            prof_diff = prof_norm - stack_norm
            rms_diff = prof_diff[:-1] if len(prof_diff) > 1 else prof_diff
            prof_err = np.std(rms_diff)

            if np.abs(np.mean(prof_ratio[core])) > 1.5:
                counts["cut_avg_ratio"] += 1
                continue
            if np.max(np.abs(prof_ratio[core] - 1)) > 0.05:
                counts["cut_max_ratio"] += 1
                continue
            if abs(prof_diff[0]) > 0.05:
                counts["cut_first_diff"] += 1
                continue
            if prof_err > 0.02:
                counts["cut_rms"] += 1
                continue

            residuals_by_split.setdefault(split, []).append(prof_diff)
            radii_by_split.setdefault(split, []).append(r_lim / (fscale_fac * ext_rad))
            hours_by_split.setdefault(split, []).append(hours[i])
            counts["passed"] += 1

    print(f"Profile processing counts: {counts}")
    print(
        "Profiles passing cuts by split:",
        {split: len(rows) for split, rows in residuals_by_split.items()},
    )

    common_r = np.arange(cfg.res, ext_rad + cfg.res, cfg.res) / ext_rad

    for split, residual_list in residuals_by_split.items():
        common_residuals = []

        for source_r_rad, residual in zip(radii_by_split[split], residual_list):
            source_r_rad = np.asarray(source_r_rad, dtype=float)
            residual = np.asarray(residual, dtype=float)
            valid = np.isfinite(source_r_rad) & np.isfinite(residual)

            if np.count_nonzero(valid) < 2:
                common_residuals.append(np.full(common_r.shape, np.nan))
                continue

            order = np.argsort(source_r_rad[valid])
            x = source_r_rad[valid][order]
            y = residual[valid][order]
            x, unique_idx = np.unique(x, return_index=True)
            y = y[unique_idx]

            if len(x) < 2:
                common_residuals.append(np.full(common_r.shape, np.nan))
                continue

            row = np.interp(common_r, x, y, left=np.nan, right=np.nan)
            common_residuals.append(row)

        if common_residuals:
            print(
                f"Plotting split {split}: "
                f"{len(common_residuals)} profiles -> {output_dir}"
            )
            plot_profile_waterfall(
                residuals=np.asarray(common_residuals),
                r=common_r,
                scalars=np.asarray(hours_by_split[split]),
                plot_dir=output_dir,
                title_base=f"Stack Residuals for {split}",
                ylabel="hour",
                units="normalized",
            )

    print(f"Finished. Plot output directory: {output_dir}")


if __name__ == "__main__":
    main()
