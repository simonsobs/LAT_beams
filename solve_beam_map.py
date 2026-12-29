import gc
import logging
import os
import sys
from functools import partial
from typing import cast

import astropy.units as u
import numpy as np
import sqlalchemy as sqy
import yaml
from mpi4py import MPI
from pixell import enmap
from so3g.proj import quat
from sotodlib import coords, tod_ops
from sotodlib.coords import planets as cp
from sotodlib.core import Context, metadata
from sotodlib.site_pipeline import jobdb
from sotodlib.site_pipeline.jobdb import Job

import lat_beams.mapmaking as lbm
from lat_beams import beam_utils as bu
from lat_beams.plotting import plot_map_tqu
from lat_beams.utils import (
    ErrCode,
    fail,
    get_args_cfg,
    init_log,
    load_aman,
    make_jobdb,
    set_tag,
    setup_cfg,
    setup_jobs,
    setup_paths,
    update_jobs_retry,
)

tod_ops.filters.logger.setLevel(logging.ERROR)
comm = MPI.COMM_WORLD
myrank = comm.Get_rank()
nproc = comm.Get_size()


def get_jobdict(jdb):
    return {
        f"{job.tags['split']}-{job.tags['split_str']}-{job.tags['det_split']}-{job.tags['epoch_start']}-{job.tags['epoch_end']}": job
        for job in jdb.get_jobs(jclass="solve_maps")
    }


def get_jobit(jdb, cfg, all_fits, ctx, det_splits):
    _ = jdb
    jobit = []
    if myrank == 0:
        for start, end in cfg.epochs:
            fits = all_fits[(all_fits["time"] >= start) * (all_fits["time"] < end)]
            if len(fits) == 0:
                continue
            for split in cfg.split_by:
                split_vec = bu.get_split_vec(
                    fits, split, ctx, metasplits=cfg.metasplits
                )
                for spl in np.unique(split_vec):
                    if "NOMATCH" in spl.split("+"):
                        continue
                    for det_split in np.unique(fits["split"]):
                        if det_split in det_splits and np.any(
                            (split_vec == spl) * (fits["split"] == det_split)
                        ):
                            jobit.append((split, spl, det_split, start, end))
    return jobit


def get_jobstr(info):
    if isinstance(info, Job):
        return f"{info.tags['split']}-{info.tags['split_str']}-{info.tags['det_split']}-{info.tags['epoch_start']}-{info.tags['epoch_end']}"
    return f"{info[0]}-{info[1]}-{info[2]}-{info[3]}-{info[4]}"


def get_tags(info):
    split, split_str, det_split, epoch_start, epoch_end = info
    return {
        "split": split,
        "split_str": split_str,
        "det_split": det_split,
        "epoch_start": epoch_start,
        "epoch_end": epoch_end,
        "errcode": 0,
        "message": "",
        "ml_map": "",
        "ml_div": "",
        "ml_rhs": "",
        "ml_bin": "",
        "comps": "",
        "config": "",
        "context": "",
        "preprocess": "",
        "obslist": "",
    }


def plot_existing(job, plot_dir, cfg, pixsize, logger):
    path = job.tags.get("ml_map", "")
    if not path or not os.path.isfile(path):
        logger.warning("Missing ML map %s", path)
        return
    omap = enmap.read_map(path)
    plot_dir_epc = os.path.join(
        plot_dir,
        f"ml_maps{cfg.test_append}",
        job.tags["split"],
        job.tags["split_str"],
        job.tags["det_split"],
        f"{job.tags['epoch_start']}_{job.tags['epoch_end']}",
    )
    os.makedirs(plot_dir_epc, exist_ok=True)
    plot_ml_maps(omap, plot_dir_epc, job, cfg, pixsize)


def plot_ml_maps(outmap, plot_dir_epc, job, cfg, pixsize):
    posmap = np.rad2deg(outmap.posmap()) * 3600
    title = f"{job.tags['split_str']} {job.tags['det_split']} {job.tags['epoch_start']} {job.tags['epoch_end']} ML"
    for append, smap in (
        ("ML", outmap),
        ("ML_smooth3pix", enmap.smooth_gauss(outmap, 3 * cfg.res)),
    ):
        plot_map_tqu(
            smap,
            posmap,
            pixsize,
            cfg.extent,
            (0, 0),
            plot_dir_epc,
            title,
            log_thresh=cfg.log_thresh,
            append=append,
            qrur=True,
        )


def main():
    logger = init_log(level=20)
    metadata.loader.logger = logger
    if logger.extra is None:
        raise ValueError("Logger doesn't have adapter set up!")
    logger.extra = cast(dict, logger.extra)

    args, cfg_dict = get_args_cfg()
    cfg, cfg_str = setup_cfg(args, cfg_dict, {"cgiters_full": "cgiters"})
    cfg.cgiters = 10
    if cfg.single_det:
        raise ValueError("No single detector mode implemented!")
    if cfg.preprocess_cfg is None:
        raise ValueError("Must specify a valid preprocess config!")
    pixsize = 3600 * np.rad2deg(cfg.res)

    with open(cfg.ctx_path) as f:
        ctx_str = yaml.dump(yaml.safe_load(f))
    ctx = Context(cfg.ctx_path)
    if ctx.obsdb is None:
        raise ValueError("No obsdb in context!")

    plot_dir, data_dir = setup_paths(
        cfg.root_dir,
        "beams",
        cfg.tel,
        f"{cfg.pointing_type}{(cfg.append != '') * '_'}{cfg.append}{(cfg.single_det) * '_single_det'}",
    )
    fpath = os.path.join(data_dir, f"beam_pars{cfg.test_append}.h5")
    ml_data_dir = os.path.join(data_dir, f"ml_maps{cfg.test_append}")
    ml_plot_dir = os.path.join(plot_dir, f"ml_maps{cfg.test_append}")
    os.makedirs(ml_data_dir, exist_ok=True)
    os.makedirs(ml_plot_dir, exist_ok=True)
    jdb = make_jobdb(comm, data_dir, cfg.test_append)

    if args.plot_only:
        epochs = {f"{start}-{end}" for start, end in cfg.epochs}
        det_splits = {"full", *cfg.det_splits}
        jobs = [
            job
            for job in jdb.get_jobs(jclass="solve_maps", jstate="done", locked=False)
            if job.tags["split"] in cfg.split_by
            and job.tags.get("det_split", "full") in det_splits
            and f"{job.tags['epoch_start']}-{job.tags['epoch_end']}" in epochs
        ]
        for job in np.array_split(jobs, nproc)[myrank]:
            plot_existing(job, plot_dir, cfg, pixsize, logger)
        comm.barrier()
        sys.exit(0)

    with open(cfg.preprocess_cfg) as f:
        preprocess_cfg = yaml.safe_load(f)
        preprocess_str = yaml.dump(preprocess_cfg)
    preprocess_cfg["archive"]["index"] = os.path.join(
        data_dir, preprocess_cfg["archive"]["index"]
    )
    preprocess_cfg["archive"]["policy"]["filename"] = os.path.join(
        data_dir, preprocess_cfg["archive"]["policy"]["filename"]
    )
    os.makedirs(os.path.dirname(preprocess_cfg["archive"]["index"]), exist_ok=True)
    os.makedirs(
        os.path.dirname(preprocess_cfg["archive"]["policy"]["filename"]), exist_ok=True
    )

    pix_extent = 2 * int(cfg.extent // pixsize)
    twcs = enmap.wcsutils.build(
        [0, 0],
        res=np.rad2deg(cfg.res),
        shape=(pix_extent, pix_extent),
        system="tan",
        rowmajor=True,
    )
    tmap = enmap.zeros((3, pix_extent, pix_extent), twcs)

    all_fits = None
    all_fjobs = None
    if myrank == 0:
        all_fjobs = np.array(jdb.get_jobs(jclass="fit_map", jstate="done"))
        logger.info("%d fit jobs available", len(all_fjobs))
        if len(all_fjobs):
            all_fits = bu.load_beam_fits_from_jobs(fpath, all_fjobs.tolist())
            snr = bu.get_fit_vec(all_fits, "amp") / bu.get_fit_vec(all_fits, "noise")
            solid_angle = bu.get_fit_vec(all_fits, "gauss.data_solid_angle_corr")
            fwhm_exp = (
                np.array([cfg.nominal_fwhm[band] for band in all_fits["band"]])
                * u.arcmin
            )
            data_fwhm = bu.get_fit_vec(all_fits, "data_fwhm")
            msk = (snr > cfg.min_stack_snr) * (solid_angle > 0)
            msk *= (data_fwhm > 0.5 * fwhm_exp) * (data_fwhm < 1.5 * fwhm_exp)
            pwv = bu.get_split_vec(all_fits, "pwv_mean", ctx)
            pwv[pwv == "None"] = "1"
            el = np.deg2rad(
                np.array(bu.get_split_vec(all_fits, "el_center", ctx), float)
            )
            msk *= np.array(pwv, float) / np.sin(el) <= cfg.max_pwv
            all_fits = all_fits[msk]
            all_fjobs = all_fjobs[msk]
    all_fits = comm.bcast(all_fits, root=0)
    all_fjobs = comm.bcast(all_fjobs, root=0)
    if len(all_fjobs) == 0:
        logger.info("No fits to map")
        return

    det_splits = ["full"] + cfg.det_splits
    jdb, all_jobs = setup_jobs(
        comm,
        data_dir,
        "solve_maps",
        get_jobdict,
        partial(get_jobit, cfg=cfg, all_fits=all_fits, ctx=ctx, det_splits=det_splits),
        get_jobstr,
        get_tags,
        [],
        args.overwrite,
        args.retry_failed,
        args.job_memory,
        args.job_memory_buffer,
        args.plot_only,
        logger,
        cfg.test_append,
    )
    if not all_jobs:
        logger.info("No jobs to run")
        return

    split_dict = {
        split: bu.get_split_vec(all_fits, split, ctx, metasplits=cfg.metasplits)
        for split in {job.tags["split"] for job in all_jobs}
    }
    passes = lbm.get_passes(cfg)
    if not passes:
        raise ValueError("No ML passes configured (cfg.mlpass must be positive)!")
    if args.profile:
        from pyinstrument import Profiler

        profiler = Profiler()
        profiler.start()
        logger.info("Profiling first ML job")
        all_jobs = all_jobs[:1]
    else:
        profiler = None

    for ij, j in enumerate(all_jobs):
        comm.barrier()
        logger.extra["extra"] = f" [{get_jobstr(j)} ({ij + 1}/{len(all_jobs)})]"
        job = None
        if myrank == 0:
            with jdb.session_scope() as session:
                job = session.get(Job, j.id)
                if job is not None:
                    session.expunge(job)
            if job is None:
                raise ValueError("Job missing from database!")
            job.mark_visited()
            for name, val in (
                ("config", cfg_str),
                ("context", ctx_str),
                ("preprocess", preprocess_str),
                ("comps", cfg.comps),
            ):
                set_tag(job, name, val)

        split = j.tags["split"]
        spl = j.tags["split_str"]
        det_split = j.tags["det_split"]
        start, end = float(j.tags["epoch_start"]), float(j.tags["epoch_end"])
        smsk = (
            (split_dict[split] == spl)
            * (all_fits["split"] == det_split)
            * (all_fits["time"] >= start)
            * (all_fits["time"] < end)
        )
        sfits = np.array_split(all_fits[smsk], nproc)[myrank]
        sfjobs = np.array_split(all_fjobs[smsk], nproc)[myrank]
        data_dir_epc = os.path.join(
            ml_data_dir, split, spl, det_split, f"{start}_{end}"
        )
        plot_dir_epc = os.path.join(
            ml_plot_dir, split, spl, det_split, f"{start}_{end}"
        )
        os.makedirs(data_dir_epc, exist_ok=True)
        if myrank == 0:
            os.makedirs(plot_dir_epc, exist_ok=True)

        amans = {}
        for i, (fjob, fit) in enumerate(zip(sfjobs, sfits)):
            obs_id = fjob.tags["obs_id"]
            ws = fjob.tags["wafer_slot"]
            band = fjob.tags["band"]
            sub_id = f"{obs_id}:{ws}:{band}"
            aman = load_aman(
                obs_id,
                preprocess_cfg,
                {"wafer_slot": ws, "wafer.bandpass": band},
                fjob,
                cfg.min_dets,
                logger,
                fp_flag=True,
                save=(nproc == 1),
            )
            if aman is None:
                logger.warning("Could not add %s", sub_id)
                continue
            aman.signal /= fit["aman"].gauss.amp.value
            cent = np.array(
                (
                    fit["aman"].gauss.xi0.to(u.rad).value,
                    fit["aman"].gauss.eta0.to(u.rad).value,
                )
            )
            aman.focal_plane.xi += cent[0]
            aman.focal_plane.eta -= cent[1]
            planet = cp.SlowSource.for_named_source(
                fjob.tags["source"], aman.timestamps[0]
            )
            ra0, dec0 = planet.pos(aman.timestamps.mean())
            rot = quat.rotation_lonlat(0, 0) * ~quat.rotation_lonlat(ra0, dec0)
            P = coords.P.for_tod(
                aman,
                comps=cfg.comps,
                threads="domdir",
                wcs_kernel=tmap.wcs,
                rot=rot,
            )
            P.geom = enmap.Geometry(shape=tmap.shape, wcs=tmap.wcs)
            amans[sub_id] = (aman, P)
            logger.debug("Added %s (%d/%d)", sub_id, i + 1, len(sfits))

        all_ids = [sid for ids in comm.allgather(list(amans)) for sid in ids]
        if myrank == 0:
            set_tag(job, "obslist", ",".join(all_ids))
        has_tods = bool(amans)
        run_comm = comm.Split(0 if has_tods else MPI.UNDEFINED, myrank)
        ranks = comm.allgather(myrank if has_tods else -1)
        root = next((rank for rank in ranks if rank >= 0), None)
        jobdat = None
        if has_tods:
            outmap, (mlmap_path, rhs_path, div_path, bin_path) = lbm.make_ml_map(
                amans,
                passes,
                tmap.shape[-2:],
                tmap.wcs,
                f"{spl}_{det_split}_{start}_{end}_",
                data_dir_epc,
                run_comm,
                logger,
                cfg,
                guess=None,
            )
            if run_comm.Get_rank() == 0:
                message = (
                    "Success!" if outmap is not None else "Mapmaker returned no map"
                )
                if outmap is not None:
                    try:
                        plot_ml_maps(outmap, plot_dir_epc, j, cfg, pixsize)
                    except Exception as e:
                        logger.warning("Plotting failed: %s", e)
                        message = "Map made; plotting failed!"
                jobdat = (
                    outmap is not None,
                    message,
                    mlmap_path,
                    div_path,
                    rhs_path,
                    bin_path,
                )
            run_comm.Free()
        if root is not None:
            jobdat = comm.bcast(jobdat, root=root)
        else:
            jobdat = (False, "No TODs loaded", "", "", "", "")
        if myrank == 0:
            success, message, mlmap, mldiv, mlrhs, mlbin = jobdat
            for name, val in (
                ("message", message),
                ("ml_map", mlmap),
                ("ml_div", mldiv),
                ("ml_rhs", mlrhs),
                ("ml_bin", mlbin),
            ):
                set_tag(job, name, val)
            if success:
                job.jstate = cast(sqy.Column[str], jobdb.JState.done)
            else:
                fail(job, ErrCode.MAP_FAILED, message, logger)
            update_jobs_retry(jdb, [job], nproc * 10, logger)
        del amans
        gc.collect()
        comm.barrier()

    logger.extra["extra"] = ""
    if profiler is not None:
        profiler.stop()
        profiler.write_html(f"solve_beam_map_profile_{myrank}.html")
    comm.barrier()
    sys.stdout.flush()
    logger.info("Done with all ML maps")


if __name__ == "__main__":
    main()
