import glob
import gc
import os
import re
import logging

import dask
from dask.distributed import Client
import numpy as np
import xarray as xr
from astropy.convolution import Tophat2DKernel

import xarray_sf_funcs as xsfuncs

"""Troubleshoot whether SWOT KE flux differences are driven by phase sampling.

The script loads fast- and science-phase swaths, builds a per-swath time coordinate,
subsamples each phase by matching those times in both directions, and compares the
resulting coarse-grained flux curves with log-size AUC-based summary statistics.
"""


SOURCE_ROOT = "/Volumes/Promise Disk/data/simulated_swot"
FAST_PHASE = "fast_phase"
SCIENCE_PHASE = "science_phase"
MATCH_SCIENCE_BY_TIME = True
LAT_NORTH = -53
LAT_SOUTH = -57.5
LON_EAST = 158
LON_WEST = 148
TIMEMEAN_REMOVAL_METHOD = None
INCOMPLETE_CYCLES = {
    FAST_PHASE: {368},
    SCIENCE_PHASE: {18},
}

OUTPUT_DIR = "data/simSWOT/2026-07-03/phase_sampling_troubleshoot"
FAST_OUTPUT_FILE = "fast_phase_ke_flux.nc"
SCIENCE_OUTPUT_FILE = "science_phase_ke_flux.nc"
COARSE_GRAIN_SIZES = np.logspace(0, 2.5, 50)


dask.config.set({
    "distributed.worker.memory.target": 0.7,
    "distributed.worker.memory.spill": 0.8,
    "distributed.worker.memory.pause": 0.85,
    "distributed.worker.memory.terminate": 0.95,
    "logging.distributed": "error",
})


def create_client():
    return Client(
        n_workers=8,
        threads_per_worker=1,
        memory_limit="40GB",
        silence_logs=logging.WARNING,
    )


def _phase_file_paths(phase, pattern="*.nc"):
    excluded_cycles = INCOMPLETE_CYCLES.get(phase, set())
    file_paths = []
    for path in glob.glob(os.path.join(SOURCE_ROOT, phase, pattern)):
        match = re.search(r"Expert_(\d+)_", os.path.basename(path))
        if match is None:
            continue
        if int(match.group(1)) in excluded_cycles:
            continue
        file_paths.append(path)
    return sorted(file_paths)


def _parse_cycle_pass_from_path(path):
    filename = os.path.basename(path)
    match = re.search(r"Expert_(\d+)_(\d+)_", filename)
    if match is None:
        raise ValueError(f"Could not parse cycle/pass from filename: {filename}")
    return int(match.group(1)), int(match.group(2))


def _phase_file_info(phase):
    file_paths = _phase_file_paths(phase)
    if not file_paths:
        raise FileNotFoundError(f"No files found for phase={phase}")

    info = []
    for path in file_paths:
        cycle_num, pass_num = _parse_cycle_pass_from_path(path)
        info.append({"path": path, "cycle_num": cycle_num, "pass_num": pass_num})
    return info


def _phase_mean_paths_by_pass(phase):
    mean_paths = glob.glob(os.path.join(SOURCE_ROOT, phase, "*Expert_Pass-*_Mean*.nc"))
    mean_map = {}
    for path in mean_paths:
        match = re.search(r"Expert_Pass-(\d+)_Mean", os.path.basename(path))
        if match is None:
            continue
        mean_map[int(match.group(1))] = path
    return mean_map


def _nearest_time_indices(source_times, target_times):
    source_times = np.asarray(source_times)
    target_times = np.asarray(target_times)
    if source_times.size == 0 or target_times.size == 0:
        return np.array([], dtype=int)

    if np.issubdtype(source_times.dtype, np.datetime64):
        source_times = source_times.astype("datetime64[ns]").astype("int64")
        target_times = target_times.astype("datetime64[ns]").astype("int64")
    else:
        source_times = source_times.astype("float64")
        target_times = target_times.astype("float64")

    # Pick the nearest source swath for each target swath time.
    return np.array([int(np.argmin(np.abs(source_times - t))) for t in target_times], dtype=int)


def _compute_cg_flux_for_swath(ds_swath, uvar="u_geo", vvar="v_geo", sizes=None):
    if sizes is None:
        sizes = COARSE_GRAIN_SIZES
    cg_values = []
    for size in sizes:
        flux_val = xsfuncs.coarse_grain(
            ds_swath,
            filter="astropy",
            uvar=uvar,
            vvar=vvar,
            xvar="num_pixels",
            yvar="num_lines",
            qvar=None,
            dx=2000,
            dy=2000,
            kwargs={"kernel": Tophat2DKernel(size), "fill_value": np.nan},
        )
        cg_values.append(float(np.asarray(flux_val)))
    return np.asarray(cg_values, dtype=float)

def _compute_asf_flux_for_swath(ds_swath, uvar="u_geo", vvar="v_geo"):

    ds_swath = xsfuncs.calc_advection(ds_swath, qvar=None, uvar=uvar, vvar=vvar, xvar="num_pixels", yvar="num_lines", dx=2000, dy=2000)

    larger_dim = 'num_lines' if ds_swath.sizes['num_lines'] > ds_swath.sizes['num_pixels'] else 'num_pixels'
    asf_lefts = []
    asf_downs = []
    asf_diag_uplefts = []
    asf_diag_uprights = []
    for shift in range(len(ds_swath[larger_dim])):
        asf_dict = xsfuncs.compute_asf(ds_swath, shift_func="shift", uvar=uvar, vvar=vvar, qvar=None, xvar="num_pixels", yvar="num_lines", shiftnum=shift, full=True, just_mean=True)
        # print(asf_dict.keys())
        asf_left = asf_dict['asf_shift_num_pixels_left'] if 'asf_shift_num_pixels_left' in asf_dict else None
        asf_down = asf_dict['asf_shift_num_lines_down'] if 'asf_shift_num_lines_down' in asf_dict else None
        asf_diag_upleft = asf_dict['asf_shift_diag_upleft'] if 'asf_shift_diag_upleft' in asf_dict else None
        asf_diag_upright = asf_dict['asf_shift_diag_upright'] if 'asf_shift_diag_upright' in asf_dict else None
        if asf_left is not None:
            asf_lefts.append(float(np.asarray(asf_left)))
        if asf_down is not None:
            asf_downs.append(float(np.asarray(asf_down)))
        if asf_diag_upleft is not None:
            asf_diag_uplefts.append(float(np.asarray(asf_diag_upleft)))
        if asf_diag_upright is not None:
            asf_diag_uprights.append(float(np.asarray(asf_diag_upright)))
    return {
        "asf_lefts": np.asarray(asf_lefts, dtype=float),
        "asf_downs": np.asarray(asf_downs, dtype=float),
        "asf_diag_uplefts": np.asarray(asf_diag_uplefts, dtype=float),
        "asf_diag_uprights": np.asarray(asf_diag_uprights, dtype=float),
    }


def _extract_region_and_compute_flux(path, phase, cycle_num, pass_num, mean_map=None):
    with xr.open_dataset(path) as ds_raw:
        required = ["time", "latitude", "longitude", "simulated_true_ssh_karin"]
        ds = ds_raw[required]

        lat_mask = (ds["latitude"] >= LAT_SOUTH) & (ds["latitude"] <= LAT_NORTH)
        lon_mask = (ds["longitude"] <= LON_EAST) & (ds["longitude"] >= LON_WEST)
        ds = ds.where(lat_mask & lon_mask, drop=True)

        if ds.sizes.get("num_lines", 0) < 3 or ds.sizes.get("num_pixels", 0) < 3:
            return None

        if TIMEMEAN_REMOVAL_METHOD == "cycle_mean":
            if mean_map is None:
                raise ValueError("TIMEMEAN_REMOVAL_METHOD is cycle_mean but mean_map is missing.")
            mean_path = mean_map.get(pass_num)
            if mean_path is None:
                raise FileNotFoundError(f"[{phase}] no cycle-mean file found for pass {pass_num:03d}")
            with xr.open_dataset(mean_path) as ds_mean:
                mean_field = ds_mean["simulated_true_ssh_karin"]
                target_field, mean_field = xr.align(ds["simulated_true_ssh_karin"], mean_field, join="inner")
                ds["simulated_true_ssh_karin"] = target_field - mean_field

        ds = ds.load()
        time_coord = ds["time"].mean(dim=["num_lines", "num_pixels"]).values

        f = 2 * 7.2921e-5 * np.sin(ds["latitude"] * np.pi / 180)
        ds["simulated_true_ssh_karin_ddnum_lines"] = ds["simulated_true_ssh_karin"].differentiate("num_lines") / 2000
        ds["simulated_true_ssh_karin_ddnum_pixels"] = ds["simulated_true_ssh_karin"].differentiate("num_pixels") / 2000
        ds["u_geo"] = -(9.81 / f) * ds["simulated_true_ssh_karin_ddnum_lines"]
        ds["v_geo"] = (9.81 / f) * ds["simulated_true_ssh_karin_ddnum_pixels"]

        cg_curve = _compute_cg_flux_for_swath(ds, uvar="u_geo", vvar="v_geo")
        asf_curve_dict = _compute_asf_flux_for_swath(ds, uvar="u_geo", vvar="v_geo")
        asf_curve_left = asf_curve_dict["asf_lefts"]
        asf_curve_down = asf_curve_dict["asf_downs"]
        asf_curve_diag_upleft = asf_curve_dict["asf_diag_uplefts"]
        asf_curve_diag_upright = asf_curve_dict["asf_diag_uprights"]
        return {
            "cycle_num": cycle_num,
            "pass_num": pass_num,
            "time_coord": np.asarray(time_coord).astype("datetime64[ns]"),
            "cg_ke_flux_curve": cg_curve,
            "asf_ke_flux_curve_left": asf_curve_left,
            "asf_ke_flux_curve_down": asf_curve_down,
            "asf_ke_flux_curve_diag_upleft": asf_curve_diag_upleft,
            "asf_ke_flux_curve_diag_upright": asf_curve_diag_upright
        }


def _build_phase_ke_flux_dataset(phase):
    file_info = _phase_file_info(phase)
    max_cycle = max(item["cycle_num"] for item in file_info)
    max_pass = max(item["pass_num"] for item in file_info)
    print(f"[{phase}] processing {len(file_info)} files (max_cycle={max_cycle}, max_pass={max_pass})")

    mean_map = _phase_mean_paths_by_pass(phase) if TIMEMEAN_REMOVAL_METHOD == "cycle_mean" else None

    cg_ke_flux_grid = np.full((max_cycle, max_pass, COARSE_GRAIN_SIZES.size), np.nan, dtype=float)
    asf_flux_left_grid = np.full((max_cycle, max_pass, COARSE_GRAIN_SIZES.size), np.nan, dtype=float)
    asf_flux_down_grid = np.full((max_cycle, max_pass, COARSE_GRAIN_SIZES.size), np.nan, dtype=float)
    asf_flux_diag_upleft_grid = np.full((max_cycle, max_pass, COARSE_GRAIN_SIZES.size), np.nan, dtype=float)
    asf_flux_diag_upright_grid = np.full((max_cycle, max_pass, COARSE_GRAIN_SIZES.size), np.nan, dtype=float)
    time_grid = np.full((max_cycle, max_pass), np.datetime64("NaT"), dtype="datetime64[ns]")

    time_records = []
    cg_flux_records = []
    asf_flux_left_records = []
    asf_flux_down_records = []
    asf_flux_diag_upleft_records = []
    asf_flux_diag_upright_records = []
    cycle_records = []
    pass_records = []

    for idx, item in enumerate(file_info, start=1):
        if idx == 1 or idx % 50 == 0 or idx == len(file_info):
            print(f"[{phase}] file {idx}/{len(file_info)}")

        result = _extract_region_and_compute_flux(
            item["path"],
            phase=phase,
            cycle_num=item["cycle_num"],
            pass_num=item["pass_num"],
            mean_map=mean_map,
        )
        if result is None:
            continue

        cycle_idx = result["cycle_num"] - 1
        pass_idx = result["pass_num"] - 1
        cg_ke_flux_grid[cycle_idx, pass_idx, :] = result["cg_ke_flux_curve"]
        asf_flux_left_grid[cycle_idx, pass_idx, :] = result["asf_ke_flux_curve_left"]
        asf_flux_down_grid[cycle_idx, pass_idx, :] = result["asf_ke_flux_curve_down"]
        asf_flux_diag_upleft_grid[cycle_idx, pass_idx, :] = result["asf_ke_flux_curve_diag_upleft"]
        asf_flux_diag_upright_grid[cycle_idx, pass_idx, :] = result["asf_ke_flux_curve_diag_upright"]

        time_grid[cycle_idx, pass_idx] = result["time_coord"]

        cycle_records.append(result["cycle_num"])
        pass_records.append(result["pass_num"])
        time_records.append(result["time_coord"])
        cg_flux_records.append(result["cg_ke_flux_curve"])
        asf_flux_left_records.append(result["asf_ke_flux_curve_left"])
        asf_flux_down_records.append(result["asf_ke_flux_curve_down"])
        asf_flux_diag_upleft_records.append(result["asf_ke_flux_curve_diag_upleft"])
        asf_flux_diag_upright_records.append(result["asf_ke_flux_curve_diag_upright"])
        gc.collect()

    if not time_records:
        raise ValueError(f"[{phase}] no valid files remained after filtering to target region")

    time_arr = np.asarray(time_records, dtype="datetime64[ns]")
    cg_flux_arr = np.asarray(cg_flux_records, dtype=float)
    asf_flux_left_arr = np.asarray(asf_flux_left_records, dtype=float)
    asf_flux_down_arr = np.asarray(asf_flux_down_records, dtype=float)
    asf_flux_diag_upleft_arr = np.asarray(asf_flux_diag_upleft_records, dtype=float)
    asf_flux_diag_upright_arr = np.asarray(asf_flux_diag_upright_records, dtype=float)
    cycle_arr = np.asarray(cycle_records, dtype=np.int32)
    pass_arr = np.asarray(pass_records, dtype=np.int32)
    order = np.argsort(time_arr.astype("int64"))

    ds_phase = xr.Dataset(
        data_vars={
            "cg_ke_flux": (("cycle_num", "pass_num", "L"), cg_ke_flux_grid),
            "asf_ke_flux_left": (("cycle_num", "pass_num", "L"), asf_flux_left_grid),
            "asf_ke_flux_down": (("cycle_num", "pass_num", "L"), asf_flux_down_grid),
            "asf_ke_flux_diag_upleft": (("cycle_num", "pass_num", "L"), asf_flux_diag_upleft_grid),
            "asf_ke_flux_diag_upright": (("cycle_num", "pass_num", "L"), asf_flux_diag_upright_grid),
            "file_time_coord": (("cycle_num", "pass_num"), time_grid),
            "cg_ke_flux_time": (("time_coord", "L"), cg_flux_arr[order, :]),
            "asf_ke_flux_left_time": (("time_coord", "L"), asf_flux_left_arr[order, :]),
            "asf_ke_flux_down_time": (("time_coord", "L"), asf_flux_down_arr[order, :]),
            "asf_ke_flux_diag_upleft_time": (("time_coord", "L"), asf_flux_diag_upleft_arr[order, :]),
            "asf_ke_flux_diag_upright_time": (("time_coord", "L"), asf_flux_diag_upright_arr[order, :]),
            "cycle_num_at_time": ("time_coord", cycle_arr[order]),
            "pass_num_at_time": ("time_coord", pass_arr[order]),
        },
        coords={
            "cycle_num": np.arange(1, max_cycle + 1, dtype=np.int32),
            "pass_num": np.arange(1, max_pass + 1, dtype=np.int32),
            "time_coord": time_arr[order],
            "L": COARSE_GRAIN_SIZES,
        },
        attrs={
            "phase": phase,
            "source_root": SOURCE_ROOT,
            "lat_north": LAT_NORTH,
            "lat_south": LAT_SOUTH,
            "lon_east": LON_EAST,
            "lon_west": LON_WEST,
            "timemean_removal_method": str(TIMEMEAN_REMOVAL_METHOD),
        },
    )
    return ds_phase

def main():
    client = create_client()
    print(f"[main] Dask dashboard: {client.dashboard_link}")

    try:
        print("[main] building phase datasets by iterating one file at a time")
        fast_ds = _build_phase_ke_flux_dataset(FAST_PHASE)
        science_ds = _build_phase_ke_flux_dataset(SCIENCE_PHASE)

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        fast_out = os.path.join(OUTPUT_DIR, FAST_OUTPUT_FILE)
        science_out = os.path.join(OUTPUT_DIR, SCIENCE_OUTPUT_FILE)

        fast_ds.to_netcdf(fast_out)
        science_ds.to_netcdf(science_out)

    finally:
        try:
            client.shutdown()
        except Exception as shutdown_err:
            print(f"Client shutdown warning (safe to ignore): {shutdown_err}")
        try:
            client.close()
        except Exception as close_err:
            print(f"Client close warning (safe to ignore): {close_err}")
        gc.collect()


if __name__ == "__main__":
    main()
