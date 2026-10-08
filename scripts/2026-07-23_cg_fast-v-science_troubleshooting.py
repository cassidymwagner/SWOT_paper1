# import glob
# import gc
# import os
# import re
# import logging

# import dask
# from dask.distributed import Client
import glob
import os
import sys

import numpy as np
import xarray as xr

import xarray_sf_funcs as xsfuncs
from astropy.convolution import Tophat2DKernel

# suppress warnings
import warnings
warnings.filterwarnings("ignore")

def run_mitgcm(date, region, file_title, today, mitgcm_timemean_ds):
    timemean_str = "_timemean-removed" if mitgcm_timemean_ds is not None else ""


    print(f"Processing MITgcm dataset for date: {date}")
    # load and slice data for acc region
    ds = xr.open_dataset(f"/Volumes/Promise Disk/data/mitgcm/{region}_data/{region}_all/LLC4320_pre-SWOT_{file_title}_{date}.nc")

    ds = ds[{"Eta", "XC", "YC", "DXV", "DYU"}]

    if mitgcm_timemean_ds is not None:
        ds["Eta"] = ds["Eta"] - mitgcm_timemean_ds

    ds["dEtadx"] = ds["Eta"].differentiate("i") / ds["DXV"]
    ds["dEtady"] = ds["Eta"].differentiate("j") / ds["DYU"]

    omega = 7.2921e-5
    g = 9.81

    ds["f"] = 2 * omega * np.sin(ds.YC * np.pi / 180)

    ds["u_geo"] = -(g / ds["f"]) * ds["dEtady"]
    ds["v_geo"] = (g / ds["f"]) * ds["dEtadx"]

    uvar = "u_geo"
    vvar = "v_geo"

    ecco_dx_est = ds["DXV"].mean().values
    ecco_dy_est = ds["DYU"].mean().values
    print(f"Loaded and sliced MITgcm dataset for {region} region")

    ds = xsfuncs.calc_advection(
        ds,
        qvar=None,
        uvar=uvar,
        vvar=vvar,
        xvar="i",
        yvar="j",
        dx=ds["DXV"],
        dy=ds["DYU"],
    )
    print("Computed advection terms for MITgcm dataset")

    ### compute all asf terms

    # creates a list of xarray datasets
    ds_list = []

    for sh in range(len(ds["i"])): # previously divided this length by 2
        # print every 10th shift number for progress
        # print(f"Computing ASF terms for shift number: {sh}") if sh == 0 or sh % 10 == 0 else None
        ds_list.append(
        xsfuncs.compute_asf(  
            ds,
            shift_func="shift",
            uvar=uvar,
            vvar=vvar,
            qvar=None,
            xvar="i",
            yvar="j",
            shiftnum=sh,
            full=True,
            just_mean=True,
            return_all_terms=True
        )
        )
    print("Computed all ASF terms for MITgcm dataset")
    # combine the list of datasets into a single xarray dataset along the "shiftnum" dimension
    ds_asf = xr.concat(ds_list, dim="shiftnum")
    print("Combined all ASF terms into a single xarray dataset for MITgcm dataset")

    ### compute all CG terms
    sizes = np.logspace(0, 2.5, 50)

    # creates a list of xarray datasets
    ds_cg_list = [
        xsfuncs.coarse_grain(
            ds.isel(time=i),
            filter="astropy",
            uvar=uvar,
            vvar=vvar,
            xvar="i",
            yvar="j",
            qvar=None,
            dx=ecco_dx_est,
            dy=ecco_dy_est,
            kwargs={"kernel": Tophat2DKernel(s), "fill_value": np.nan},
            return_all_terms=True,
        )
        for s in sizes
        for i in range(len(ds["time"]))
    ]
    print("Computed all CG terms for MITgcm dataset")

    # concatenate flat list -> (size, time, ...)
    n_size = len(sizes)
    n_time = ds.sizes["time"]

    ds_cg = xr.concat(
        [
            xr.concat(
                ds_cg_list[k * n_time : (k + 1) * n_time],
                dim=xr.IndexVariable("time", ds["time"].values),
            )
            for k in range(n_size)
        ],
        dim=xr.IndexVariable("size", sizes),
    )

    print("Combined all CG terms into a single xarray dataset for MITgcm dataset")

    # combine the ASF and CG datasets into a single xarray dataset

    # first drop any variables that are in both datasets but have different dimensions, since xr.merge will fail if there are variables with the same name but different dimensions
    ds_asf = ds_asf.drop_vars([var for var in ds_asf.data_vars if var in ds_cg.data_vars and ds_asf[var].dims != ds_cg[var].dims])
    ds_cg = ds_cg.drop_vars([var for var in ds_cg.data_vars if var in ds_asf.data_vars and ds_cg[var].dims != ds_asf[var].dims])

    # print the variables and their dimensions in both datasets for debugging
    print("ASF dataset variables and dimensions:")
    for var in ds_asf.data_vars:
        print(f"{var}: {ds_asf[var].dims}")
    print("CG dataset variables and dimensions:")
    for var in ds_cg.data_vars:
        print(f"{var}: {ds_cg[var].dims}")

    try:
        ds_out = xr.merge([ds_asf, ds_cg])
    except:
        print("Something went wrong with merging the ASF and CG datasets for MITgcm dataset. Printing dataset info and diagnostics, then stopping execution.")
        print("ASF dataset info:")
        print(ds_asf)
        print("CG dataset info:")
        print(ds_cg)
        sys.exit()

    # export the dataset to a netCDF file

    # check if dated directory exists, if not, create it
    if not os.path.exists(f"/Volumes/Promise Disk/data_analysis/troubleshooting/MITgcm/{today}"):
        os.makedirs(f"/Volumes/Promise Disk/data_analysis/troubleshooting/MITgcm/{today}")

    filename = f"/Volumes/Promise Disk/data_analysis/troubleshooting/MITgcm/{today}/cg-troubleshoot_MITgcm_{region}_{date}{timemean_str}.nc"
    ## check if file exists, if so, delete it
    if os.path.exists(filename):
        os.remove(filename)
    ds_out.to_netcdf(filename, engine="netcdf4")

    print(f"File saved as: {filename}")

# run simSWOT fast and science
def run_simSWOT(cyclenum, passnum, region, today, remove_timemean):
    timemean_str = "_timemean-removed" if remove_timemean else ""

    # for phase in ["fast_phase", "science_phase"]:
    for phase in ["science_phase"]:
        # print(f"Processing simSWOT {phase} dataset")

        ### THIS IS FOR DATES BUT DON'T DO THIS BECAUSE SOME PASSES OCCUR ON THE SAME DATES
        # file_paths = glob.glob(f"/Volumes/Promise Disk/data/simulated_swot/{phase}/*Expert*DG10_01.nc")

        # # check if any of the file paths contain the date, if not, skip to next date
        # # sample file format is: SWOT_L2_LR_SSH_Expert_008_559_20120426T234157_20120427T003323_DG10_01.nc where in this case the date is 20120426
        # if any(date in file_path for file_path in file_paths):
        #     file_paths = [file_path for file_path in file_paths if date in file_path]
        # else:
        #     print(f"No files found for date {date} in {phase} dataset. Skipping.")
        #     # print a sample of the file paths for debugging
        #     print(f"Sample file paths for {phase} dataset: {file_paths[0]}")
        #     continue
        
        # ds = xsfuncs.load_and_pad_swath_datasets(
        #     file_paths=file_paths,
        #     variables=[
        #         "time",
        #         "simulated_true_ssh_karin",
        #     ],
        #     line_dim="num_lines",
        #     concat_dim="swath_num",
        #     pass_attr="pass_number",
        # )
        filepath = glob.glob(f"/Volumes/Promise Disk/data/simulated_swot/{phase}/*Expert_{cyclenum}_{passnum}*.nc")[0]
        ds = xr.open_dataset(filepath)[["time","simulated_true_ssh_karin"]]
        # print(ds)

        if remove_timemean:
            filepath = glob.glob(f"/Volumes/Promise Disk/data/simulated_swot/{phase}/*Expert_Pass-{passnum}_Mean*.nc")[0]

            ds_cyclemean = xr.open_dataset(filepath)[["time","simulated_true_ssh_karin"]]

            ds["simulated_true_ssh_karin"] = ds["simulated_true_ssh_karin"] - ds_cyclemean["simulated_true_ssh_karin"]

        # Filter by latitude and longitude
        lat_indexer = ((ds["latitude"] >= lat_south) & (ds["latitude"] <= lat_north)).compute()
        lon_indexer = ((ds["longitude"] <= lon_east) & (ds["longitude"] >= lon_west)).compute()
        try:
            ds = ds.where(lat_indexer & lon_indexer, drop=True)
        except ValueError:
            # print(f"No swaths found for cycle {cyclenum}, pass {passnum} in {phase} dataset after filtering by latitude and longitude. Skipping")
            continue

        if len(ds["num_lines"]) == 0:
            # print(f"No swaths found for date {date} in {phase} dataset after filtering by latitude and longitude. Skipping.")
            continue
        
        # Determine if satellite swath leans toward the northeast or northwest
        correlation = xr.corr(ds["latitude"], ds["longitude"], dim=["num_lines", "num_pixels"])
        direction = xr.where(correlation >= 0, "northeast", "southwest")

        # Preserve per-swath metadata through processing steps
        # direction_by_swath = ds["direction"].copy()
        # time_by_swath = ds["time"].copy() if "time" in ds else None
    
        swot_dx = 2000
        # Calculate geostrophic velocities
        omega = 7.2921e-5
        g = 9.81 
        ds['f'] = 2 * omega * np.sin(ds.latitude * np.pi/180)


        ds['simulated_true_ssh_karin_ddnum_lines'] = ds['simulated_true_ssh_karin'].differentiate('num_lines') / swot_dx
        ds['simulated_true_ssh_karin_ddnum_pixels'] = ds['simulated_true_ssh_karin'].differentiate('num_pixels') / swot_dx
        ds['u_geo'] = - (g / ds['f']) * ds['simulated_true_ssh_karin_ddnum_lines']
        ds['v_geo'] = (g / ds['f']) * ds['simulated_true_ssh_karin_ddnum_pixels']
        print("Calculated geostrophic velocities for simSWOT dataset")

        uvar = 'u_geo'
        vvar = 'v_geo'

        if len(ds['num_pixels']) < len(ds['num_lines']):
            larger_dim = 'num_lines'
        else:
            larger_dim = 'num_pixels'

        ds = xsfuncs.calc_advection(
            ds,
            qvar=None,
            uvar=uvar,
            vvar=vvar,
            xvar='num_pixels',
            yvar='num_lines',
            dx=swot_dx,
            dy=swot_dx,
        )
        print("Computed advection terms for simSWOT dataset")

        ds_list = []

        for sh in range(len(ds[larger_dim])): # previously divided this length by 2
            # print every 10th shift number for progress
            # print(f"Computing ASF terms for shift number: {sh}") if sh == 0 or sh % 10 == 0 else None
            ds_list.append(
                xsfuncs.compute_asf(
                    ds,
                    shift_func="shift",
                    uvar=uvar,
                    vvar=vvar,
                    qvar=None,
                    xvar='num_pixels',
                    yvar='num_lines',
                    shiftnum=sh,
                    full=True,
                    just_mean=True,
                    return_all_terms=True
                )
            )
        print("Computed all ASF terms for simSWOT dataset")
        # combine the list of datasets into a single xarray dataset along the "shiftnum" dimension
        ds_asf = xr.concat(ds_list, dim="shiftnum")
        print("Combined all ASF terms into a single xarray dataset for simSWOT dataset")

        sizes = np.logspace(0, 2.5, 50)

        print("Computing CG terms for simSWOT dataset.")
        ds_cg_list = [
            xsfuncs.coarse_grain(
                ds,#.isel(swath_num=i),
                filter="astropy",
                uvar=uvar,
                vvar=vvar,
                xvar='num_pixels',
                yvar='num_lines',
                qvar=None,
                dx=swot_dx,
                dy=swot_dx,
                kwargs={"kernel": Tophat2DKernel(s), "fill_value": np.nan},
                return_all_terms=True,
            )
            for s in sizes
            # for i in range(len(ds['swath_num']))
        ]
        print("Computed all CG terms for simSWOT dataset")

        # concatenate flat list -> (size, swath_num, ...)
        # n_size = len(sizes)
        # n_swath = ds.sizes['swath_num']

        ds_cg = xr.concat(ds_cg_list,dim=xr.IndexVariable("size", sizes))
        print(ds_cg.sizes)

        print("Combined all CG terms into a single xarray dataset for simSWOT dataset")

        # combine the ASF and CG datasets into a single xarray dataset
        ds_out = xr.merge([ds_asf, ds_cg])

        # add the direction of the swath to the dataset
        ds_out = ds_out.assign_coords(direction=direction)
        # print size of direction variable
        # export the dataset to a netCDF file

        # check if dated directory exists, if not, create it
        if not os.path.exists(f"/Volumes/Promise Disk/data_analysis/troubleshooting/simSWOT/{phase}/{today}"):
            os.makedirs(f"/Volumes/Promise Disk/data_analysis/troubleshooting/simSWOT/{phase}/{today}")

        ## check if file exists, if so, delete it
        filename = f"/Volumes/Promise Disk/data_analysis/troubleshooting/simSWOT/{phase}/{today}/cg-troubleshoot_simSWOT-{phase}_{region}_{cyclenum}_{passnum}{timemean_str}.nc"
        if os.path.exists(filename):
            os.remove(filename)
        ds_out.to_netcdf(filename, engine="netcdf4")

        print(f"File saved as: {filename}")

# run SWOT fast and science
def run_SWOT():

    science_datemin = "2023-07-26"
    science_datemax = "2026-03-31"
    fast_datemin = "2023-03-28"
    fast_datemax = "2023-07-10"

    science_dates = [np.datetime_as_string(x, unit='D').replace("-", "") for x in np.arange(np.datetime64(science_datemin), np.datetime64(science_datemax), np.timedelta64(1, "D"))]

    fast_dates = [np.datetime_as_string(x, unit='D').replace("-", "") for x in np.arange(np.datetime64(fast_datemin), np.datetime64(fast_datemax), np.timedelta64(1, "D"))]

    # for phase in ["fast_phase", "science_phase"]:
    for phase in ["science_phase"]:
        if phase == "fast_phase":
            dates = fast_dates
        else:
            dates = science_dates

        for date in dates:
            print(f"Processing SWOT {phase} dataset for date: {date}")
            reproc_files = glob.glob("/Volumes/Promise Disk/data/validated_swot/SWOT_L3_LR_SSH/SWOT_L3_LR_SSH_3.0/reproc/*/*.nc")
            if phase == "science_phase":
                forward_files = glob.glob("/Volumes/Promise Disk/data/validated_swot/SWOT_L3_LR_SSH/SWOT_L3_LR_SSH_3.0/forward/*/*.nc")
            all_file_paths = reproc_files
            if phase == "science_phase":
                all_file_paths += forward_files

            # check if any of the file paths contain the date, if not, skip to next date
            # sample file format is: SWOT_L3_LR_SSH_Expert_032_111_20250501T231025_20250502T000151_v3.0.nc where in this case the date is 20250501
            if any(date in file_path for file_path in all_file_paths):
                file_paths = [file_path for file_path in all_file_paths if date in file_path]
            else:
                print(f"No files found for date {date} in SWOT {phase} dataset. Skipping.")
                # print a sample of the file paths for debugging
                print(f"Sample file paths for SWOT {phase} dataset: {all_file_paths[0]}")
                continue
            
            ds = xsfuncs.load_and_pad_swath_datasets(
                file_paths=file_paths,
                variables=[
                    "time",
                    "ugos_filtered",
                    "vgos_filtered",
                ],
                line_dim="num_lines",
                concat_dim="swath_num",
                pass_attr="GET",
            )

            # Filter by latitude and longitude
            lat_indexer = ((ds["latitude"] >= lat_south) & (ds["latitude"] <= lat_north)).compute()
            lon_indexer = ((ds["longitude"] <= lon_east) & (ds["longitude"] >= lon_west)).compute()
            ds = ds.where(lat_indexer & lon_indexer, drop=True)

            if len(ds["swath_num"]) == 0 or len(ds["num_lines"]) == 0 or len(ds["num_pixels"]) == 0:
                print(f"No swaths found for date {date} in SWOT {phase} dataset after filtering by latitude and longitude. Skipping.")
                continue

            print("Filtered SWOT dataset by latitude and longitude")

            # Determine if satellite swath leans toward the northeast or northwest
            correlation = xr.corr(ds["latitude"], ds["longitude"], dim=["num_lines", "num_pixels"])
            ds["direction"] = xr.where(correlation >= 0, "northeast", "southwest")
            direction = ds["direction"].copy()  # preserve direction variable for later use

            reverse = ds["direction"] == "southwest"

            n_lines = ds.sizes["num_lines"]
            n_pixels = ds.sizes["num_pixels"]

            line_idx = xr.DataArray(np.arange(n_lines), dims="num_lines")
            pix_idx  = xr.DataArray(np.arange(n_pixels), dims="num_pixels")

            line_idx = xr.where(reverse, line_idx[::-1], line_idx)
            pix_idx  = xr.where(reverse, pix_idx[::-1], pix_idx)

            ds = ds.isel(
                num_lines=line_idx,
                num_pixels=pix_idx,
            )

            # drop direction variable to work with CG function
            ds = ds.drop_vars("direction")

            print("Reoriented SWOT dataset to have swaths lean toward the northeast")

            swot_dx = 2000

            sizes = np.logspace(0, 2.5, 50)

            print(f"Computing CG terms for SWOT dataset with dimensions: {ds.sizes}.")
            ds_cg_list = [
                xsfuncs.coarse_grain(
                    ds.isel(swath_num=i),
                    filter="astropy",
                    uvar="ugos_filtered",
                    vvar="vgos_filtered",
                    xvar='num_pixels',
                    yvar='num_lines',
                    qvar=None,
                    dx=swot_dx,
                    dy=swot_dx,
                    kwargs={"kernel": Tophat2DKernel(s), "fill_value": np.nan},
                    return_all_terms=True,
                )
                for s in sizes
                for i in range(len(ds['swath_num']))
            ]

            print("Computed all CG terms for SWOT dataset")

            # concatenate flat list -> (size, swath_num, ...)
            n_size = len(sizes)
            n_swath = ds.sizes['swath_num']

            ds_cg = xr.concat(
                [
                    xr.concat(
                        ds_cg_list[k * n_swath : (k + 1) * n_swath],
                        dim=xr.IndexVariable("swath_num", ds["swath_num"].values),
                    )
                    for k in range(n_size)
                ],
                dim=xr.IndexVariable("size", sizes),
            )

            print("Combined all CG terms into a single xarray dataset for SWOT dataset")

            ds_cg = ds_cg.assign_coords(direction=direction)

            # export the dataset to a netCDF file

            ## check if file exists, if so, delete it
            if os.path.exists(f"/Volumes/Promise Disk/data_analysis/troubleshooting/SWOT/{phase}/cg-troubleshoot_SWOT-{phase}_{region}_{date}.nc"):
                os.remove(f"/Volumes/Promise Disk/data_analysis/troubleshooting/SWOT/{phase}/cg-troubleshoot_SWOT-{phase}_{region}_{date}.nc")
            ds_cg.to_netcdf(f"/Volumes/Promise Disk/data_analysis/troubleshooting/SWOT/{phase}/cg-troubleshoot_SWOT-{phase}_{region}_{date}.nc", engine="netcdf4")


# ACC
# lat_north = -53
# lat_south = -57.5
# lon_east = 158
# lon_west = 148
# region = "acc"
# region_name = "ACC_SMST"

# NW Pacific
lat_north = 23
lat_south = 19
lon_east = 137
lon_west = 132
region = "nwpacific"
file_title = "NWPacific"

cycles = [f"{x:03d}" for x in range(1,19) ]
passes = [f"{x:03d}" for x in range(1,584) ]

today = "2026-10-07"
run_new = False
remove_timemean = True
timemean_str = "_timemean-removed" if remove_timemean else ""
simSWOT = False

if simSWOT:
    for cyclenum in cycles:
        for passnum in passes:

            if not run_new:
                if os.path.exists(f"/Volumes/Promise Disk/data_analysis/troubleshooting/simSWOT/science_phase/{today}/cg-troubleshoot_simSWOT-science_phase_{region}_{cyclenum}_{passnum}{timemean_str}.nc"):
                    continue
                else:
                    run_simSWOT(cyclenum,passnum,region,file_title,today,remove_timemean)
            else:
                run_simSWOT(cyclenum,passnum,region,file_title,today,remove_timemean)


# create list of dates from 2012-01-01 to 2012-02-01 in format YYYYMMDD
datemin = "2011-11-13"
datemax = "2012-11-11"
dates = [np.datetime_as_string(x, unit='D').replace("-", "") for x in np.arange(np.datetime64(datemin), np.datetime64(datemax), np.timedelta64(1, "D"))]

today = "2026-10-07"
run_new = False
remove_timemean = True
timemean_str = "_timemean-removed" if remove_timemean else ""
mitgcm = True

if mitgcm:
    if remove_timemean:
        # Load all files matching the filepath pattern into a single xarray dataset
        filepaths = glob.glob(f"/Volumes/Promise Disk/data/mitgcm/{region}_data/{region}_all/*.nc")
        mitgcm_timemean_ds = xr.open_mfdataset(filepaths, combine='by_coords', data_vars='all', compat='no_conflicts')

        # Calculate time mean of Eta
        mitgcm_timemean_ds = mitgcm_timemean_ds['Eta'].mean(dim='time')
    else:
        mitgcm_timemean_ds = None

    for date in dates:
        if not run_new:
            if os.path.exists(f"/Volumes/Promise Disk/data_analysis/troubleshooting/MITgcm/{today}/cg-troubleshoot_MITgcm_{region}_{date}{timemean_str}.nc"):
                continue
            else:
                run_mitgcm(date, region, file_title, today, mitgcm_timemean_ds)
        else:
            run_mitgcm(date, region, file_title, today, mitgcm_timemean_ds)
