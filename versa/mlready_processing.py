import click

import pandas as pd
import numpy as np
from tqdm import tqdm

from versa.utils.data_handling import format_ltst_time_str
from versa.utils.init_logger import get_logger
from versa.utils.mlprep import compute_vortex_relative_dust_budget

logger = get_logger()

SCLK_FINAL_GT_DATA = 674883874  # SCLK time corresponding to last time for which we have Jackson 2022 labels
#183 sec is longest duration FWHM value for vortex. Mean is 41 sec

def mlready_processing(compiled_meda_save_fpath, vortex_detections_fpath, ml_ready_output_fpath,
                       vortex_detections_output_fpath, pre_fwhm_trigger_len=60, nrows=None):
    """Load preprocessed MEDA and vortex data and compile into ML ready dataset"""    

    ###########################################
    # Read in vortex detections, add in a MEDA-like time string
    vortex_detections = pd.read_csv(vortex_detections_fpath, sep='\s+')  # Delimit on whitespace
    vortex_detections = vortex_detections.astype({'SOL': int, 'HR': int, 'MN': int})

    vortex_detections['meda_format_time'] = \
        vortex_detections.apply(lambda row: format_ltst_time_str(row['SOL'], row['HR'], row['MN'], row['SEC']), axis=1)

    ###########################################
    # Read MEDA data add sclk values to vortex detections 

    logger.info('Loading MEDA and vortex datasets...')
    raw_meda_df = pd.read_csv(compiled_meda_save_fpath, nrows=nrows)

    vortex_detections_sclk = []
    vortex_detections_sclk_errors = []

    # Find SCLK times corresponding to known vortices. Add to vortex_detections dataframe
    logger.info('Beginning processing...')
    for vi, vortex_time_str in tqdm(enumerate(vortex_detections['meda_format_time']), 
                                    total=len(vortex_detections), desc='Adding SCLK to vortex detections'):

        # Find times in MEDA LTST that match the vortex
        matches = raw_meda_df[raw_meda_df['LTST']==vortex_time_str]

        # For each match, pull out the SCLK value and add it to the vortex detection list
        if len(matches) == 1: 
            vortex_detections_sclk.append(matches.iloc[0]['SCLK'])
        elif len(matches) < 1:
            logger.error(f'\nNo matches found for {vortex_time_str}')
            vortex_detections_sclk.append(None)
            vortex_detections_sclk_errors.append((vi, vortex_time_str))
            continue
        else:
            logger.warning(f'\nFound {len(matches)} LTST matches but expected one. Using earlier index from below:\n{matches}') 
            vortex_detections_sclk_errors.append((vi, vortex_time_str))
            vortex_detections_sclk.append(matches.iloc[0]['SCLK'])

    logger.warning(f'Vortex times that weren\'t cleanly matched:\n{vortex_detections_sclk_errors}')  

    # Add vortex detections as a column, save out
    vortex_detections['SCLK'] = vortex_detections_sclk
    
    # Add relative dust budget
    vortex_detections['relative_dust_budget'] = compute_vortex_relative_dust_budget(vortex_detections)

    vortex_detections.to_csv(vortex_detections_output_fpath, index=False)
    logger.info('Augmented vortex detection data saved to: %s', vortex_detections_output_fpath)  

    ########################################
    # Add ground truth labels to full time series trace

    # Set SCLK as index, use NA vals initially, then False for all times analyzed by Jackson, 2022
    meda_df = raw_meda_df.set_index('SCLK')
    meda_df['gt_fwhm'] = pd.NA
    meda_df['gt_vortex_ind'] = pd.NA
    meda_df['gt_detection_win'] = pd.NA
    meda_df.loc[meda_df.index <= SCLK_FINAL_GT_DATA, 'gt_fwhm'] = False
    meda_df.loc[meda_df.index <= SCLK_FINAL_GT_DATA, 'gt_4xfwhm'] = False
    meda_df.loc[meda_df.index <= SCLK_FINAL_GT_DATA, 'gt_detection_win'] = False

    # Now loop through known detections, extract duration, and set label for those SCLK vals to True
    for vi, (det_dur, det_sclk) in enumerate(vortex_detections.loc[:, ['DUR', 'SCLK']].to_numpy()):
        half_win = det_dur / 2
        double_win = det_dur * 2

        # Conservatively set FWHM start/end 
        fwhm_start = np.ceil(det_sclk - half_win)
        fwhm_end = np.floor(det_sclk + half_win)
        fwhm_mask = np.logical_and(fwhm_start <= meda_df.index, meda_df.index < fwhm_end)

        # Conservatively set 2x before/after FWHM, which should include any aspect of a vortex
        double_fwhm_start = np.ceil(det_sclk - double_win)
        double_fwhm_end = np.floor(det_sclk + double_win)
        double_fwhm_mask = np.logical_and(double_fwhm_start <= meda_df.index, meda_df.index < double_fwhm_end)
        
        # Conservatively set detection window, which is when the algorithm should trigger
        det_start = fwhm_start - pre_fwhm_trigger_len
        det_end = fwhm_start  # Want detection to trigger by the start of the FWHM window
        det_mask = np.logical_and(det_start <= meda_df.index, meda_df.index < det_end)
 
        meda_df.loc[fwhm_mask, 'gt_fwhm'] = True
        meda_df.loc[double_fwhm_mask, 'gt_4xfwhm'] = True
        meda_df.loc[fwhm_mask, 'gt_vortex_ind'] = vi
        meda_df.loc[det_mask, 'gt_detection_win'] = True

    #############################
    # Add 500 step moving average for each continuous segment. (Don't want MA calculation to span signal breaks)
    logger.info('Adding moving average...')
    meda_df['PRESSURE_MA_500'] = pd.NA
    
    # Identify discontinuities and assign a temporary segment ID
    meda_df['SCLK_diff'] = meda_df.index.diff()
    discontinuities = meda_df['SCLK_diff'] > 1
    meda_df['segment'] = discontinuities.cumsum()
    logger.info(f'Found {meda_df["segment"].nunique()} discontinuous segments.')
    
    # Apply rolling mean to each segment independently
    meda_df['PRESSURE_MA_500'] = meda_df.groupby('segment')['PRESSURE'].transform(
        lambda x: x.rolling(window=500, min_periods=1).mean().round(decimals=2))
    
    # Drop temporary columns
    meda_df = meda_df.drop(columns=['SCLK_diff', 'segment'])
    logger.info('Rolling mean added to MEDA data.')

    ########################################
    # Drop superfluous info and save to disk
    meda_df = meda_df.drop(columns=['LTST'])
    meda_df.to_csv(ml_ready_output_fpath)
    logger.info('ML-ready data saved to: %s', ml_ready_output_fpath)


@click.command()
@click.option('--compiled_meda_save_fpath', type=click.Path(exists=True), required=True, help="Path to the CSV file containing MEDA data.")
@click.option('--vortex_detections_fpath', type=click.Path(exists=True), required=True, help="Path to the txt file vortices identified in Jackson 2022.")
@click.option('--ml_ready_output_fpath', type=click.Path(writable=True), required=True, help="Filepath to write out the ML Ready data CSV")
@click.option('--vortex_detections_output_fpath', type=click.Path(writable=True), required=True, help="Filepath to write out the vortex detections CSV")
@click.option('--pre_fwhm_trigger_len', type=int, required=False, default=60, help="Number of seconds before FWHM start that counts as a detection.")
@click.option('--nrows_meda', type=int, required=False, default=None, help="Number of rows to load from MEDA data.")
def cli(compiled_meda_save_fpath, vortex_detections_fpath, ml_ready_output_fpath, 
        vortex_detections_output_fpath, pre_fwhm_trigger_len, nrows_meda):
    mlready_processing(compiled_meda_save_fpath, vortex_detections_fpath, 
                       ml_ready_output_fpath, vortex_detections_output_fpath, 
                       pre_fwhm_trigger_len, nrows_meda)

if __name__ == '__main__':
    cli()