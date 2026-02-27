#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.ticker as ticker
import os, re, sys
from scipy.optimize import curve_fit
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)    
from INIT.config import get_common_run_inputs

# -----------------------------------------------------
# Handling user inputs
# -----------------------------------------------------
selected_run_type, selected_beam_pass, beam_prefix, selected_target_shortname, selected_target_titlename, selected_target_A, selected_target_Z = get_common_run_inputs()

# -----------------------------------------------------
# Files
# -----------------------------------------------------
base_dir = f"../MAKE_csvs/{selected_target_shortname.upper()}"

if selected_beam_pass == 4:
    print(f"Assumed to be running on SHMS H(e,e') setting!  Confirm this is true!")
    variables = ["P_gtr_dp", "P_gtr_ph", "P_gtr_th", "P_kin_Q2", "P_kin_x_bj", "P_kin_W", "P_gtr_p", "P_gtr_y", "P_gtr_th", "P_gtr_ph", "P_dc_x_fp", "P_dc_xp_fp", "P_dc_y_fp", "P_dc_yp_fp", "W_recon"]

elif selected_beam_pass == 1:
    print(f"Assumed to be running on HMS H(e,e') setting!  Confirm this is true!")
    variables = ["H_gtr_dp", "H_gtr_ph", "H_gtr_th", "H_kin_Q2", "H_kin_x_bj", "H_kin_W", "H_gtr_p", "H_gtr_y", "H_gtr_th", "H_gtr_ph", "H_dc_x_fp", "H_dc_xp_fp", "H_dc_y_fp", "H_dc_yp_fp", "W_recon"]
    

pdf_output = f"PDFs/DATA_to_MC_{selected_run_type}_{selected_beam_pass}pass_{selected_target_shortname}.pdf"
pp = PdfPages(pdf_output)
    
# -----------------------------------------------------
# Loop over variables and produce figures for ALL targets
# -----------------------------------------------------
if selected_target_shortname in {"c", "cu", "al", "ld2", "lh2"}:
    if selected_beam_pass == "4":
        ordered_variables = ["W_recon", "P_kin_W", "P_gtr_y"]
    if selected_beam_pass == "1":
        print(f"test")
        ordered_variables = ["W_recon", "H_kin_W", "H_gtr_y"]
        
    if selected_target_shortname in {"ld2", "lh2"}:
        dummy_dir = f"../MAKE_csvs/DUMMY"
    
    for var in ordered_variables:
        histo_filepath = f"{base_dir}/{selected_run_type}_{selected_beam_pass}pass_{selected_target_shortname}_{var}_histo.csv"
        err_filepath   = f"{base_dir}/{selected_run_type}_{selected_beam_pass}pass_{selected_target_shortname}_{var}_err.csv"
        if selected_target_shortname in {"ld2", "lh2"}:
            dummy_histo_filepath = f"{dummy_dir}/{selected_run_type}_{selected_beam_pass}pass_dummy_{var}_{selected_target_shortname}_histo.csv"
            dummy_err_filepath   = f"{dummy_dir}/{selected_run_type}_{selected_beam_pass}pass_dummy_{var}_{selected_target_shortname}_err.csv"

        df_yield = pd.read_csv(histo_filepath)
        df_err = pd.read_csv(err_filepath)
        if selected_target_shortname in {"ld2", "lh2"}:
            df_yield_dummy = pd.read_csv(dummy_histo_filepath)
            df_err_dummy = pd.read_csv(dummy_err_filepath)
        
        runinfo_cols = ['runnum','charge','polarity']
        bin_cols = [c for c in df_yield.columns if c not in runinfo_cols]
        if selected_target_shortname in {"ld2", "lh2"}:
            bin_cols_dummy = [c for c in df_yield_dummy.columns if c not in runinfo_cols]

        # Masks
        elec_mask = df_yield['polarity'] == '-'
        pos_mask = df_yield['polarity'] == '+'
        if selected_target_shortname in {"ld2", "lh2"}:
            elec_mask_dummy = df_yield_dummy['polarity'] == '-'
            pos_mask_dummy = df_yield_dummy['polarity'] == '+'

        
        # Charge Normalization
        charge_norm_elec = 0.0
        if np.nansum(df_yield.loc[elec_mask, 'charge']) > 0:
            charge_norm_elec = 1000 / df_yield.loc[elec_mask, 'charge'].sum()
            df_yield.loc[elec_mask, bin_cols] *= charge_norm_elec
            df_err.loc[elec_mask, bin_cols] *= charge_norm_elec
        
        charge_norm_pos = 0.0
        if np.nansum(df_yield.loc[pos_mask, 'charge']) > 0:
            charge_norm_pos  = 1000 / df_yield.loc[pos_mask , 'charge'].sum()
            df_yield.loc[pos_mask , bin_cols] *= charge_norm_pos
            df_err.loc[pos_mask , bin_cols] *= charge_norm_pos
            
        if selected_target_shortname in {"ld2", "lh2"}:
            charge_norm_elec_dummy = 0.0
            if np.nansum(df_yield_dummy.loc[elec_mask_dummy, 'charge']) > 0:
                charge_norm_elec_dummy = 1000 / df_yield_dummy.loc[elec_mask_dummy, 'charge'].sum()
                df_yield_dummy.loc[elec_mask_dummy, bin_cols_dummy] *= charge_norm_elec_dummy
                df_err_dummy.loc[elec_mask_dummy, bin_cols_dummy] *= charge_norm_elec_dummy

            charge_norm_pos_dummy = 0.0
            if np.nansum(df_yield_dummy.loc[pos_mask_dummy, 'charge']) > 0:
                charge_norm_pos_dummy = 1000 / df_yield_dummy.loc[pos_mask_dummy, 'charge'].sum()
                df_yield_dummy.loc[pos_mask_dummy, bin_cols_dummy] *= charge_norm_pos_dummy
                df_err_dummy.loc[pos_mask_dummy, bin_cols_dummy] *= charge_norm_pos_dummy
        
        # Sum Normalized Yields
        Yield_elec = np.zeros(len(bin_cols))
        if np.nansum(df_yield.loc[elec_mask, bin_cols]) > 0:
            Yield_elec = df_yield.loc[elec_mask, bin_cols].astype(float).sum(axis=0).values
            
        Yield_pos = np.zeros(len(bin_cols))
        if np.nansum(df_yield.loc[pos_mask, bin_cols]) > 0:
            Yield_pos = df_yield.loc[pos_mask , bin_cols].astype(float).sum(axis=0).values
            
        if selected_target_shortname in {"ld2", "lh2"}:
            Yield_elec_dummy = np.zeros(len(bin_cols_dummy))
            if np.nansum(df_yield_dummy.loc[elec_mask_dummy, bin_cols_dummy]) > 0:
                Yield_elec_dummy = df_yield_dummy.loc[elec_mask_dummy, bin_cols_dummy].astype(float).sum(axis=0).values
            
            Yield_pos_dummy = np.zeros(len(bin_cols_dummy))
            if np.nansum(df_yield_dummy.loc[pos_mask_dummy, bin_cols_dummy]) > 0:
                Yield_pos_dummy = df_yield_dummy.loc[pos_mask_dummy, bin_cols_dummy].astype(float).sum(axis=0).values

        # Error Propagation
        Err_elec = np.zeros(len(bin_cols))
        if np.nansum(df_err.loc[elec_mask, bin_cols]) > 0:
            Err_elec = np.sqrt(np.sum(df_err.loc[elec_mask, bin_cols].astype(float).values**2, axis=0))
            
        Err_pos = np.zeros(len(bin_cols))
        if np.nansum(df_err.loc[pos_mask, bin_cols]) > 0:    
            Err_pos  = np.sqrt(np.sum(df_err.loc[pos_mask , bin_cols].astype(float).values**2, axis=0))

        if selected_target_shortname in {"ld2", "lh2"}:
            Err_elec_dummy = np.zeros(len(bin_cols_dummy))
            if np.nansum(df_err_dummy.loc[elec_mask_dummy, bin_cols_dummy]) > 0:
                Err_elec_dummy = np.sqrt(np.sum(df_err_dummy.loc[elec_mask_dummy, bin_cols_dummy].astype(float).values**2, axis=0))
            
            Err_pos_dummy = np.zeros(len(bin_cols_dummy))
            if np.nansum(df_err_dummy.loc[pos_mask_dummy, bin_cols_dummy]) > 0:    
                Err_pos_dummy  = np.sqrt(np.sum(df_err_dummy.loc[pos_mask_dummy , bin_cols_dummy].astype(float).values**2, axis=0))                      
            
        # Positron and Dummy Subtraction
        if selected_target_shortname in {"c", "cu", "al"}:
            Yield_sub = Yield_elec - Yield_pos
            Err_sub   = np.sqrt(Err_elec**2 + Err_pos**2)
        if selected_target_shortname in {"ld2", "lh2"}:
            Yield_sub = Yield_elec - Yield_pos - Yield_elec_dummy + Yield_pos_dummy
            Err_sub = np.sqrt(Err_elec**2 + Err_pos**2 + Err_elec_dummy**2 + Err_pos_dummy**2)
        
        # Ratio = Data/Dummy
        ratio = np.divide(Yield_elec_dummy, Yield_elec, out=np.full_like(Yield_sub, np.nan), where=(Yield_elec > 0))
        ratio_err = np.full_like(ratio, np.nan)

        good = (Yield_elec_dummy > 0) & (Yield_elec > 0)
        ratio_err[good] = ratio[good] * np.sqrt((Err_elec_dummy[good] / Yield_elec_dummy[good])**2 + (Err_elec[good] / Yield_elec[good])**2)

        # Bin centers
        bin_centers = np.array([float(cols) for cols in bin_cols])

        # Saving binned yield ratios to output CSV
        output_dir = f"{selected_target_shortname.upper()}"
        output_filepath = f"{output_dir}/DATA_to_MC_{selected_run_type}_{selected_beam_pass}pass_{selected_target_shortname}_{var}.csv"
        os.makedirs(output_dir, exist_ok=True)

        df_output = pd.DataFrame({
            "bin_center": np.round(bin_centers, 4),
            "Yield_sub": Yield_sub,
            "Err_sub": Err_sub,
            "ratio": ratio,
            "ratio_err": ratio_err
        })

        df_output.to_csv(output_filepath, index=False)
        print(f"Saved binned yield CSV → {output_filepath}")

        # -------------------------
        # Gaussian fitting stuff
        # -------------------------
        if selected_beam_pass == "1":
            peak_lower = -1.6
            peak_upper = 1.8
        elif selected_beam_pass == "4":
            peak_lower = -0.96
            peak_upper = 1.1
            
        fit_width = 0.35
        
        def gaussian(x, amp, mean, sigma):
            return amp * np.exp(-(x - mean)**2 / (2 * sigma**2))

        def fit_peak(x, y, peak_center, fit_width):
            window_mask = (x > peak_center - fit_width) & (x < peak_center + fit_width) & np.isfinite(y)

            x_window = x[window_mask]
            y_window = y[window_mask]

            if len(y_window) < 5:
                print("LOW STATS CHECK 1")
                return np.nan, np.nan, np.nan

            local_max = np.max(y_window)
            top_mask = y_window > 0.5 * local_max

            x_fit = x_window[top_mask]
            y_fit = y_window[top_mask]

            if len(y_fit) <  5:
                print("LOW STATS CHECK 2")
                return np.nan, np.nan, np.nan

            amp_guess = local_max
            mean_guess = x_fit[np.argmax(y_fit)]
            sigma_guess = fit_width / 4

            try:
                popt, _ = curve_fit(gaussian,x_fit,y_fit,p0=[amp_guess, mean_guess, sigma_guess],
                                    bounds=([0, peak_center - fit_width, 0],
                                            [np.inf, peak_center + fit_width, fit_width]))
                amp_fit, mean_fit, sigma_fit = popt
                return amp_fit, mean_fit, sigma_fit

            except Exception:
                return np.nan, np.nan, np.nan

        # -------------------------
        # Plotting
        # -------------------------
        valid = (np.isfinite(Yield_sub) & np.isfinite(Yield_elec_dummy) & np.isfinite(ratio))
        
        fig, (ax_top, ax_bot) = plt.subplots(2,1,figsize=(8.5,11/2), gridspec_kw={'height_ratios':[4,1]}, sharex=True)

        # Super cool very awesome
        bin_centers = np.array([float(c) for c in bin_cols])
        
        amp1_e, mean1_e, sigma1_e = fit_peak(bin_centers, Yield_elec, peak_lower, fit_width)
        amp2_e, mean2_e, sigma2_e = fit_peak(bin_centers, Yield_elec, peak_upper, fit_width)
        amp1_d, mean1_d, sigma1_d = fit_peak(bin_centers, Yield_elec_dummy, peak_lower, fit_width)
        amp2_d, mean2_d, sigma2_d = fit_peak(bin_centers, Yield_elec_dummy, peak_upper, fit_width)

        ax_top.errorbar(bin_centers, Yield_sub, yerr=Err_sub, fmt='o', markersize=3, color='navy',label=f"Data - Dummy: {np.nansum(Yield_sub):.2f}")
        ax_top.errorbar(bin_centers, Yield_elec, yerr=Err_elec, fmt='o', markersize=3, color='darkorange',label=f"Data yield: {np.nansum(Yield_elec):.2f}")
        ax_top.errorbar(bin_centers, Yield_elec_dummy, yerr=Err_elec_dummy, fmt='o', markersize=3, color='red',label=f"Dummy yield: {np.nansum(Yield_elec_dummy):.2f}")
        x_dense_lower = np.linspace(peak_lower - fit_width,peak_lower + fit_width, 400)

        x_dense_upper = np.linspace(peak_upper - fit_width,peak_upper + fit_width, 400)

        if not np.isnan(mean1_e) & np.isnan(mean2_e):
            ax_top.plot(x_dense_lower, gaussian(x_dense_lower, amp1_e, mean1_e, sigma1_e),color='darkorange', linestyle='--', label=f"Data peaks: {mean1_e:.3f}, {mean2_e:.3f}")
            ax_top.plot(x_dense_upper, gaussian(x_dense_upper, amp2_e, mean2_e, sigma2_e),color='darkorange', linestyle='--')

        if not np.isnan(mean1_d) & np.isnan(mean2_d):
            ax_top.plot(x_dense_lower, gaussian(x_dense_lower, amp1_d, mean1_d, sigma1_d),color='red', linestyle='--', label=f"Dummy peaks: {mean1_d:.3f}, {mean2_d:.3f}")
            ax_top.plot(x_dense_upper, gaussian(x_dense_upper, amp2_d, mean2_d, sigma2_d),color='red', linestyle='--')
            
        ax_top.set_ylabel("Charge-Normalized Weighted Counts")
        ax_top.set_title(f"{selected_run_type.upper()} {selected_beam_pass}Pass {selected_target_titlename} {var}: Data to Dummy")
        ax_top.grid()
        ax_top.legend(fontsize="small")

        ax_bot.errorbar(bin_centers[valid], ratio[valid], yerr=ratio_err[valid], fmt='o', markersize=3, color='darkmagenta',label='Dummy/Data Ratio')
        ax_bot.set_ylabel("Dummy/Data")
        ax_bot.set_xlabel(var)
        ax_bot.set_ylim(-1, 4)
        ax_bot.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        ax_bot.grid()

        fig.tight_layout()
        fig.subplots_adjust(top=0.93, bottom=0.12, hspace=0.05)
        pp.savefig(fig)
        plt.close(fig)

    pp.close()
    print(f"\nSaved PDF → {pdf_output}")
    exit(1)

# -----------------------------------------------------
# Exception for other types (HEE, HEEP, Optics, HOLE)
# -----------------------------------------------------
else:
    print(f"\nTarget {selected_target_shortname} not currently supported by this script.")
    exit(1)
