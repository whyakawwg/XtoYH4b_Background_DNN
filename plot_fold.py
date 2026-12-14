import warnings
warnings.filterwarnings("ignore", message="The value of the smallest subnormal")
import sys
sys.path.append("/data/dust/user/wanghaoy/XtoYH4b/XtoYH4b_Background_DNN")
import fold_functions_ptcut
from fold_functions_ptcut import get_hist_with_total_error, get_fold_hists, get_split_fold_hists, get_fold_errors, check_4b_2b_errors, calculate_error_from_histograms, get_lumi

import ROOT
import numpy as np
import matplotlib.pyplot as plt
import mplhep as hep
import argparse
import os


def get_label_name(var):
    """
    Returns a formatted label string for a given variable name.
    Explicitly mentions b-tag ordering to avoid confusion with pT ordering.
    """
    njets = 4 

    sort_label = " (ordered by b-tag)" 

    for i in range(1, njets + 1):
        if var == f"JetAK4_mass_{i}":
            return f"Jet {i} mass{sort_label}"
        
        if var == f"JetAK4_pt_{i}":
            return f"Jet {i} pt{sort_label}"
            
        if var == f"JetAK4_eta_{i}":
            return f"Jet {i} $\eta${sort_label}"
            
        if var == f"JetAK4_phi_{i}":
            return f"Jet {i} $\phi${sort_label}"

    # # Handle other variables if needed
    # if var == "Hcand_mass":
    #     return "Higgs Candidate Mass [GeV]"
        
    # Default return if no match
    return var


parser = argparse.ArgumentParser(description="")
parser.add_argument('--YEAR', default="2024", type=str, help="Which era?")
parser.add_argument('--isScaling', default=1, type=int, help = "Standard Scaling")
parser.add_argument('--isBalanceClass', default=1, type=int, help = "Balance class?")
parser.add_argument('--splitfraction', default=0.2, type=float, help = "Fraction of test data")
parser.add_argument('--Model', default="DNN", type=str, help = "Model for training")
parser.add_argument('--runType', default="test-only", choices=["test-only"], type=str, help = "test-only")
parser.add_argument('--TrainRegion', default="4b", choices=["4b", "3b"], type=str, help = "Region of training data? Select from: '4b', '3b'. Even test-only, need to specify train region for the model.")
parser.add_argument('--TestRegion', default=None, choices=[None, "4btest", "4bHiggsMW", "3btest", "3bHiggsMW"], type=str, help = "Rregion to run the test? Select from: '4btest', '4bHiggsMW', '3btest', '3bHiggsMW' or None if train-only.")
parser.add_argument('--isMC', default=0, type=int, help = "MC or Data? Data by default.")
parser.add_argument('--SpecificModelTest', default=None, type=str, help = "Input specific model path for testing.")
parser.add_argument('--MX', default=None, type=int, help="Signal X mass point for 4b evaluation plots.")
parser.add_argument('--MY', default=None, type=int, help="Signal Y mass point for 4b evaluation plots.")
parser.add_argument('--SplitIndex', default=None, type=int, choices=range(5), help="Selected 3b validation split: 0-4.")

parser.add_argument('--Nfold', default=None, type=int, help = "Specify fold number for training or testing.")

args = parser.parse_args()

n_folds = args.Nfold
year_label = args.YEAR

if (args.MX is None) != (args.MY is None):
    parser.error("--MX and --MY must be provided together.")
if args.MX is None:
    parser.error("--MX and --MY are required for evaluation plots.")

if args.TrainRegion == "3b":
    if args.SplitIndex is None:
        parser.error("--SplitIndex is required for 3b evaluation plots.")
    input_file = f"{args.TestRegion}_OnlyPhysical_SplitIndex{args.SplitIndex}_MX-{args.MX}_MY-{args.MY}.root"
    print(f"[INFO] 3b Mode: Using {input_file} with the 10-fold SplitIndex{args.SplitIndex} ensemble.")
    output_dir = f"Plots_Evaluation_3b_SplitIndex{args.SplitIndex}_fold{n_folds}_MX-{args.MX}_MY-{args.MY}"
else:
    input_file = f"{args.TestRegion}_OnlyPhysical_MX-{args.MX}_MY-{args.MY}.root"
    output_dir = f"Plots_Evaluation_fold{n_folds}_MX-{args.MX}_MY-{args.MY}"

os.makedirs(output_dir, exist_ok=True)

log_filename1 = os.path.join(output_dir, "chi2_results.txt")

log_filename2 = os.path.join(output_dir, "ratio_error.txt")

normalize = True

data_lumi = get_lumi(args.YEAR)
ratio_ylim = [0.5, 1.5]
# labels = ["4b", "2b", "2b_w"]
# labels = ["3b", "2b", "2b_w"]
labels = [f"{args.TrainRegion}", "2b", "2b_w"]


ROOT.gErrorIgnoreLevel = ROOT.kWarning

# Style
hep.style.use("CMS")

f = ROOT.TFile(input_file)
if not f:
    print(f"Error: Could not open {input_file}")
    exit()

vars_to_plot = ["MX", "MY", "MH", "Score", "Unrolled_MXMY",
                "n_jets_add", "HT_additional", "dR1_plot", "dR2_plot", 
                "JetAK4_pt_1", "JetAK4_pt_2", "JetAK4_pt_3", "JetAK4_pt_4", 
                "JetAK4_eta_1", "JetAK4_eta_2", "JetAK4_eta_3", "JetAK4_eta_4", 
                "JetAK4_phi_1", "JetAK4_phi_2", "JetAK4_phi_3", "JetAK4_phi_4", 
                "JetAK4_mass_1", "JetAK4_mass_2", "JetAK4_mass_3", "JetAK4_mass_4",
                "Hcand_1_pt", "Hcand_1_eta", "Hcand_1_phi", 
                "Hcand_2_pt", "Hcand_2_eta", "Hcand_2_phi", 
                "H1_b1b2_deta", "H1_b1b2_dphi", "H1_b1b2_dR",
                "H2_b1b2_deta", "H2_b1b2_dphi", "H2_b1b2_dR",
                "H1H2_pt", "H1H2_eta", "H1H2_phi", 
                "H1H2_deta", "H1H2_dphi", "H1H2_dR",
                "HT_4j"]

with open(log_filename1, "w") as f_log1:
    with open(log_filename2, "w") as f_log2:
        for var in vars_to_plot:
            edges, y_model, y_4b, y_2b, err_tot, scale_factor, chi2_val, chi2_2b, err_stat, err_sys, ratio_3b_2b, ratio_3b_2b_w, ratio_err_tot, ratio_err_stat, ratio_err_sys, err_stat_4b, pval_val, pval_2b = get_hist_with_total_error(
                f, var, n_folds, normalize=normalize, TrainRegion=args.TrainRegion,
                SplitIndex=args.SplitIndex
            )

            # The helper normalizes each histogram to unit area but returns a
            # probability per bin. Convert bin contents and absolute errors to
            # densities so variable-width bins are displayed correctly.
            bin_widths = np.diff(edges)
            if np.any(bin_widths <= 0):
                raise ValueError(f"Non-positive bin width found for {var}: {bin_widths}")

            h_2b_stat = f.Get(f"{var}_hist_2b_mean")
            if not h_2b_stat:
                raise ValueError(f"Unweighted 2b histogram not found for '{var}'")
            err_stat_2b = np.array([
                h_2b_stat.GetBinError(i) for i in range(1, h_2b_stat.GetNbinsX() + 1)
            ])
            if normalize and h_2b_stat.Integral() > 0:
                err_stat_2b /= h_2b_stat.Integral()

            y_model = y_model / bin_widths
            y_4b = y_4b / bin_widths
            y_2b = y_2b / bin_widths
            err_tot = err_tot / bin_widths
            err_stat = err_stat / bin_widths
            err_sys = err_sys / bin_widths
            err_stat_4b = err_stat_4b / bin_widths
            err_stat_2b = err_stat_2b / bin_widths
            # pval_val = pval_val / bin_widths
            # pval_2b = pval_2b / bin_widths

            result_line = (f"{var}: Chi2/NDF (w/ total err) = {chi2_val:.3f} | ")
            result_line += (f"Chi2/NDF (w/ stat err) = {chi2_2b:.3f} | ")
            result_line += (f"P-value (w/ total err) = {pval_val:.3g} | ")
            result_line += (f"P-value (w/ stat err) = {pval_2b:.3g}")
            f_log1.write(result_line + "\n")

            fig, (ax, rax) = plt.subplots(
                2, 1, 
                gridspec_kw=dict(height_ratios=[3, 1], hspace=0.1), 
                sharex=True,
                figsize=(10, 10)
            )

            hep.cms.label("Preliminary", data=True, lumi=data_lumi, com=13.6, year=year_label, ax=ax)

            hep.histplot(y_4b, bins=edges, ax=ax, color="orange", label=labels[0])
            hep.histplot(y_2b, bins=edges, ax=ax, color="red", label=labels[1])
            hep.histplot(y_model, bins=edges, ax=ax, color="blue", label=labels[2])
            
            band_low = y_model - err_tot
            band_high = y_model + err_tot
            band_low_step  = np.append(band_low, band_low[-1])
            band_high_step = np.append(band_high, band_high[-1])

            stat_low = y_model - err_stat
            stat_high = y_model + err_stat
            stat_low_step  = np.append(stat_low, stat_low[-1])
            stat_high_step = np.append(stat_high, stat_high[-1])
            
            ax.fill_between(edges, band_low_step, band_high_step, step='post', color='gray', alpha=0.3, label="Total Uncertainty")
            ax.fill_between(edges, stat_low_step, stat_high_step, step='post', facecolor='none', edgecolor='green', hatch='////', alpha=0.5, label="Statistical Uncertainty")

            if var in ["MY", "MX", "MH", "JetAK4_pt_1", "JetAK4_pt_2", "JetAK4_pt_3", "JetAK4_pt_4", "HT_additional", "Hcand_1_pt", "Hcand_2_pt", "Hcand_1_mass", "Hcand_2_mass", "HT_4j"]:
                ax.set_yscale("log")

            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylabel("Arbitrary units / bin width")

            x_centers = 0.5 * (edges[:-1] + edges[1:])
            rax.axhline(1.0, color='black', linestyle='--')
            
            ratio = np.divide(y_4b, y_model, out=np.zeros_like(y_4b), where=y_model > 0)
            r_raw = np.divide(y_4b, y_2b, out=np.zeros_like(y_4b), where=y_2b > 0)

            denom = np.where(y_model > 0, y_model, 1e-10)

            rel_err_tot   = err_tot / denom
            r_band_low  = np.append(1.0 - rel_err_tot, (1.0 - rel_err_tot)[-1])
            r_band_high = np.append(1.0 + rel_err_tot,   (1.0 + rel_err_tot)[-1])

            rel_err_stat   = err_stat / denom
            r_band_stat_low  = np.append(1.0 - rel_err_stat, (1.0 - rel_err_stat)[-1])
            r_band_stat_high = np.append(1.0 + rel_err_stat,   (1.0 + rel_err_stat)[-1])
            rel_err_sys = err_sys / denom

            ratio_err_4b2b = np.sqrt(
                np.divide(err_stat_4b, y_2b, out=np.zeros_like(err_stat_4b), where=y_2b > 0)**2
                + np.divide(y_4b * err_stat_2b, y_2b**2,
                            out=np.zeros_like(y_4b), where=y_2b > 0)**2
            )
            ratio_err_4b2b_w = np.sqrt(
                np.divide(err_stat_4b, y_model, out=np.zeros_like(err_stat_4b), where=y_model > 0)**2
                + np.divide(y_4b * err_stat, y_model**2,
                            out=np.zeros_like(y_4b), where=y_model > 0)**2
            )


            rax.fill_between(edges, r_band_low, r_band_high, step='post', color='gray', alpha=0.3)
            rax.errorbar(x_centers, r_raw, yerr=ratio_err_4b2b, fmt='o', color='red', label=rf"{labels[0]}/{labels[1]} $\frac{{\chi^2}}{{NDF}}={chi2_2b:.2f}$, $p={pval_2b:.2e}$")
            rax.errorbar(x_centers, ratio, yerr=ratio_err_4b2b_w, fmt='o', color='blue', label=rf"{labels[0]}/{labels[2]} $\frac{{\chi^2}}{{NDF}}={chi2_val:.2f}$, $p={pval_val:.2e}$")
            rax.fill_between(edges, r_band_stat_low, r_band_stat_high, step='post', facecolor='none', edgecolor='green', hatch='////', alpha=0.5)

            rax.set_ylim(0.5, 1.5)
            rax.set_ylabel("Ratio")
            
            rax.set_xlabel(get_label_name(var))

            handles_ax, labels_ax = ax.get_legend_handles_labels()
            handles_rax, labels_rax = rax.get_legend_handles_labels()
            ax.legend(handles_ax + handles_rax, labels_ax + labels_rax, loc='best', ncol=1, fontsize='x-small')

            plt.savefig(f"{output_dir}/{var}_{args.TestRegion}_evaluation.png", dpi=300, bbox_inches="tight")
            plt.savefig(f"{output_dir}/{var}_{args.TestRegion}_evaluation.pdf", bbox_inches="tight")

            if var in ["MX", "MY"]:
                rax.set_xscale("log")
                plt.savefig(f"{output_dir}/{var}_{args.TestRegion}_evaluation_logx.png", dpi=300, bbox_inches="tight")
                plt.savefig(f"{output_dir}/{var}_{args.TestRegion}_evaluation_logx.pdf", bbox_inches="tight")

            plt.close()

            if var == "Score":
                if args.TrainRegion == "3b":
                    folds_y = get_split_fold_hists(
                        f, var, n_splits=5, n_folds=n_folds,
                        scale_factor=scale_factor, SplitIndex=args.SplitIndex
                    )
                    color_list = ["yellow" for _ in range(n_folds)]
                    line_alpha = 0.3
                    line_width = 0.5
                else:
                    folds_y = get_fold_hists(f, var, n_folds, scale_factor=scale_factor)
                    if n_folds == 10:
                        color_list = ["darkred", "chocolate", "darkorange", "olivedrab", "indigo", "teal", "slateblue", "crimson", "darkgreen", "saddlebrown"]
                    elif n_folds == 5:
                        color_list = ["darkred", "darkorange", "olivedrab", "indigo", "teal"]
                    line_alpha = 0.7
                    line_width = 1

                folds_y = [y_fold / bin_widths for y_fold in folds_y]

                fig5, (ax5w, rax5w) = plt.subplots(
                    2, 1,
                    gridspec_kw=dict(height_ratios=[3, 1], hspace=0.1), 
                    sharex=True,
                    figsize=(10, 10)
                )
                
                hep.cms.label("Preliminary", data=True, lumi=data_lumi, com=13.6, year=year_label, ax=ax5w)

                hep.histplot(y_model, bins=edges, ax=ax5w, color="blue", linestyle='-', linewidth=2, label="<Weighted 2b>")
            
                for i, y_fold in enumerate(folds_y):
                    hep.histplot(y_fold, bins=edges, ax=ax5w, color=color_list[i], linewidth=line_width, linestyle='--', alpha=line_alpha) # , label=f"2b_w Fold {i+1}")

                # Histograms
                ax5w.fill_between(edges, band_low_step, band_high_step, step='post', color='gray', alpha=0.3, label="Total Uncertainty")
                ax5w.fill_between(edges, stat_low_step, stat_high_step, step='post', facecolor='none', edgecolor='green', hatch='////', alpha=0.5, label="Statistical Uncertainty")
                ax5w.set_xlim(edges[0], edges[-1])
                ax5w.set_ylabel("Arbitrary units / bin width")

                # Calculate uncertainties from per bins
                mean_hist, sys_errs_hist, = calculate_error_from_histograms(
                    f, var, n_folds, TrainRegion=args.TrainRegion,
                    SplitIndex=args.SplitIndex
                )
                rel_sys_errs_hist   = sys_errs_hist / np.where(mean_hist > 0, mean_hist, 1e-10)

                fold_errors_2bw = get_fold_errors(
                    f, var, n_folds, TrainRegion=args.TrainRegion,
                    SplitIndex=args.SplitIndex
                ) # purely statistical errors from each fold

                # check if 2b error same as fold error and save to f_log
        
                err_4b, err_2b, n_bins = check_4b_2b_errors(f, var)

                for i in range(n_bins):
                    f_log2.write(f"Stat errors for {var}:\n")
                    f_log2.write(f"Stat {labels[0]} error: {err_4b[i]}, {labels[1]} error: {err_2b[i]}\n")
                    
                    if args.TrainRegion == "3b":
                        for k in range(1, n_folds + 1):
                            if k - 1 < len(fold_errors_2bw):
                                val = fold_errors_2bw[k - 1][i]
                                f_log2.write(
                                    f"Fold {k} Split {args.SplitIndex} bin {i+1} error: {val}\n"
                                )
                    else:
                        for k in range(n_folds):
                            if k < len(fold_errors_2bw):
                                val = fold_errors_2bw[k][i]
                                f_log2.write(f"Fold {k+1} bin {i+1} error: {val}\n")
                        
                    f_log2.write(f"{labels[2]} nom error: {rel_err_stat[i]}\n")
                    f_log2.write("Systematic error:\n")
                    f_log2.write(f"Sys error from : {rel_err_sys[i]}\n")
                    f_log2.write(f"Sys error from histogram : {rel_sys_errs_hist[i]}\n")
                    f_log2.write("-----\n")

                rax5w.axhline(1.0, color='blue', linestyle='-', linewidth=2)
                rax5w.fill_between(edges, r_band_low, r_band_high, step='post', color='gray', alpha=0.3)
                rax5w.fill_between(edges, r_band_stat_low, r_band_stat_high, step='post',  facecolor='none', edgecolor='green', hatch='////', alpha=0.5)

        
                for i, y_fold,  in enumerate(folds_y):
                    demon_model = np.where(y_model > 0, y_model, 1e-10)
                    ratio_w = y_fold / demon_model
                    #rax5w.errorbar(x_centers, ratio_w, fmt='o', color=color_list[i], markersize=4)#, label="Fold/Mean_model")
                    hep.histplot(ratio_w, bins=edges, ax=rax5w, color=color_list[i], linestyle='--', linewidth=line_width, alpha=line_alpha) # , label=f"Fold {i+1}/Mean")
                rax5w.set_ylim(0.5, 1.5)
                rax5w.set_ylabel("Ratio")
                rax5w.set_xlabel("Score")

                handles_ax5w, labels_ax5w = ax5w.get_legend_handles_labels()
                handles_rax5w, labels_rax5w = rax5w.get_legend_handles_labels()
                new_handles = []
                new_labels = []

                for h, l in zip(handles_ax5w, labels_ax5w):
                    if "Fold" not in l:
                        new_handles.append(h)
                        new_labels.append(l)

                ax5w.legend(new_handles + handles_rax5w, new_labels + labels_rax5w, loc='best', ncol=1, fontsize='x-small')
                
                
                plt.savefig(f"{output_dir}/{var}_{args.TestRegion}_Fold_Comparison_w.png", dpi=300, bbox_inches="tight")
                plt.savefig(f"{output_dir}/{var}_{args.TestRegion}_Fold_Comparison_w.pdf", bbox_inches="tight")
                #print(f"  -> Saved plots to {output_dir}")
                plt.close()


print(f"  -> Saved plots to {output_dir}")
f.Close()

# python3 plot_fold.py --YEAR ${YEAR} --isScaling 1 --isBalanceClass 0 --Model DNN --runType ${run_type} --TrainRegion ${train_region} --TestRegion ${test_region} --Nfold 10
# python3 plot_fold.py --YEAR 2025 --isScaling 1 --isBalanceClass 0 --Model DNN --runType test-only --TrainRegion 4b --TestRegion 4btest --MX 1800 --MY 600 --Nfold 10

# python3 plot_fold.py --YEAR 2023Full --isScaling 1 --isBalanceClass 0 --Model DNN --runType test-only --TrainRegion 3b --TestRegion 3bHiggsMW --MX 1000 --MY 300 --SplitIndex 0 --Nfold 10