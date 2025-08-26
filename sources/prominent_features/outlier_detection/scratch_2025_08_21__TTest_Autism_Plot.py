import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests
from scipy.stats import combine_pvalues
import seaborn as sns
from pathlib import Path
from one.api import ONE
import ephysatlas.data
import ephysatlas.aggregation
from ephysatlas.features import voltage_features_set
from ephysatlas.features import EphysTransformer
from ephysatlas.plots import plot_histogram, select_series
import matplotlib.pyplot as plt
from iblatlas.atlas import BrainRegions

def region_vs_baseline_analysis(region_pids, baseline_pids):
    """
    Run two-sample t-test for a region against baseline.
    Returns region-level, leave-one-out, per-pid level stats, and Fisher combined p-value.
    """
    baseline_values = np.concatenate(baseline_pids)
    region_values = np.concatenate(region_pids)

    # Region-level t-test
    t_stat, p_val = ttest_ind(region_values, baseline_values, equal_var=False)

    # Leave-one-pid-out
    leave_one_out_p = []
    if len(region_pids) > 1:
        for i in range(len(region_pids)):
            loo_values = np.concatenate([region_pids[j] for j in range(len(region_pids)) if j != i])
            _, p = ttest_ind(loo_values, baseline_values, equal_var=False)
            leave_one_out_p.append(p)
    else:
        leave_one_out_p.append(np.nan)

    # Per-PID t-tests
    pid_level = []
    for pid_values in region_pids:
        t_stat_pid, p = ttest_ind(pid_values, baseline_values, equal_var=False)
        pid_level.append({"t_stat": t_stat_pid, "p_val": p, "p_val_fdr": np.nan})

    # Fisher combined p-value across PIDs
    pvals = [d["p_val"] for d in pid_level]
    fisher_p = combine_pvalues(pvals)[1] if len(pvals) > 1 else pvals[0]

    return {
        "region_level": {"t_stat": t_stat, "p_val": p_val},
        "leave_one_pid_out": leave_one_out_p,
        "pid_level": pid_level,
        "fisher": fisher_p
    }

def region_vs_baseline_analysis_df_truncated(df, baseline_df, region_col="region", pid_col="pid", value_col="value"):
    """
    Run region vs baseline analysis using two-sample t-test for all regions in a dataframe.
    Keeps PID names truncated to first 8 characters for output.
    Computes FDR-adjusted p-values for per-PID tests in a vectorized manner.
    """
    results_all = []

    for region_name, group in df.groupby(region_col):
        # Ensure PID names are strings
        pid_groups = [grp for _, grp in group.groupby(pid_col)]
        pid_names = [str(grp[pid_col].iloc[0]) for grp in pid_groups]
        region_pids = [grp[value_col].to_numpy() for grp in pid_groups]

        # Region-specific baseline
        baseline_group = baseline_df[baseline_df[region_col] == region_name]
        baseline_pids = [grp[value_col].to_numpy() for _, grp in baseline_group.groupby(pid_col)]
        if len(baseline_pids) == 0:
            print(f"Warning: no baseline for region {region_name}, skipping.")
            continue

        res = region_vs_baseline_analysis(region_pids, baseline_pids)

        # Region-level
        results_all.append({
            "region": region_name,
            "pid": "ALL",
            "t_stat": res["region_level"]["t_stat"],
            "p_val": res["region_level"]["p_val"],
            "p_val_fdr": np.nan,
            "fisher_combined_p": res["fisher"],
            "test_type": "region_level"
        })

        # Leave-one-pid-out
        for idx, p_loo in enumerate(res["leave_one_pid_out"]):
            pid_str = pid_names[idx][:8]
            results_all.append({
                "region": region_name,
                "pid": f"leave_out_{pid_str}",
                "t_stat": np.nan,
                "p_val": p_loo,
                "p_val_fdr": np.nan,
                "fisher_combined_p": np.nan,
                "test_type": "leave_one_out"
            })

        # Per-PID
        pid_pvals = [d["p_val"] for d in res["pid_level"]]
        if len(pid_pvals) > 1:
            _, pid_pvals_fdr, _, _ = multipletests(pid_pvals, method='fdr_bh')
        else:
            pid_pvals_fdr = [np.nan] * len(pid_pvals)

        for idx, d in enumerate(res["pid_level"]):
            pid_str = pid_names[idx][:8]
            results_all.append({
                "region": region_name,
                "pid": pid_str,
                "t_stat": d["t_stat"],
                "p_val": d["p_val"],
                "p_val_fdr": pid_pvals_fdr[idx],
                "fisher_combined_p": np.nan,
                "test_type": "pid_level"
            })

    return pd.DataFrame(results_all)


def summary_df_row_count(df, region_col="region", pid_col="pid"):
    """
    Predict the number of rows the summary dataframe will have.

    df : pd.DataFrame
        Input measured data with columns for region and pid
    """
    total_rows = 0
    for region_name, group in df.groupby(region_col):
        num_pids = group[pid_col].nunique()
        total_rows += 1 + 2 * num_pids  # 1 region-level + num_pids leave-one-out + num_pids per-pid
    return total_rows



def filter_and_rank_regions(summary_df,
                            loo_thresh=0.0001,
                            all_thresh=0.0005,
                            min_pids=10,
                            region_col="region",
                            pid_col="pid",
                            p_col="p_val"):
    """
    Return regions ranked by ALL p-value, where:
      1) Region must have at least `min_pids` unique PIDs
      2) All leave-one-out p-values (pid starts with 'leave_out_') < loo_thresh
      3) The ALL-row p-value < all_thresh
    Regions with no leave-one-out rows are skipped.
    """
    passed = []

    for region, g in summary_df.groupby(region_col):
        g = g.copy()
        g_pid = g[pid_col].astype(str)

        # Require minimum number of real PIDs (not ALL, not leave_out)
        real_pids = g[~g_pid.str.startswith("leave_out_") & (g_pid != "ALL")]
        n_pids = real_pids[pid_col].nunique()
        if n_pids < min_pids:
            continue

        # Get ALL row
        all_rows = g[g_pid.eq("ALL")]
        if all_rows.empty or all_rows[p_col].isna().all():
            continue
        all_p = all_rows[p_col].iloc[0]

        # Get leave-one-out rows
        loo_rows = g[g_pid.str.startswith("leave_out_")]
        if loo_rows.empty:
            continue  # skip if no LOO available

        loo_pvals = loo_rows[p_col].dropna().to_numpy()
        if (loo_pvals.size > 0) and np.all(loo_pvals < loo_thresh) and (all_p < all_thresh):
            passed.append((region, all_p, n_pids))

    # Sort by ALL p-value (ascending = most significant first)
    passed_sorted = sorted(passed, key=lambda x: x[1])

    # Return as DataFrame for clarity
    return pd.DataFrame(passed_sorted, columns=[region_col, "ALL_pval", "n_pids"])




# ------------------- Example usage -------------------
# Measured data
df = pd.DataFrame({
    "region": ["Hippocampus"]*6 + ["Cortex"]*4,
    "pid":    [0,0,1,1,2,2,0,0,1,1],
    "value":  [0.82,1.10,0.50,0.55,0.40,0.42,0.25,0.28,0.30,0.32]
})

# Region-specific baseline
baseline_df = pd.DataFrame({
    "region": ["Hippocampus"]*6 + ["Cortex"]*4,
    "pid":    [0,0,1,1,2,2,0,0,1,1],
    "value":  [0.50,0.60,0.45,0.55,0.40,0.42,0.20,0.22,0.25,0.27]
})

summary_df = region_vs_baseline_analysis_df_truncated(df, baseline_df)
print(summary_df)


# Example usage
n_rows = summary_df_row_count(df)
print(f"Predicted number of rows in summary dataframe: {n_rows}")


##
from ephysatlas.anatomy import ClassifierRegions, NEW_VOID
br = ClassifierRegions()
br.add_new_region(NEW_VOID)

# br = BrainRegions()
one = ONE(base_url='https://alyx.internationalbrainlab.org', mode='remote')
mapping = 'Beryl'
# features = voltage_features_set(features_list = ["raw_lf_csd"])
features = voltage_features_set()

base_os = Path('/Users/gaellechapuis')
# base_os = Path('/home/gaelle/')
base_path = base_os.joinpath('Documents/Work/EphysAtlas')

local_data_path = base_path.joinpath('Data/2025-08-V1')
local_save_fig = base_path.joinpath('Fig/TStat_3')

if not local_save_fig.exists(): local_save_fig.mkdir()

strict = True
load_denoised = False
if not load_denoised:
    strict = False


## ---- BASELINE DATA ----
label_baseline = '2025_W28'
load_data_path__baseline = local_data_path.joinpath(label_baseline)
REDOWNLOAD = True
if REDOWNLOAD or not load_data_path__baseline.exists():
    download_path = ephysatlas.data.download_tables(load_data_path__baseline.parent, label=label_baseline, one=one)

df_voltage = ephysatlas.data.read_features_from_disk(load_data_path__baseline,
                                                     strict=strict,
                                                     load_denoised=load_denoised)


## AUTISM DATA
local_data_path__autism = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Data/2025-08-V1/autism/agg_full')
df_autism = ephysatlas.data.read_features_from_disk(local_data_path__autism,
                                                     strict=strict,
                                                     load_denoised=load_denoised)
##
APPLY_DENOISING = False
APPLY_TRANSFORMER = True

if not load_denoised:
    if APPLY_DENOISING:  # This applies the transformer automatically
        # Apply denoising without bad channel interpolation
        df_voltage['channel_labels'] = 0
        df_voltage = ephysatlas.aggregation.denoise_raw_features_data(df_voltage)

        df_autism['channel_labels'] = 0
        df_autism = ephysatlas.aggregation.denoise_raw_features_data(df_autism)

    elif APPLY_TRANSFORMER:  # Applies transformer without denoising first
        df_voltage = EphysTransformer().fit_transform(df_voltage)
        df_autism = EphysTransformer().fit_transform(df_autism)

df_voltage = df_voltage.reset_index().dropna()
df_autism = df_autism.reset_index().dropna()

##
# -- Check that features are in df columns
setfeature = set(df_voltage.columns).intersection(set(features))
setfeature.discard("channel_labels")  # Remove channel labels to compute outliers
features = sorted(list(setfeature))
##
# Compute outlier score

# regions = df_autism[mapping + '_id'].unique()
# feature = 'rms_lf'  #'psd_delta_csd'

for feature in features:

    baseline_df1 = df_voltage[[mapping + '_id', 'pid', feature]]
    baseline_df1 = baseline_df1.rename(columns={mapping + '_id': 'region', feature: 'value'})

    df1 = df_autism[[mapping + '_id', 'pid', feature]]
    df1 = df1.rename(columns={mapping + '_id': 'region', feature: 'value'})

    summary_df = region_vs_baseline_analysis_df_truncated(df1, baseline_df1)


    ##
    keepers_df = filter_and_rank_regions(summary_df)
    # keepers_df['acronym'] = br.id2acronym(keepers_df['region'])
    # print(keepers_df)

    ## Plot

    for region in keepers_df['region'].values:
        df_region_autism = select_series(df_autism, features=['pid', feature], id=region, mapping=mapping)
        df_region_baseline = select_series(df_voltage, features=['pid', feature], id=region, mapping=mapping)

        stat_all_region = summary_df.loc[(summary_df['pid'] == "ALL") & (summary_df['region'] == region)]

        # Plot
        fig, axes = plt.subplots(3, 1, figsize=(12, 5), sharex=True)
        plot_histogram(df_region_baseline[feature].to_numpy(), axes[0], normalise=True,
                       title=f'Region {region} {br.id2acronym(region)}, Feature {[feature]}, '
                             f'T pval: {stat_all_region["p_val"].values}, Fisher pval: {stat_all_region["fisher_combined_p"].values}')
        plot_histogram(df_region_autism[feature].to_numpy(), axes[2], normalise=True)
        sns.scatterplot(data=df_region_autism, x=feature, y="pid", hue="pid", legend=False, ax=axes[1])
        fig.tight_layout()

        plt.savefig(local_save_fig.joinpath(f'{feature}__{br.id2acronym(region)}.png'))
        # print(f'{region}-{feature}')
        plt.close()

    # # Test sign manually
    # ks_res = ks_2samp(df_region_baseline[feature].to_numpy(), df_region_autism[feature].to_numpy())

    ##

