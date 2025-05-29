import numpy as np
from sklearn.neighbors import KernelDensity
from scipy import stats
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
from scipy.stats import iqr
import tqdm
from ephys_atlas.plots import select_series
import pandas as pd

# from ephys_atlas.plots import BINS
BINS = 50

def detect_outliers_kde(train_data: np.ndarray, test_data: np.ndarray, kde=None, multithread=False):
    """
    Detects outliers in D-dimensional space using Kernel Density Estimation (KDE).

    Parameters:
    - train_data: (N, D) numpy array, training dataset (assumed to represent the true distribution).
    - test_data: (M, D) numpy array, test dataset (points to evaluate for outlier probability).

    Use in the Ephys Atlas analysis:
    D are the numbers of features. N and M are the number of channel for train and test sets.

    Returns:
    - outlier_probs: (M,) numpy array, probability of each test sample being an outlier.
    """
    # If kde is set, it is assumed to be alread trained
    if not kde:
        kde = kde_fit_params(train_data)
    # Scores are logp
    if not multithread:
        score_train = kde.score_samples(train_data)  # (N,)
        score_test = kde.score_samples(test_data)  # (M,)
    else:
        score_train = parrallel_score_samples(kde, train_data)
        score_test = parrallel_score_samples(kde, test_data)
    # We need to create a matrix
    # Put score train vertically, score test horizontally
    score_train = score_train[:, np.newaxis]
    score_test = score_test[np.newaxis, :]
    # We want the value of the KDE for the train samples to be higher than the test
    out = score_train >= score_test
    # This is the probability for the samples to be outliers
    return out.mean(axis=0)


def kde_fit_params(train_data):
    kde = KernelDensity(bandwidth=np.std(train_data) / 16, kernel='gaussian')
    kde.fit(train_data)
    return kde

def detect_outlier_kstest(train_data: np.ndarray, test_data: np.ndarray):
    '''
    For a single feature, compute channel by channel the KS test against the distribution

    Parameters:
    - train_data: (N,) numpy array, training dataset (assumed to represent the true distribution).
    - test_data: (M,) numpy array, test dataset (points to evaluate for outlier probability).

    Returns:
    - outlier_statistic: (M,) numpy array, KS statistic of each test sample being an outlier.
    '''
    out = np.zeros(test_data.shape)
    for count, sample in enumerate(test_data):  # Test on each channel value independently
        ks_stat = stats.kstest(sample, train_data)
        out[count] = ks_stat.statistic
    return out


def plot_kde_fit(train_data: np.ndarray, ax = None, kde = None):
    if not kde:
        kde = kde_fit_params(train_data)
    if not ax:
        fig, ax = plt.subplots()

    score_train = kde.score_samples(train_data)
    ax.scatter(train_data[:,0], np.exp(score_train))
    ax.text(-3.5, 0.31, "Gaussian Kernel Density")

    return ax

import multiprocessing

def parrallel_score_samples(kde, samples, thread_count=int(0.875 * multiprocessing.cpu_count())):
    # Taken from
    # https://stackoverflow.com/questions/32607552/scipy-speed-up-kernel-density-estimations-score-sample-method  
    with multiprocessing.Pool(thread_count) as p:
        return np.concatenate(p.map(kde.score_samples, np.array_split(samples, thread_count)))

'''
# ------ Histogram -------
'''

def debug_plot(x_train, x_origin, y_train, hist_train, test_data, y_test, proba_test):
    # Debug
    fig = plt.figure(figsize=(10, 6))
    plt.plot(x_train, hist_train, label='Original Data', linestyle='--', marker='x')
    plt.plot(x_origin, y_train, label='Smoothed Data', linewidth=2, linestyle='-', marker='o')
    # plt.plot(test_data, y_test, label='Interpolated Test Data', linewidth=2, linestyle='', marker='v')
    sc = plt.scatter(test_data, y_test, c=proba_test, cmap='viridis', s=100, edgecolor='k', marker='v', zorder=1)
    # Add colorbar to show the meaning of color
    cbar = plt.colorbar(sc)
    cbar.set_label('Probability of being an outlier', rotation=270, labelpad=15)

    plt.xlabel('Sample Value')
    plt.ylabel('Hist Count')
    plt.title('Gaussian Filter Applied')
    plt.legend()
    plt.show()
    return fig


def compute_histogram(series, bins=None):

    bins = bins if bins is not None else BINS

    hist_values, bin_edges = np.histogram(series, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    return hist_values, bin_centers

def detect_outlier_hist(train_data, test_data,
                        debug=False, bins=None, filtering=False, interp_kind='linear'):
    # Step 1: Compute the histogram
    bins = bins if bins is not None else BINS
    hist_train, x_train = compute_histogram(train_data, bins)
    n_original = hist_train.shape[0]
    bin_width = x_train[1] - x_train[0]

    # Pad above and below with bins of N=0 samples if test data has larger x-values; add 3 bins to be safe
    # This is necessary otherwise the interpolation may not have a wide-enough range
    n_padbin_add = 3
    n_above = 0
    n_below = 0
    if np.max(test_data) > np.max(x_train):
        # Pad above
        add_x = np.arange(np.max(x_train), np.max(test_data) + n_padbin_add * bin_width, bin_width)
        add_y = np.zeros(np.shape(add_x))
        n_above = add_x.shape[0]
        x_train = np.concatenate((x_train, add_x))
        hist_train = np.concatenate((hist_train, add_y))


    if np.min(test_data) < np.min(x_train):
        # Pad below
        add_x = np.arange(np.min(test_data) - n_padbin_add * bin_width, np.min(x_train), bin_width)
        add_y = np.zeros(np.shape(add_x))
        n_below = add_x.shape[0]
        x_train = np.concatenate((add_x, x_train))
        hist_train = np.concatenate((add_y, hist_train))

    assert n_original + n_above + n_below == hist_train.shape[0]

    # Step 2: Smooth the histogram by applying a Gaussian filter
    if filtering:
        sigma = (np.std(train_data) / 4) / bin_width  # TODO this does not work for bimodal data as large variance
        y_train = gaussian_filter(hist_train, sigma=sigma)  # TODO check for goodness of fit.
    else:
        y_train = hist_train

    # Step 3: Create the interpolation function
    interp_func = interp1d(x_train, y_train, kind=interp_kind)  # 'linear' or 'cubic', 'quadratic', etc.

    # Step 4: Generate new y-values from test data
    y_test = interp_func(test_data)

    # Step 5: Compute output probability for test samples to be outliers
    # Remove padded values in y_train before doing the comparison
    y_train = y_train[n_below:n_below+n_original]
    # We need to create a matrix
    # Put score train vertically, score test horizontally
    y_train = y_train[:, np.newaxis]
    y_test = y_test[np.newaxis, :]
    # We want the value of the KDE for the train samples to be higher than the test
    out = y_train >= y_test
    # This is the probability for the samples to be outliers
    proba_test = out.mean(axis=0)

    if debug:
        debug_plot(x_train, x_train[n_below:n_below+n_original], y_train, hist_train, test_data, np.squeeze(y_test), proba_test)
    return proba_test


##

def kde_proba_distribution(train_data, test_data, n_samples = 50, bandwidth_factor = 16, interp_kind='linear'):
    # Step 0 : Filter the train data to remove large outliers
    train_data = train_data[np.abs(train_data - np.median(train_data)) < 5 * iqr(train_data)]

    # Step 1: Compute the histogram using KDE, on linearly spaced vector x_train
    # Note that for n_samples > 50 the performance of kde.score_samples drops and run takes longer
    x_train = np.linspace(np.min(train_data), np.max(train_data), n_samples)
    bin_width = x_train[1] - x_train[0]
    # Fit KDE
   # Note : STD/16 is fragile to use when there is bimodal or outliers
    robust_std = iqr(train_data) / 1.349  # approximate standard deviation assuming normality
    bandwidth = robust_std / bandwidth_factor
    kde = KernelDensity(bandwidth=bandwidth, kernel='gaussian')
    kde.fit(train_data.reshape(-1, 1))    # Reshape for usage in kde
    # Get probability score
    # The KDE returns the log_pdf. A density can exceed 1 and is not necessarily between 0 and 1.
    density = np.exp(kde.score_samples(x_train.reshape(-1, 1)))   # Reshape for usage in kde
    # Normalize to get probability-like values between 0-1
    hist_train = density / np.sum(density)
    n_original = hist_train.shape[0]

    # Step 2: the kde.score_samples is too slow for N>50 samples so we by-pass it by interpolating values
    # on the made histogram
    # Pad above and below with bins of N=0 samples if test data has larger x-values; add 3 bins to be safe
    # This is necessary otherwise the interpolation may not have a wide-enough range
    n_padbin_add = 3
    n_above = 0
    n_below = 0
    if np.max(test_data) > np.max(x_train):
        # Pad above
        add_x = np.arange(np.max(x_train), np.max(test_data) + n_padbin_add * bin_width, bin_width)
        add_y = np.zeros(np.shape(add_x))
        n_above = add_x.shape[0]
        x_train = np.concatenate((x_train, add_x))
        hist_train = np.concatenate((hist_train, add_y))


    if np.min(test_data) < np.min(x_train):
        # Pad below
        add_x = np.arange(np.min(test_data) - n_padbin_add * bin_width, np.min(x_train), bin_width)
        add_y = np.zeros(np.shape(add_x))
        n_below = add_x.shape[0]
        x_train = np.concatenate((add_x, x_train))
        hist_train = np.concatenate((add_y, hist_train))

    assert n_original + n_above + n_below == hist_train.shape[0]

    # Step 3: Create the interpolation function
    y_train = hist_train
    interp_func = interp1d(x_train, y_train, kind=interp_kind)  # 'linear' or 'cubic', 'quadratic', etc.

    # Step 4: Generate new y-values from test data
    y_test = interp_func(test_data)

    # The outlier probability is the inverse
    outp = 1 - y_test

    return outp, x_train, hist_train



def kde_proba_1pid(df_base, df_new, features, mapping, p_thresh = 0.999999):

    # Regions
    regions = np.unique(df_new[mapping + '_id']).astype(int)

    for count, region in tqdm.tqdm(enumerate(regions), total=len(regions)):

        # Get channel indices that are in region, but keeping all info besides features
        idx_reg = np.where(df_new[mapping + '_id'] == region)
        df_new_compute = df_new.iloc[idx_reg].copy()
        df_new_compute['has_outliers'] = False

        for feature in features:
            # Load data for that regions
            df_train = select_series(df_base, features=[feature],
                                     acronym=None, id=region, mapping=mapping)

            # Get channel indices that are in region, keeping only feature values
            df_test = select_series(df_new, features=[feature],
                                    acronym=None, id=region, mapping=mapping)

            # For all channels at once, test if outside the distribution for the given features
            train_data = df_train.to_numpy()
            test_data = df_test.to_numpy()
            score_out, _, _ = kde_proba_distribution(train_data, test_data)
            # score_out, _, _ = detect_outlier_histV2(train_data, test_data)
            # Save into new column
            df_new_compute[feature + '_q'] = score_out
            df_new_compute[feature + '_extremes'] = 0
            df_new_compute.loc[df_new_compute[feature + '_q'] > p_thresh, feature + '_extremes'] = 1
            # A region is assigned as having outliers if more than half its channels are outliers
            has_outliers = sum(df_new_compute[feature + '_extremes']) > np.floor(len(test_data) / 2)
            if sum(df_new_compute['has_outliers'] == 0) and has_outliers:  # Reassign only if entirely False
                df_new_compute['has_outliers'] = True

        # Concatenate dataframes
        if count == 0:
            df_save = df_new_compute.copy()
        else:
            df_save = pd.concat([df_save, df_new_compute])

    return df_save


##
def detect_outlier_histV2(train_data, test_data,
                          debug=False, bins=None, bandwidth_factor=4, interp_kind='linear'):
    # Step 0 : Filter the train data to remove large outliers
    train_data = train_data[np.abs(train_data - np.median(train_data)) < 5 * iqr(train_data)]

    # Step 1: Compute the histogram
    bins = bins if bins is not None else BINS
    hist_train, x_train = compute_histogram(train_data, bins)
    n_original = hist_train.shape[0]
    bin_width = x_train[1] - x_train[0]

    # Normalise it
    hist_train = hist_train / len(train_data)

    # Pad above and below with bins of N=0 samples if test data has larger x-values; add 3 bins to be safe
    # This is necessary otherwise the interpolation may not have a wide-enough range
    n_padbin_add = 3
    n_above = 0
    n_below = 0
    if np.max(test_data) > np.max(x_train):
        # Pad above
        add_x = np.arange(np.max(x_train), np.max(test_data) + n_padbin_add * bin_width, bin_width)
        add_y = np.zeros(np.shape(add_x))
        n_above = add_x.shape[0]
        x_train = np.concatenate((x_train, add_x))
        hist_train = np.concatenate((hist_train, add_y))


    if np.min(test_data) < np.min(x_train):
        # Pad below
        add_x = np.arange(np.min(test_data) - n_padbin_add * bin_width, np.min(x_train), bin_width)
        add_y = np.zeros(np.shape(add_x))
        n_below = add_x.shape[0]
        x_train = np.concatenate((add_x, x_train))
        hist_train = np.concatenate((add_y, hist_train))

    assert n_original + n_above + n_below == hist_train.shape[0]

    # Step 2: Smooth the histogram by applying a Gaussian filter
    # Note : STD/16 is fragile to use when there is bimodal or outliers
    robust_std = iqr(train_data) / 1.349  # approximate standard deviation assuming normality
    sigma = (robust_std / bandwidth_factor) / bin_width
    y_train = gaussian_filter(hist_train, sigma=sigma)  # TODO check for goodness of fit.

    # Step 3: Create the interpolation function
    interp_func = interp1d(x_train, y_train, kind=interp_kind)  # 'linear' or 'cubic', 'quadratic', etc.

    # Step 4: Generate new y-values from test data
    y_test = interp_func(test_data)

    # The outlier probability is the inverse
    outp = 1 - y_test

    if debug:
        debug_plot(x_train, x_train[n_below:n_below+n_original], y_train, hist_train, test_data, np.squeeze(y_test), proba_test)
    return outp, x_train, hist_train