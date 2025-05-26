##
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt

# from ephys_atlas.plots import BINS
BINS = 50

def compute_histogram(series, bins=None):

    bins = bins if bins is not None else BINS

    hist_values, bin_edges = np.histogram(series, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    return hist_values, bin_centers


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


def compute_outlier_gaussianfit(train_data, test_data, debug=False):
    # Step 1: Compute the histogram
    hist_train, x_train = compute_histogram(train_data)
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
    # sigma = 1.2 # (np.std(train_data) / 4) / bin_width  # TODO this does not work for data with large variance
    # y_train = gaussian_filter(hist_train, sigma=sigma)  # TODO check for goodness of fit. Try without filtering?

    y_train = hist_train

    # Step 3: Create the interpolation function
    interp_func = interp1d(x_train, y_train, kind='linear')  # or 'cubic', 'quadratic', etc.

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

# Set random seed for reproducibility
np.random.seed(42)

# Generate train data from a normal distribution
train_data = np.random.normal(loc=-4.5, scale=1.2, size=2000)

# Generate test data from a normal distribution (assuming median=-3.5 ≈ mean)
test_data = np.random.normal(loc=-3.5, scale=0.4, size=60)
# Add some clear outliers
test_data = np.concatenate((test_data, np.array([5.4, 6.4, -9.0])))

# Compute score
score = compute_outlier_gaussianfit(train_data, test_data, debug=True)

##

# Plot histograms to visualize
hist_train, x_train = compute_histogram(train_data)
hist_test, x_test = compute_histogram(test_data)

fig = plt.figure(figsize=(10, 6))
plt.plot(x_train, hist_train, label='Original Data', linestyle='--', marker='x')
sc = plt.scatter(test_data, np.ones(test_data.shape), c=score, cmap='viridis', s=100, edgecolor='k', marker='v', zorder=1)
# Add colorbar to show the meaning of color
cbar = plt.colorbar(sc)
cbar.set_label('Probability of being an outlier', rotation=270, labelpad=15)

plt.xlabel('Sample Value')
plt.ylabel('Hist Count')
plt.title('Gaussian Filter Applied')
plt.legend()
plt.show()


# Plot histograms to visualize
plt.figure(figsize=(10, 5))
plt.hist(train_data, bins=50, alpha=0.6, label='Train Data (Gaussian)', density=True)
plt.hist(test_data, bins=20, alpha=0.6, label='Test Data (Gaussian)', density=True)
plt.xlabel('Value')
plt.ylabel('Density')
plt.title('Train and Test Data Distributions')
plt.legend()
plt.grid(True)
plt.show()


##

# Note: if taking a test value very far out, the train histogram will have more padded sample points
# This could influence the mean result of the score
# Test to see if true

# Add some clear outliers
test_data1 = np.array([-9.0, 3.3, -5.2,  -7.8])
test_data2 = np.array([-9.0, 3.3, -5.2, -1000])

# Compute score
score1 = compute_outlier_gaussianfit(train_data, test_data1, debug=True)
score2 = compute_outlier_gaussianfit(train_data, test_data2, debug=True)

assert score1[0] == score2[0]
assert score1[1] == score2[1]
assert score1[2] == score2[2]

##

# Create an odd shape distribution of 2 gaussian


# Set random seed for reproducibility
np.random.seed(42)

# Generate train data from a normal distribution
train_data = np.concatenate((
    np.random.normal(loc=-4.5, scale=1.2, size=2000),
    np.random.normal(loc=17.5, scale=2.2, size=1000)
))

# Generate test data from a normal distribution (assuming median=-3.5 ≈ mean)
test_data = np.random.normal(loc=-3.5, scale=0.4, size=60)
# Add some clear outliers
test_data = np.concatenate((test_data, np.array([5.4, 6.4, 0, -9.0])))

# Compute score
score = compute_outlier_gaussianfit(train_data, test_data, debug=True)

# KS test to compare
from scipy.stats import kstest
score_ks = np.zeros(test_data.shape)
for i, sample in enumerate(test_data):
    ks = kstest(sample, train_data)
    score_ks[i] = ks.statistic


# Plot histograms to visualize
hist_train, x_train = compute_histogram(train_data)
hist_test, x_test = compute_histogram(test_data)

fig = plt.figure(figsize=(10, 6))
plt.plot(x_train, hist_train, label='Original Data', linestyle='--', marker='x')
sc = plt.scatter(test_data, np.ones(test_data.shape)-15, c=score, cmap='viridis', s=100, edgecolor='k', marker='v', zorder=1)
sc = plt.scatter(test_data, np.ones(test_data.shape)-40, c=score_ks, cmap='viridis', s=100, edgecolor='k', marker='o', zorder=1)

# Add colorbar to show the meaning of color
cbar = plt.colorbar(sc)
cbar.set_label('Probability of being an outlier', rotation=270, labelpad=15)

plt.xlabel('Sample Value')
plt.ylabel('Hist Count')
plt.title('Gaussian Filter Applied')
plt.legend()
plt.show()
