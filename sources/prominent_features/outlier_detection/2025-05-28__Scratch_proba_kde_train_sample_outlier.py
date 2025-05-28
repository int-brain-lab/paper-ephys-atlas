##
import numpy as np
from ephys_atlas.outliers import kde_proba_distribution, compute_histogram
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from sklearn.neighbors import KernelDensity
import time
from scipy.stats import kstest

# Keep same test data spanning whole distribution
test_data = np.linspace(-10, 0, 50)

# 1. Large sample size, no filtering
train_data = np.random.normal(loc=-4.5, scale=1.2, size=2000)

##
y_test, x_train, hist_train = kde_proba_distribution(train_data, test_data)

fig = plt.figure()
plt.plot(x_train, hist_train, marker='o')
plt.plot(test_data, 1-y_test, marker='x', linestyle='')
plt.show()

##
# TEST THAT SAMPLE OUTSIDE THE TRAIN DISTRIBUTION DOES NOT AFFECT KERNEL FIT
# Generate train data from a normal distribution
train_data = np.concatenate((
    np.random.normal(loc=-4.5, scale=1.2, size=2000),
    np.random.normal(loc=17.5, scale=2.2, size=1000)
))
# Add some clear outliers
train_data = np.concatenate((train_data, np.array([-900.0])))

test_data  = np.linspace(-13, 25, 50)

score, x_train, hist_train = kde_proba_distribution(train_data, test_data)

# Compute original histogram
hist, bin_x = compute_histogram(train_data, bins=50)

# KS test to compare
score_ks = np.zeros(test_data.shape)
for i, sample in enumerate(test_data):
    ks = kstest(sample, train_data)
    score_ks[i] = ks.statistic

fig = plt.figure(figsize=(10, 6))

plt.plot(bin_x, hist/train_data.shape[0], marker='o', label='Original Data (hist/N)')
plt.plot(x_train, hist_train, label='KDE fit', linestyle='--', marker='x')
sc = plt.scatter(test_data, np.ones(test_data.shape)-1.06, c=score, cmap='viridis', s=100, edgecolor='k', marker='v', zorder=1)
sc = plt.scatter(test_data, np.ones(test_data.shape)-1.11, c=score_ks, cmap='viridis', s=100, edgecolor='k', marker='o', zorder=1)

# Add colorbar to show the meaning of color
cbar = plt.colorbar(sc)
cbar.set_label('Probability of being an outlier', rotation=270, labelpad=15)

plt.xlabel('Sample Value')
plt.ylabel('Probability density function')
plt.title('Compare outlier detection based on KDE (triangle) and KS (triangle)')
plt.legend()
plt.ylim(-0.2, 1.0)
plt.show()


##
# The number of samples will affect the threshold for outlier detection.
# We need to visualise how the border value changes

# Keep same test data spanning whole distribution
test_data = np.array([3.5])
loc = 0
scale = 1

size_train = np.logspace(3, 6, num=5)

score = np.zeros(size_train.shape)
kstest_d = np.zeros(size_train.shape)

for i, size in enumerate(size_train):
    train_data = np.random.normal(loc=loc, scale=scale, size=int(size))
    p, _, _ = kde_proba_distribution(train_data, test_data)
    score[i] = p[0]
    kstest_d[i] = kstest(test_data, train_data).statistic

# Plot
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(2, 1, 1)
ax.plot(size_train, score, label='hist', linestyle='-', marker='.')
ax.plot(size_train, kstest_d, label='ks', linestyle='-', marker='.')
ax.set_xscale('log')
ax.set_ylim(-0.1, 1.1)

plt.xlabel('Train sample size')
plt.ylabel('Outlier probability')
plt.title(f'Test value: {test_data[0]}')
plt.legend()



##
hist, bin_x = compute_histogram(train_data, bins=50)
fig = plt.figure()
plt.plot(bin_x, hist, marker='o')
plt.show()

##
train_data_kde = train_data.reshape(-1, 1)
test_data_kde = test_data.reshape(-1, 1)

kde = KernelDensity(bandwidth=np.std(train_data) / 16, kernel='gaussian')
kde.fit(train_data_kde)

log_density_test = kde.score_samples(test_data_kde)

##
n_samples = 50
n_lin_train = np.linspace(np.min(train_data), np.max(train_data), n_samples)
n_lin_train_kde = n_lin_train.reshape(-1, 1)

# Save timestamp
start = time.time()
log_density_train = kde.score_samples(n_lin_train_kde)

# Save timestamp
end = time.time()
print(end - start)

##
# Step 3: Create the interpolation function
interp_func = interp1d(n_lin_train, np.exp(log_density_train), kind='linear')  # or 'cubic', 'quadratic', etc.
interpolated_data = interp_func(test_data)
##
fig = plt.figure()
plt.plot(n_lin_train, np.exp(log_density_train), marker='o')
plt.plot(test_data, np.exp(log_density_test), marker='o')
plt.show()
