##
import numpy as np
from ephys_atlas.outliers import detect_outlier_hist
import matplotlib.pyplot as plt
from scipy.stats import kstest

# Keep same test data spanning whole distribution
test_data = np.linspace(-10, 0, 50)
# Threshold for detection an outlier
threshold = 0.9

##
# Here we want to explore how the score values change depending on the size of the train data
debug=True
# 1. Large sample size, no filtering
train_data = np.random.normal(loc=-4.5, scale=1.2, size=200000)
# Compute score
score1 = detect_outlier_hist(train_data, test_data, debug=debug, filtering=False)

# 2. Small sample size, no filtering
train_data = np.random.normal(loc=-4.5, scale=1.2, size=2000)
# Compute score
score2 = detect_outlier_hist(train_data, test_data, debug=debug, filtering=False)

# 3. Small sample size, filtering
train_data = np.random.normal(loc=-4.5, scale=1.2, size=2000)
# Compute score
score3 = detect_outlier_hist(train_data, test_data, debug=debug, filtering=True)

# Plot
fig = plt.figure(figsize=(10, 6))
plt.plot(test_data, score1, label='200k samples, no filter', linestyle='-', marker='.')
plt.plot(test_data, score2, label='2k samples, no filter', linestyle='-', marker='.')
plt.plot(test_data, score3, label='2k samples, filter', linestyle='-', marker='.')

plt.plot([test_data[0], test_data[-1]], [threshold, threshold], label='threshold', linestyle='-')

plt.xlabel('Sample Value')
plt.ylabel('Outlier probability')
plt.title('Train data size analysis')
plt.legend()
plt.show()

##
# The number of samples will affect the threshold for outlier detection.
# We need to visualise how this changes
debug = True

# 0. 1k, filtering
train_data = np.random.normal(loc=-4.5, scale=1.2, size=1000)
# Compute score
score0 = detect_outlier_hist(train_data, test_data, debug=debug, filtering=True)

# 1. 10k, filtering
train_data = np.random.normal(loc=-4.5, scale=1.2, size=10000)
# Compute score
score1 = detect_outlier_hist(train_data, test_data, debug=debug, filtering=True)

# 2. 100k, no filtering
train_data = np.random.normal(loc=-4.5, scale=1.2, size=100000)
# Compute score
score2 = detect_outlier_hist(train_data, test_data, debug=debug, filtering=False)

# 2. 1000k, no filtering
train_data = np.random.normal(loc=-4.5, scale=1.2, size=1000000)
# Compute score
score3 = detect_outlier_hist(train_data, test_data, debug=debug, filtering=False)

# 2. 10000k, no filtering
train_data = np.random.normal(loc=-4.5, scale=1.2, size=10000000)
# Compute score
score4 = detect_outlier_hist(train_data, test_data, debug=debug, filtering=False)

# Plot
fig = plt.figure(figsize=(10, 6))
plt.plot(test_data, score0, label='1k samples, filter', linestyle='-', marker='.')
plt.plot(test_data, score1, label='10k samples, filter', linestyle='-', marker='.')
plt.plot(test_data, score2, label='100k samples, no filter', linestyle='-', marker='.')
plt.plot(test_data, score3, label='1000k samples, no filter', linestyle='-', marker='.')
plt.plot(test_data, score4, label='10000k samples, no filter', linestyle='-', marker='.')

plt.plot([test_data[0], test_data[-1]], [threshold, threshold], label='threshold', linestyle='-')

plt.xlabel('Sample Value')
plt.ylabel('Outlier probability')
plt.title('Train data size analysis')
plt.legend()
plt.show()

##
# The number of samples will affect the threshold for outlier detection.
# We need to visualise how the border value changes

# Keep same test data spanning whole distribution
test_data = np.array([3.5])
loc = 0
scale = 1

size_train = np.logspace(3, 7, num=50)

score = np.zeros(size_train.shape)
kstest_d = np.zeros(size_train.shape)

debug = False

for i, size in enumerate(size_train):
    if size > 1e4:
        filtering = False
    else:
        filtering = True

    train_data = np.random.normal(loc=loc, scale=scale, size=int(size))
    score[i] = detect_outlier_hist(train_data, test_data, debug=debug, filtering=filtering)[0]
    kstest_d[i] = kstest(test_data, train_data).statistic

# Plot
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(2, 1, 1)
ax.plot(size_train, score, label='hist', linestyle='-', marker='.')
ax.plot(size_train, kstest_d, label='ks', linestyle='-', marker='.')
ax.set_xscale('log')

plt.xlabel('Train sample size')
plt.ylabel('Outlier probability')
plt.title(f'Test value: {test_data[0]}')
plt.legend()
