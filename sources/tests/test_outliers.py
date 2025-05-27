from ephys_atlas import outliers
import numpy as np
import unittest

# Set random seed for reproducibility
np.random.seed(42)  # TODO this does not seem to work


class TestOutliersHistogram(unittest.TestCase):

    def test_usage(self):
        # Generate train data from a normal distribution
        train_data = np.random.normal(loc=-4.5, scale=1.2, size=2000)
        # Generate test data from a normal distribution
        test_data = np.random.normal(loc=-3.5, scale=0.4, size=60)
        # Compute score
        score = outliers.detect_outlier_hist(train_data, test_data)
        assert score.shape[0] == test_data.shape[0]

        score_out = np.array([
            0.08, 0.2 , 0.2 , 0.26, 0.34, 0.2 , 0.2 , 0.28, 0.34, 0.3 , 0.34,
            0.34, 0.34, 0.34, 0.08, 0.28, 0.34, 0.34, 0.2 , 0.2 , 0.2 , 0.34,
            0.36, 0.2 , 0.36, 0.34, 0.22, 0.2 , 0.34, 0.34, 0.5 , 0.14, 0.34,
            0.2 , 0.14, 0.28, 0.34, 0.62, 0.2 , 0.04, 0.34, 0.08, 0.26, 0.28,
            0.34, 0.36, 0.2 , 0.2 , 0.18, 0.04, 0.34, 0.08, 0.2 , 0.06, 0.34,
            0.48, 0.08, 0.06, 0.22, 0.28])

        np.testing.assert_almost_equal(score, score_out)

    def test_bimodal(self):
        # Generate train data from 2 normal distributions
        train_data = np.concatenate((
            np.random.normal(loc=-4.5, scale=1.2, size=2000),
            np.random.normal(loc=17.5, scale=2.2, size=1000)
        ))

        # Generate test data from a normal distribution
        test_data = np.random.normal(loc=-3.5, scale=0.4, size=60)
        # Add some clear outliers
        test_data = np.concatenate((test_data, np.array([5.4, 6.4, 0, -9.0])))

        # Compute score
        score = outliers.detect_outlier_hist(train_data, test_data)
        assert score[-1] == 1

    def test_pad_span(self):
        # If taking a test value very far out, the train histogram will have more padded sample points
        # We do not want this to influence the mean result of the score. Test to check the values don't change

        # Generate train data from a normal distribution
        train_data = np.random.normal(loc=-4.5, scale=1.2, size=2000)

        # Test some clear outliers
        test_data1 = np.array([-9.0, 3.3, -5.2, -7.8])
        test_data2 = np.array([-9.0, 3.3, -5.2, -1000])

        # Compute score
        score1 = outliers.detect_outlier_hist(train_data, test_data1)
        score2 = outliers.detect_outlier_hist(train_data, test_data2)

        assert score1[0] == score2[0]
        assert score1[1] == score2[1]
        assert score1[2] == score2[2]
