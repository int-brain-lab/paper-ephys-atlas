import numpy as np
from scipy.stats import multivariate_normal
from sklearn.utils.class_weight import compute_class_weight
from scipy.special import logsumexp
from scipy.linalg import cholesky, solve_triangular


def safe_log(x):
    return np.log(x + 1e-20)


def safe_divide(a, b):
    return a / (b + 1e-20)


class GMM_encode_decode:
    def __init__(self, means, covariances, n_regions):
        # assert means.shape == covariances.shape(np.array([0, 1]))
        self.means = means.copy()
        self.covariances = covariances.copy()
        self.precision = np.linalg.inv(self.covariances)
        self.n_components = means.shape[0]
        self.n_regions = n_regions
        self.weight = np.random.rand(self.n_components, self.n_regions)
        self.weight = self.weight / (np.sum(self.weight, axis=0)[None, :])

    def fit(self, X, X_region, n_iter=50, region_iter=False):
        """
        fit the GMM either updating the parameters one region at a time (regions_iter == True) or all at the same time (regions_iter == False).
        """
        L = []
        for i in range(n_iter):
            # print(self.log_likelihood(Phi_i, X, X_region))
            if region_iter == False:
                # E-step
                Phi_i = self.Phi(X, X_region)
                L.append(self.gaussian_weighted_log_likelihood(Phi_i, X, X_region))
                # M-step
                self.centroid_update(Phi_i, X, self.means, self.covariances)
                self.precision = np.linalg.inv(self.covariances)
                self.weight_update(Phi_i, X_region)
            else:
                region_batch = np.arange(self.n_regions)
                np.random.shuffle(region_batch)
                for r in list(region_batch):
                    # E-step
                    Phi_i = self.Phi(X, X_region)
                    L.append(self.gaussian_weighted_log_likelihood(Phi_i, X, X_region))
                    # M-step
                    self.centroid_update(
                        Phi_i,
                        X,
                        self.means,
                        self.covariances,
                        region=r,
                        X_region=X_region,
                    )
                    self.precision = np.linalg.inv(self.covariances)
                    self.weight_update(Phi_i, X_region, region=r)
        return L

    def get_component_assignment(self, X, X_region):
        """
        Get the component assignment for each sample in X.
        """
        Phi_i = self.Phi(X, X_region)
        return np.argmax(Phi_i, axis=1)

    def Phi(self, X, X_region):
        phi = np.zeros((X.shape[0], self.n_components))
        for i in range(self.n_components):
            mean = self.means[i, :]
            covariances = self.covariances[i, :, :]
            assert np.all(np.linalg.eigvals(covariances) > 0)
            phi[:, i] = np.multiply(
                self.weight[i, X_region],
                multivariate_normal.pdf(X, mean=mean, cov=covariances),
            )
        return phi / np.sum(phi, axis=1)[:, None]

    def decode_Phi(self, X, channel_idx, p, nu_c, nu, means, covariances):
        # phi = np.zeros((X.shape[0], self.n_components))
        # for i in range(self.n_components):
        #     mu = means[i, :]
        #     cov = covariances[i, :, :]
        #     # assert np.all(np.linalg.eigvals(cov) > 0)

        #     phi[:, i] = np.exp(
        #         (nu * safe_log(self.weight[i, :])).sum()
        #     ) * multivariate_normal.pdf(X, mean=mu, cov=cov)

        # phi = phi / (np.sum(phi, axis=1) + 1e-10)[:, None]

        eps = 1e-10

        # Optional: regularize covariances once up front
        # covariances[i] += 1e-6 * np.eye(covariances[i].shape[0])

        N = X.shape[0]
        K = self.n_components
        log_phi = np.empty((N, K))

        # If nu is a vector over regions (length R), pre-log weights once.
        log_w = np.log(self.weight + eps)  # (K, R)

        for i in range(K):
            mu = means[i]
            cov = covariances[i]
            # Stable log-pdf
            log_pdf = multivariate_normal.logpdf(X, mean=mu, cov=cov)  # (N,)

            # Region-mix term. If nu is the same for all samples and length R:
            #   log_mix_i = sum_r nu[r] * log weight[i, r]
            # If nu is per-sample shape (N, R), use a row-wise dot instead.
            if nu.ndim == 1:
                log_mix_i = float(np.dot(nu, log_w[i]))  # scalar
                log_phi[:, i] = log_pdf + log_mix_i
            else:
                # nu shape (N, R)
                log_phi[:, i] = log_pdf + (nu @ log_w[i])

        # Normalize in log-space: responsibilities
        log_Z = logsumexp(log_phi, axis=1, keepdims=True)  # (N,1)
        phi = np.exp(log_phi - log_Z)  # rows sum to 1, no underflow to all-zeros

        for c in range(len(self.channel_order)):
            in_channel_idx = np.where(channel_idx == self.channel_order[c])[0]
            y_tilde = np.multiply(
                p,
                np.exp(
                    np.dot(
                        np.sum(phi[in_channel_idx, :], axis=0), safe_log(self.weight)
                    )
                ),
            )  # shape C x K element-wise multiply
            nu_c[c, :] = safe_divide(y_tilde, np.sum(y_tilde))
            nu[in_channel_idx, :] = nu_c[c, :][None, :]
        return phi, nu_c, nu

    def centroid_update(self, Phi, X, means, covariances, region=None, X_region=None):
        # print(np.sum(Phi, axis = 1))
        if region is None:
            region_idx = slice(None)
        else:
            assert region in list(np.arange(self.n_regions))
            if X_region is None:
                raise ValueError("Provide region information for centroid update!")
            region_idx = np.where(X_region == region)[0]

        n = np.sum(Phi[region_idx, :], axis=0)
        means[:, :] = np.matmul(Phi[region_idx, :].T, X[region_idx, :]) / n[:, None]
        n = np.sum(Phi, axis=0)

        for j in range(self.n_components):
            covariances[j, :, :] = (
                np.matmul(
                    np.multiply(Phi[:, j][None, :], (X - means[j, :]).T),
                    X - means[j, :],
                )
                / n[j]
            )

    def weight_update(self, Phi, X_region, region=None):
        if region is None:
            regions_check = range(self.n_regions)
        else:
            regions_check = [region]
        for k in regions_check:
            # print(X_region)
            in_region_idx = np.where(X_region == k)[0]
            n = np.sum(Phi[in_region_idx, :], axis=0)
            # print(in_region_idx)
            self.weight[:, k] = n / len(in_region_idx)
        # print(self.weight)

    def gaussian_weighted_log_likelihood(self, Phi, X, X_region):
        det_precision = np.zeros((self.n_components, 1))
        for i in range(self.n_components):
            det_precision[i] = np.linalg.det(self.precision[i, :, :])
        c = 0
        for i in range(Phi.shape[0]):
            for j in range(self.n_components):
                c += (
                    Phi[i, j]
                    * 1
                    / 2
                    * (
                        np.matmul(
                            np.matmul(
                                X[i, :] - self.means[j, :], self.precision[j, :, :]
                            ),
                            (X[i, :] - self.means[j, :]).T,
                        )
                        - np.log(self.weight[j, X_region[i]])
                    )
                )

        return np.sum(np.matmul(Phi, 1 / 2 * np.log(det_precision))) - c

    def decode_elbo(self, X, means, covariances, Phi_c, nu, nu_c, p):
        """
        compute the evidence lower bound for region decoding
        inputs:
            - X: input features, NxD
            - means: GMM means, KxD
            - covariances: GMM covariances, KxDxD
            - Phi_c: NxK, probability of each waveform belonging to each component
            - nu: NxR, probability of each waveform belonging to each region
            - nu_c: CxR, probability of each channel belonging to each region
            - p: Rx1, prior probability of each region
        """
        N, D = X.shape
        K = means.shape[0]
        R = nu.shape[1]

        # --- 1) N×K Gaussian likelihoods
        log_ll = self.compute_log_likelihoods(X, means, covariances)  # (N, K)
        assert Phi_c.shape == (N, K), "Phi_c must be N×K"

        # --- 2) N×K mixing term via regions: (nu @ log(weight^T)) is N×K
        # self.weight is (K, R) ⇒ self.weight.T is (R, K)
        log_weight_RT = safe_log(self.weight.T)  # (R, K)
        assert log_weight_RT.shape == (R, K)
        assert nu.shape == (N, R)
        nk_mix = nu @ log_weight_RT  # (N, K)

        # --- 3) C×R prior over regions (channel-level term)
        p = np.asarray(p).reshape(-1)  # (R,)
        log_p = safe_log(p)[None, :]  # (1, R), broadcasts to (C, R)
        assert nu_c.shape[1] == R

        # --- 4) minus entropies
        phi_entropy = np.einsum("ij,ij->", safe_log(Phi_c), Phi_c)  # (N, K)
        nu_entropy = nu * safe_log(nu)  # (N, R)

        # --- ELBO scalar: sum N×K terms + sum C×R term
        term_data = (Phi_c * log_ll).sum()  # (N,K) → scalar
        term_mix = (Phi_c * nk_mix).sum()  # (N,K) → scalar
        term_prior_channels = (nu * log_p).sum()  # (N,R) → scalar
        term_phi_entropy = -phi_entropy.sum()
        term_nu_entropy = -nu_entropy.sum()  # scalar

        return (
            term_data
            + term_mix
            + term_prior_channels
            + term_phi_entropy
            + term_nu_entropy,
        )

    def compute_log_likelihoods(self, X, means, covariances, eps=1e-10):
        """
        Compute log-likelihoods of N samples under K multivariate normal components, stably.

        Args:
            X: (N, D) data
            means: (K, D) mean vectors
            covariances: (K, D, D) covariance matrices
            eps: small value to ensure positive definiteness

        Returns:
            log_ll: (N, K) log-likelihood matrix
        """
        N, D = X.shape
        K = means.shape[0]
        log_ll = np.empty((N, K))
        log_2pi = D * np.log(2 * np.pi)

        for k in range(K):
            mean = means[k]
            cov = covariances[k]

            # Ensure positive definiteness
            cov_reg = cov + eps * np.eye(D)

            try:
                L = cholesky(cov_reg, lower=True)
            except np.linalg.LinAlgError:
                raise RuntimeError(
                    f"Covariance matrix at component {k} is not positive definite."
                )

            # Compute log(det(cov)) using Cholesky: det = prod(diag(L))^2
            log_det_cov = 2.0 * np.sum(np.log(np.diag(L)))

            # Compute (X - mean)
            diff = X - mean  # shape (N, D)

            # Solve L * y = diff.T => y = L⁻¹ (X - μ).T
            # Then compute squared Mahalanobis distance: sum(y^2) along axis=0
            y = solve_triangular(L, diff.T, lower=True)  # shape (D, N)
            quad_form = np.sum(y**2, axis=0)  # shape (N,)

            log_ll[:, k] = -0.5 * (log_2pi + log_det_cov + quad_form)

        return log_ll  # shape: (N, K)

    def region_decode(self, input_feature, channel_idx, n_iter=50):
        """
        determine which region we are looking at based on the input waveform features of size Nx3,
        where each waveform corresponds to a unique channel in channel_idx.
        For each channel, we gather the waveforms within a certain neighborhood (e.g., 5 channels) and use their features
        fix component weights to be the results from encoding training
        """
        # assert ran encode first
        mu = self.means.copy()
        conv = self.covariances.copy()
        prec = self.precision.copy()
        N, _ = np.shape(input_feature)  # N is the number of waveforms
        self.channel_order = np.unique(channel_idx)
        n_channel = self.channel_order.shape[0]  # C is the number of channels
        nu_c = np.random.rand(n_channel, self.n_regions)  # random [0,1)
        nu_c = nu_c / nu_c.sum(axis=1, keepdims=True)  # normalize each row to sum=1
        nu = np.zeros(
            (N, self.n_regions)
        )  # for each waveform, the probability of being in each region, waveforms on the same channel have the same nu
        for i in range(n_channel):
            channel_mask = channel_idx == self.channel_order[i]
            nu[channel_mask, :] = nu_c[i, :][None, :]

        p = np.random.rand(self.n_regions)
        p /= np.sum(p)

        L = []
        (
            L_term_data,
            L_term_mix,
            L_term_prior_channels,
            L_term_phi_entropy,
            L_term_nu_entropy,
        ) = ([], [], [], [], [])
        for i in range(n_iter):
            print(i)
            Phi_c, nu_c, nu = self.decode_Phi(
                input_feature, channel_idx, p, nu_c, nu, mu, conv
            )
            # self.centroid_update(Phi_c, input_feature, mu, conv)
            prec = np.linalg.inv(conv)
            p = np.sum(nu_c, axis=0) / n_channel
            L.append(self.decode_elbo(input_feature, mu, conv, Phi_c, nu, nu_c, p))

        return (
            Phi_c,
            nu_c,
            mu,
            conv,
            prec,
            L,
        )

    def compute_weight_matrix(self, input_feature, channel_idx, n_channel):
        """
        compute the weight matrix for region decoding based on the input waveform features of size Nx3,
        where each waveform corresponds to a unique channel in channel_idx.
        return the weight matrix of size n_channel x K components
        """
        N, D = input_feature.shape
        K = self.n_components
        unique_channels = np.unique(channel_idx)

        pdf = np.empty((N, K))

        for k in range(K):
            rv = multivariate_normal(
                mean=self.means[k], cov=self.covariances[k], allow_singular=True
            )
            pdf[:, k] = rv.pdf(input_feature)
        # Step 1: Compute N × K PDF values
        ll = pdf

        # Step 2: Normalize to get posteriors (soft assignment)
        posterior = ll / (np.sum(ll, axis=1, keepdims=True) + 1e-10)  # shape: (N, K)

        # Step 3: Aggregate by channel
        weight_matrix = np.zeros((n_channel, K))
        for i, ch in enumerate(unique_channels):
            idx = np.where(channel_idx == ch)[0]
            weight_matrix[ch] = np.mean(posterior[idx], axis=0)
        return weight_matrix  # shape: (n_channel, K)

    def generate_data(self, X_region):
        """
        generate a synthesized dataset using the GMM given brain regions of the neurons
        """
        N = len(X_region)
        cluster_pick_val = np.random.uniform(size=N)
        weight_cumsum = np.cumsum(self.weight, axis=0)

        feature_dim = self.means.shape[1]
        generated_data = np.zeros([N, feature_dim])
        for i in range(self.n_regions):
            region_idx = np.where(X_region == i)[0]
            bins = np.insert(weight_cumsum[:, i], 0, 0)
            for j in range(self.n_components):
                clu_idx = np.where(
                    (cluster_pick_val[region_idx] >= bins[j])
                    & (cluster_pick_val[region_idx] < bins[j + 1])
                )[0]
                generated_data[region_idx[clu_idx], :] = multivariate_normal.rvs(
                    mean=self.means[j],
                    cov=self.covariances[j],
                    size=len(clu_idx),
                    # random_state=42,
                )
        return generated_data

    def _per_sample_score(self, X, X_region, eps=1e-12):
        """
        Per-sample log-likelihood for a region-conditional mixture.

        X:        (N, D)
        X_region: (N,) region id per sample (int)
        self.weight: (K, R) where weight[j, r] = mixture weight of component j in region r
        self.means: (K, D)
        self.covariances: (K, D, D)
        """
        X = np.asarray(X)
        X_region = np.asarray(X_region).astype(np.int64)

        N, D = X.shape
        K = self.n_components

        # Gather per-sample mixture weights: w[i, j] = weight[j, region_i]
        # self.weight is (K, R) -> transpose to (R, K) then index by (N,) -> (N, K)
        W = np.asarray(self.weight).T[X_region]  # (N, K)
        W = np.clip(W, eps, None)  # avoid log(0)
        # Optional (only if you expect rows should sum to 1):
        # W = W / W.sum(axis=1, keepdims=True)

        # Compute component logpdfs for all samples: (N, K)
        logpdfs = np.empty((N, K), dtype=np.float64)
        for j in range(K):
            rv = multivariate_normal(
                mean=self.means[j], cov=self.covariances[j], allow_singular=True
            )
            logpdfs[:, j] = rv.logpdf(X)

        # log p(x_i) = logsumexp_j( log w_ij + log N(x_i | j) )
        ll = logsumexp(logpdfs + np.log(W), axis=1)  # (N,)
        return ll

    def score(self, X, X_region):
        """
        get the average log likelihood of the dataset
        """
        log_likelihoods = self._per_sample_score(X, X_region)
        return np.mean(log_likelihoods)

    def feature_expectation_from_region(self, region):
        """
        compute the expected feature value given the region
        """
        expected_feature = np.zeros(self.means.shape[1])
        for k in range(self.n_components):
            expected_feature += self.weight[k, region] * self.means[k, :]
        return expected_feature


def make_neighbor_multi_wfs_input(features, wfs_loc, depths, neighbor_range=100):
    """
    make inputs for region decoding by taking the closest waveforms at each depth.
    inputs:
            - features: spike features of shape Nx3
            - wfs_loc: depth localizations of the waveforms in the same order as wfs, in um
            - depth: depths in um for output, have size C
            - neighbor_range: range in um to consider as neighbors
    output: - feature of shape N_newx3, with waveform features on each channel concatenated together
            - channel_idx: channel index for each waveform, of size N_new
    """
    # --- Input validation & normalization
    features = np.asarray(features)
    wfs_loc = np.asarray(wfs_loc).reshape(-1)
    depths = np.asarray(depths).reshape(-1)

    if features.ndim != 2 or features.shape[1] != 3:
        raise ValueError(f"`features` must have shape (N, 3), got {features.shape}")
    if wfs_loc.ndim != 1 or wfs_loc.shape[0] != features.shape[0]:
        raise ValueError("`wfs_loc` must be 1D with same length as features.shape[0]")
    if depths.ndim != 1:
        raise ValueError("`depths` must be 1D")
    if features.shape[0] == 0 or depths.shape[0] == 0:
        # Nothing to do
        return features[:0], np.array([], dtype=int)

    # --- Sort by wfs_loc once (improves per-depth neighbor lookup)
    order = np.argsort(wfs_loc)
    wfs_loc_sorted = wfs_loc[order]
    feats_sorted = features[order]

    selected_feats = []
    selected_chans = []

    for c, d in enumerate(depths):
        # Window bounds in the sorted array via binary search
        left = np.searchsorted(wfs_loc_sorted, d - neighbor_range, side="right")
        right = np.searchsorted(wfs_loc_sorted, d + neighbor_range, side="left")

        if left < right:
            # We have neighbors in-window
            sel = feats_sorted[left:right]
            selected_feats.append(sel)
            selected_chans.append(np.full(sel.shape[0], c, dtype=int))
        # else:
        #     # Fallback: single closest waveform to depth d
        #     pos = np.searchsorted(wfs_loc_sorted, d, side="left")
        #     # Candidates: pos-1 and pos (clamp to valid)
        #     cand_left = max(pos - 1, 0)
        #     cand_right = min(pos, wfs_loc_sorted.shape[0] - 1)
        #     if abs(wfs_loc_sorted[cand_left] - d) <= abs(wfs_loc_sorted[cand_right] - d):
        #         idx = cand_left
        #     else:
        #         idx = cand_right
        #     selected_feats.append(feats_sorted[idx:idx+1])
        #     selected_chans.append(np.array([c], dtype=int))

    if len(selected_feats) != 0:
        features_new = np.concatenate(selected_feats, axis=0)
        channel_idx = np.concatenate(selected_chans, axis=0)
    else:
        features_new = []
        channel_idx = np.array([], dtype=int)

    assert len(features_new) == len(channel_idx)

    return features_new, channel_idx
