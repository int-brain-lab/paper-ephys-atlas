import numpy as np
import torch
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import multivariate_normal
from scipy.special import logsumexp


class GMMEncoder:
    """
    Gaussian Mixture Model for encoding neuron features with MERFISH-dependent weights.
    """

    def __init__(
        self,
        means: np.ndarray,
        covariances: np.ndarray,
        n_classes: int,
        weight_init: None | np.ndarray = None,
    ):
        self.means = means.copy()  # (K, D)
        self.covariances = covariances.copy()  # (K, D, D)
        self.precision = np.linalg.inv(self.covariances)
        self.n_components = means.shape[0]

        if weight_init is not None:
            assert weight_init.shape == (
                self.n_components,
                n_classes,
            ), "weight_init must be of shape (n_components, n_classes)"
            self.conversion_matrix = torch.nn.Parameter(
                torch.log(torch.tensor(weight_init, dtype=torch.float32) + 1e-10),
                requires_grad=True,
            )
        else:
            # Conversion matrix M: log-weights for each component given class
            self.conversion_matrix = torch.nn.Parameter(
                torch.ones((self.n_components, n_classes), dtype=torch.float32),
                requires_grad=True,
            )

    @staticmethod
    def _to_tensor(x: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x
        return torch.tensor(x, dtype=torch.float32)

    def fit(self, X: np.ndarray, X_merfish: np.ndarray, n_iter: int = 50):
        """
        Run EM algorithm to fit the model.
        Returns:
            list of log-likelihoods per iteration
        """
        assert X.shape[0] == X_merfish.shape[0], "Mismatch in number of samples"
        log_likelihoods = []
        X_merfish = self._to_tensor(X_merfish)

        optimizer = torch.optim.Adam([self.conversion_matrix], lr=0.01)
        for i in range(n_iter):
            Phi_i = self.Phi(X, X_merfish)  # E-step
            log_likelihoods.append(self.gaussian_weighted_log_likelihood(Phi_i, X))

            self.centroid_update(Phi_i, X, self.means, self.covariances)  # M-step (GMM)
            self.precision = np.linalg.inv(self.covariances)

            self.mstep_update_M(
                X_merfish=X_merfish,
                M=self.conversion_matrix,
                r=torch.tensor(Phi_i, dtype=torch.float32),
                optimizer=optimizer,
                steps=500,
            )
        self.weight = (
            self.compute_weight_from_M(self.conversion_matrix, X_merfish)
            .detach()
            .cpu()
            .numpy()
        )

        return log_likelihoods

    def compute_weight_from_M(
        self, M: torch.Tensor, X_merfish: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute component weights for each data point based on MERFISH features and conversion matrix.
        """
        W = torch.softmax(M, dim=0)  # (K, C)
        S = W @ X_merfish.T  # (K, N)
        weight = S / (S.sum(dim=0, keepdim=True) + 1e-10)  # (K, N)
        return weight.T  # (N, K)

    def Phi(self, X: np.ndarray, X_merfish: np.ndarray | torch.Tensor) -> np.ndarray:
        """
        Compute responsibilities (soft cluster assignments) for each data point.
        """
        X_merfish = self._to_tensor(X_merfish)
        self.weight = (
            self.compute_weight_from_M(self.conversion_matrix, X_merfish)
            .detach()
            .cpu()
            .numpy()
        )
        N, D = X.shape
        K = self.n_components

        phi = np.zeros((N, K))
        cov_det = 1.0 / np.linalg.det(self.precision)
        norm_const = 1.0 / np.sqrt((2 * np.pi) ** D * cov_det)

        for k in range(K):
            diff = X - self.means[k]
            exponent = -0.5 * np.sum(diff @ self.precision[k] * diff, axis=1)
            phi[:, k] = self.weight[:, k] * norm_const[k] * np.exp(exponent)

        phi /= phi.sum(axis=1, keepdims=True)
        return phi

    def get_component_assignment(
        self, X: np.ndarray, X_merfish: np.ndarray | torch.Tensor
    ) -> np.ndarray:
        """
        Get the component assignment for each data point based on the highest responsibility.
        """
        phi = self.Phi(X, X_merfish)
        return np.argmax(phi, axis=1)

    def centroid_update(
        self, Phi: np.ndarray, X: np.ndarray, means: np.ndarray, covariances: np.ndarray
    ):
        """
        Update GMM component means and covariances using the current responsibilities.
        """
        n_k = Phi.sum(axis=0)
        means[:] = (Phi.T @ X) / n_k[:, None]

        for k in range(self.n_components):
            diff = X - means[k]
            covariances[k] = (Phi[:, k][:, None] * diff).T @ diff / n_k[k]

    def mstep_update_M(
        self,
        X_merfish: torch.Tensor,
        M: torch.Tensor,
        r: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        steps: int = 5,
        tol: float = 1e-3,
        eps: float = 1e-12,
    ):
        """Update the conversion matrix M by minimizing the unregularized
        negative expected log-likelihood with Adam.
        """
        assert M.requires_grad
        L = []
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            pi_i = self.compute_weight_from_M(M, X_merfish)
            loss = -(r * (pi_i + eps).log()).sum()
            loss.backward()
            optimizer.step()
            L_diff = np.inf if len(L) == 0 else abs(L[-1] - loss.item())
            if L_diff < tol:
                break
            L.append(loss.item())

        with torch.no_grad():
            pi_i = self.compute_weight_from_M(M, X_merfish)
            elbo_prior = (r * (pi_i + eps).log()).sum().item()
        return {"elbo_prior": elbo_prior}

    def gaussian_weighted_log_likelihood(self, Phi: np.ndarray, X: np.ndarray) -> float:
        """
        Compute the expected complete log-likelihood under current responsibilities.
        """
        det_precision = np.linalg.det(self.precision)
        term1 = np.sum(Phi @ (0.5 * np.log(det_precision))[:, None])

        diff = X[:, np.newaxis, :] - self.means[np.newaxis, :, :]  # (N, K, D)
        quad = np.einsum("nkd,kde,nke->nk", diff, self.precision, diff)  # (N, K)
        term2 = np.sum(Phi * (0.5 * quad - np.log(self.weight + 1e-12)))

        return term1 - term2

    def compute_log_likelihoods(
        self,
        X: np.ndarray,
        means: np.ndarray,
        covariances: np.ndarray,
        eps: float = 1e-10,
    ) -> np.ndarray:
        """
        Compute per-component log-likelihoods for each data point.
        """
        N, D = X.shape
        K = means.shape[0]
        log_ll = np.empty((N, K))
        log_2pi = D * np.log(2 * np.pi)

        for k in range(K):
            mean = means[k]
            cov = covariances[k] + eps * np.eye(D)

            try:
                L = cholesky(cov, lower=True)
            except np.linalg.LinAlgError:
                raise RuntimeError(f"Covariance matrix at component {k} is not PD.")

            log_det_cov = 2.0 * np.sum(np.log(np.diag(L)))
            diff = X - mean
            y = solve_triangular(L, diff.T, lower=True)
            quad_form = np.sum(y**2, axis=0)

            log_ll[:, k] = -0.5 * (log_2pi + log_det_cov + quad_form)

        return log_ll

    def _per_sample_score(self, X: np.ndarray, X_merfish: np.ndarray | torch.Tensor, eps=1e-12):
        """
        Return per-sample log-likelihood under a mixture with per-sample weights.
        X: (N, D), X_merfish: (N, C)
        """
        X_merfish = self._to_tensor(X_merfish)
        with torch.no_grad():
            weight = self.compute_weight_from_M(self.conversion_matrix, X_merfish)
            weight = weight.detach().cpu().numpy()

        weight = np.clip(weight, eps, None)
        N, D = X.shape
        K = self.n_components
        logpdfs = np.empty((N, K), dtype=np.float64)
        for j in range(K):
            rv = multivariate_normal(
                mean=self.means[j], cov=self.covariances[j], allow_singular=True
            )
            logpdfs[:, j] = rv.logpdf(X)

        # log-likelihood per sample: (N,)
        ll = logsumexp(logpdfs + np.log(weight), axis=1)
        return ll

    def score(self, X: np.ndarray, X_merfish: np.ndarray | torch.Tensor) -> float:
        """
        get the average log likelihood of the dataset
        """
        per_sample_ll = self._per_sample_score(X, X_merfish)
        return np.mean(per_sample_ll)

    def generate_data(self, X_merfish: np.ndarray) -> np.ndarray:
        """
        generate a synthesized dataset using the GMM given local Merfish distribution of the neurons
        X_merfish spans all volumns in the brain, of shape D x N
        """
        N = X_merfish.shape[1]
        generated_data = np.zeros(
            (X_merfish.shape[1], self.means.shape[1])
        )  # (n_volumes, n_features)
        weight = (
            self.compute_weight_from_M(
                self.conversion_matrix, torch.tensor(X_merfish.T, dtype=torch.float32)
            )
            .detach()
            .cpu()
            .numpy()
        )
        weight_cumsum = np.cumsum(weight, axis=1)
        bins = np.insert(
            weight_cumsum, 0, 0, axis=1
        )  # append 0 at the beginning to form bins
        cluster_pick_val = np.random.uniform(size=N)
        for j in range(self.n_components):
            clu_idx = np.where(
                (cluster_pick_val >= bins[:, j]) & (cluster_pick_val < bins[:, j + 1])
            )[0]
            generated_data[clu_idx, :] = multivariate_normal.rvs(
                self.means[j],
                self.covariances[j],
                size=len(clu_idx),
            )

        return generated_data

    def feature_expectation_from_merfish(self, X_merfish: np.ndarray) -> np.ndarray:
        """
        compute the expected feature vector given local Merfish distribution of the neurons
        X_merfish spans all volumns in the brain, of shape D x N
        """
        N = X_merfish.shape[1]
        expected_features = np.zeros(
            (X_merfish.shape[1], self.means.shape[1])
        )  # n_volumes x n_features
        weight = (
            self.compute_weight_from_M(
                self.conversion_matrix, torch.tensor(X_merfish.T, dtype=torch.float32)
            )
            .detach()
            .cpu()
            .numpy()
        )
        for j in range(self.n_components):
            expected_features += weight[:, j : j + 1] * self.means[j : j + 1, :]

        return expected_features

    def posterior_merfish_type(
        self, X: np.ndarray, X_merfish: np.ndarray, eps: float = 1e-12
    ) -> np.ndarray:
        """
        input:
        - X: waveform features for each neuron
        - X_merfish: Merfish type distribution at each neuron location

        output:
        - posterior probabilities of each neuron belonging to each Merfish type
        """
        # 1) prior p(t | l)
        X_merfish = np.clip(X_merfish, eps, None)
        X_merfish = X_merfish / np.sum(X_merfish, axis=1, keepdims=True)  # (N,T)
        log_prior_t = np.log(X_merfish)  # (N,T)

        # 2) type->component map W[k,t] = p(k | t)
        W = torch.softmax(self.conversion_matrix, dim=0)  # (K,T), columns sum to 1
        W_np = np.clip(W.detach().cpu().numpy(), eps, 1.0)
        log_W = np.log(W_np)  # (K,T)

        # 3) component likelihood log p(x | k)
        log_px_k = self.compute_log_likelihoods(
            X, self.means, self.covariances
        )  # (N,K)  **must be log-likelihood**

        # 4) log p(x | t) = logsumexp_k [log p(x|k) + log p(k|t)]
        log_px_t = logsumexp(log_px_k[:, :, None] + log_W[None, :, :], axis=1)  # (N,T)

        # 5) posterior up to normalization: log p(t|x,l) ∝ log prior + log p(x|t)
        log_post_unnorm = log_prior_t + log_px_t  # (N,T)

        # 6) normalize over t
        logZ = logsumexp(log_post_unnorm, axis=1, keepdims=True)  # (N,1)
        post_t = np.exp(log_post_unnorm - logZ)  # (N,T)
        return post_t
