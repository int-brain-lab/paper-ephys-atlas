import numpy as np
from scipy.signal import find_peaks
from scipy.stats import multivariate_normal
from scipy import signal


def find_single_wf_peak_trough(waveform, th=0.2):
    """
    input: 1d single channel waveform of size T.
    output: peak and trough loc and value
    """
    max_abs_val = np.max(np.abs(waveform))
    peaks, _ = find_peaks(waveform, height=th * max_abs_val)
    troughs, _ = find_peaks(-waveform, height=th * max_abs_val)

    if len(troughs) == 0:
        troughs = np.array([np.argmin(waveform)])

    if len(peaks) == 0:
        peaks = np.array([np.argmax(waveform)])

    peak_vals = waveform[peaks]
    trough_vals = waveform[troughs]
    return peaks, peak_vals, troughs, trough_vals


def check_sigle_wf_somatic(peakLoc, troughLoc, PKS, TRS):
    """
    evaluate whether a waveform comes from a non-somatic unit or not
    identify as somatic if maximum peak is after trough and maximum absolute peak value is smaller than the absolute trough value
    """
    if len(peakLoc) > 1:
        maxpeakLoc = peakLoc[np.argmax(PKS)]
    else:
        maxpeakLoc = peakLoc

    if len(troughLoc) > 1:
        mintroughLoc = troughLoc[np.argmin(TRS)]
    else:
        mintroughLoc = troughLoc

    if (np.max(PKS) > np.max(-TRS)) or (maxpeakLoc < mintroughLoc):
        return 0
    else:
        return 1


def check_multi_wfs_somatic(wfs, th=0.2):
    """
    input: wfs: NxT matrix
    output: a vector of size N checking whether the waveforms are somatic of not
    """
    N = np.shape(wfs)[0]
    issomatic = np.zeros(N)
    for i in range(N):
        wf = wfs[i]
        peaks, peak_vals, troughs, trough_vals = find_single_wf_peak_trough(wf, th)
        issomatic[i] = check_sigle_wf_somatic(peaks, troughs, peak_vals, trough_vals)
    return issomatic


def peak_time_add_noise(
    peak_time, peak_val, alpha=1 / 2, cutoff=5, T=121, trough_time=42, seed=42
):
    """
    input: 1D integer np.array of the detected peak time
    alpha: the std of the Gaussian noise added
    cutoff: maximum noise added
    """
    np.random.seed(seed=seed)
    noise = np.random.normal(0, 1, len(peak_time))
    noise = noise * 1 / np.sqrt(np.abs(peak_val)) * alpha
    # noise = noise * alpha

    noisy_peak_time = peak_time + np.where(noise < 5, noise, cutoff)
    noisy_peak_time = np.where(
        (noisy_peak_time > trough_time) & (noisy_peak_time < T),
        noisy_peak_time,
        peak_time,
    )

    return noisy_peak_time


def multivariate_gaussian_KL(mu1, mu2, cov1, cov2, d=3):
    """
    compute closed form KL-divergence of two multivariate Gaussian distriibutions
    https://stats.stackexchange.com/questions/60680/kl-divergence-between-two-multivariate-gaussians
    """
    return (
        1
        / 2
        * (
            np.log(np.linalg.det(cov2) / np.linalg.det(cov1))
            - d
            + np.trace(np.matmul(np.linalg.inv(cov2), cov1))
            + np.matmul(np.matmul((mu2 - mu1).T, np.linalg.inv(cov2)), (mu2 - mu1))
        )
    )


def multivariate_gaussian_JS(mu1, mu2, cov1, cov2, n_samples=10**5, seed=42):
    """
    compute the JS-divergence between two multivariate Gaussian distribution using MC sampling
    https://stats.stackexchange.com/questions/345915/trying-to-implement-the-jensen-shannon-divergence-for-multivariate-gaussians
    """
    distribution_p = multivariate_normal(mean=mu1, cov=cov1)
    distribution_q = multivariate_normal(mean=mu2, cov=cov2)

    np.random.seed(seed=seed)
    X = distribution_p.rvs(n_samples)
    p_X = distribution_p.pdf(X)
    q_X = distribution_q.pdf(X)
    log_mix_X = np.log2(p_X + q_X)

    np.random.seed(seed=seed)
    Y = distribution_q.rvs(n_samples)
    p_Y = distribution_p.pdf(Y)
    q_Y = distribution_q.pdf(Y)
    log_mix_Y = np.log2(p_Y + q_Y)

    return (
        np.log2(p_X).mean()
        - (log_mix_X.mean() - np.log2(2))
        + np.log2(q_Y).mean()
        - (log_mix_Y.mean() - np.log2(2))
    ) / 2


def get_multi_CH_wfs_popeye(
    ephys_atlas_templates_dir, pids, uuids, CH_N=17, probe_CH_N=384
):
    """
    get multi-channel wfs on Popeye, ordered according to uuids
    """
    unique_pids = np.unique(pids)
    multi_CH_wfs = np.zeros([len(pids), 121, CH_N])

    if CH_N // 2 == 0:
        raise ValueError("The channel number should be an odd number!")

    for pid in unique_pids:
        path = (
            ephys_atlas_templates_dir
            + "/"
            + pid
            + "/"
            + pid
            + "_ks_template_region.npz"
        )

        data = np.load(path, allow_pickle=True)
        file_uuids = data["uuid"]
        templates = data["templates"]

        templates = clean_wfs_artifects(templates)

        idx = np.where(np.isin(uuids, file_uuids))[0]
        idx_in = np.where(np.isin(file_uuids, uuids))[0]

        assert len(idx) == len(idx_in)

        templates = templates[idx_in, :, :]
        templates = np.pad(
            templates, ((0, 0), (0, 0), (0, 1)), "constant", constant_values=np.nan
        )

        ptps = np.ptp(templates, 1)
        max_CH = np.nanargmax(ptps, 1)

        unfold_idx = np.arange(len(templates))[None, :].repeat(CH_N, 1).reshape(-1)
        maxchans_unfold = (
            max_CH[:, None] + np.arange(-(CH_N - 1), CH_N, 2)[None, :]
        ).flatten()

        nan_idx = np.where(
            (maxchans_unfold < 0) | (maxchans_unfold > (probe_CH_N - 1))
        )[0]
        maxchans_unfold[nan_idx] = probe_CH_N
        wfs_multi_maxchan = (
            templates[unfold_idx, :, maxchans_unfold]
            .reshape(-1, CH_N, 121)
            .swapaxes(1, 2)
        )

        multi_CH_wfs[idx, :, :] = wfs_multi_maxchan

    return multi_CH_wfs


def get_aligned_multi_CH_wfs_popeye(
    ephys_atlas_templates_dir, pids, uuids, CH_N=17, probe_CH_N=384
):
    """
    get multi-channel wfs on Popeye, ordered according to uuids
    """
    multi_CH_wfs = get_multi_CH_wfs_popeye(
        ephys_atlas_templates_dir, pids, uuids, CH_N=CH_N, probe_CH_N=probe_CH_N
    )
    normalized_wfs = multi_CH_wfs / (
        np.nanmax(np.abs(multi_CH_wfs[:, :, (CH_N - 1) // 2]), 1)[:, None, None]
    )
    aligned_multi_CH_wfs = align_multichan_spikes(normalized_wfs)

    return aligned_multi_CH_wfs


def align_multichan_spikes(wfs, T=121, peak_T=42, CH_N=17):
    """
    input: waveforms of shape NxT
    upsample the waveform in time first for finer scale alignment
    then downsample the waveform to its original shape
    """
    N, T, C = np.shape(wfs)
    upsampled_wfs = signal.resample(wfs, 10 * T, axis=1)
    aligned_wfs = np.zeros([N, 2500, C])

    peak_idx = 1050  # a value that is larger than all peak index values

    peak_point = np.argmax(np.absolute(upsampled_wfs[:, :, (CH_N - 1) // 2]), axis=1)
    shift = peak_idx - peak_point
    for i in range(len(shift)):
        aligned_wfs[i, shift[i] : (shift[i] + 10 * T), :] = upsampled_wfs[i, :, :]

    return signal.resample(
        aligned_wfs[
            :,
            round(peak_idx - peak_T * 10) : (
                round(peak_idx - peak_T * 10 + 10 * T) + 1
            ),
            :,
        ],
        T,
        axis=1,
    )


def align_singleCH_spikes(wfs, peak_T=42):
    """
    input: waveforms of shape NxT
    upsample the waveform in time first for finer scale alignment
    then downsample the waveform to its original shape
    """
    N, T = np.shape(wfs)
    upsampled_wfs = signal.resample(wfs, 10 * T, axis=1)
    aligned_wfs = np.zeros([N, 2500])

    peak_idx = 1050  # a value that is larger than all peak index values

    peak_point = np.argmax(np.absolute(upsampled_wfs), axis=1)
    # peak_point = np.argmin(upsampled_wfs, axis =1)

    shift = peak_idx - peak_point

    for i in range(len(shift)):
        try:
            aligned_wfs[i, shift[i] : (shift[i] + 10 * T)] = upsampled_wfs[i, :]
        except:
            print(i)

    return signal.resample(
        aligned_wfs[
            :,
            round(peak_idx - peak_T * 10) : (
                round(peak_idx - peak_T * 10 + 10 * T) + 1
            ),
        ],
        T,
        axis=1,
    )


def clean_wfs_artifects(wfs, th=100):
    """
    find the channels that has too much noise, and zero out the channels.
    input wfs: N x T x C
    """
    delete_CH = np.where(np.any(np.any(np.abs(wfs) > th, 0), 0))
    wfs[:, :, delete_CH] = 0
    return wfs
