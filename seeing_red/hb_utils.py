from scipy import interpolate
from scipy.signal import savgol_filter
import numpy as np
import os
import pandas as pd
import shutil
from sklearn.preprocessing import LabelEncoder


def derivative(signal, index=1, polyorder=3, max_window=11):
    """
    UPGRADE (v2): Savitzky-Golay smoothed derivative, replacing the original's
    naive finite-difference (b - a) derivative.

    RATIONALE: numerical differentiation amplifies high-frequency noise -- each
    differentiation roughly doubles the effective noise-to-signal ratio at high
    frequencies. The original fiducial-point detector (systolic peak / dicrotic
    notch / diastolic peak) hunts for zero-crossings in the 1st AND 2nd
    derivative of an already camera-noisy PPG beat, so noise amplification
    directly threatens the precision of exactly the inter-point TIMING features
    the biometric relies on (tsp, tdn, ta1, tb1, ...).

    Savitzky-Golay differentiation (fit a local polynomial, then take its
    analytic derivative) is the standard, well-established fix for this
    problem in signal processing -- it smooths and differentiates in a single
    pass instead of amplifying noise with a raw finite difference. This is a
    drop-in replacement: same input/output shape as the original.

    :param signal: 1-D beat signal
    :param index: 1 or 2 (first or second derivative)
    :param polyorder: local polynomial order fit by Savitzky-Golay (3 is a
        standard choice that preserves peak/inflection shape while smoothing)
    :param max_window: largest odd window (in samples) to use; the window is
        automatically shrunk for short beats so this always stays valid
        (window_length must be odd, <= len(signal), and > polyorder)
    """
    signal = np.asarray(signal, dtype=float)
    n = signal.shape[0]

    # ABLATION TOGGLE: SR_SAVGOL=0 restores v1's naive finite difference.
    if os.environ.get("SR_SAVGOL", "1") == "0":
        d1 = np.array([0] + [b - a for a, b in zip(signal, signal[1:])])
        if index == 1:
            return d1
        return np.array([0] + [b - a for a, b in zip(d1, d1[1:])])

    # Choose the largest odd window <= max_window that still fits this beat
    # and is large enough for the requested polynomial order.
    window = min(max_window, n if n % 2 == 1 else n - 1)
    min_valid_window = polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3
    if window < min_valid_window:
        # Beat too short for smoothed differentiation (rare, very short/noisy
        # beats) -- fall back to the original naive finite-difference so the
        # pipeline never crashes on edge cases.
        d1 = np.array([0] + [b - a for a, b in zip(signal, signal[1:])])
        if index == 1:
            return d1
        return np.array([0] + [b - a for a, b in zip(d1, d1[1:])])

    if index in (1, 2):
        return savgol_filter(signal, window_length=window, polyorder=polyorder, deriv=index)
    else:
        raise ValueError("Only support first or second derivatives")


def rows_less_than_n(df, label_column="folder_name", n=60):
    retdf = df.copy()
    y_l = df[label_column]
    le = LabelEncoder()
    y = le.fit_transform(y_l)
    bc = np.bincount(y)
    for i, item in enumerate(bc):
        if bc[i]<n:
            # print("Removing class %s with %d samples" % (le.classes_[i], bc[i]))
            retdf = retdf.drop(retdf[retdf.folder_name.values == le.classes_[i]].index)
    return retdf


def merge_features_into_file(directory, postfix):
    """
    Take all feature files and merge them together
    :param directory:
    :param out_fname:
    :return:
    """
    feat_subf = os.listdir(directory)
    feat_subf = list(filter(lambda x: os.path.isdir(os.path.join(directory, x)), feat_subf))

    users = os.listdir(os.path.join(directory, feat_subf[0]))
    users = list(filter(lambda x: os.path.isdir(os.path.join(directory, feat_subf[0], x)), users))

    for fsf in feat_subf:
        for user in users:
            merge_all_csv_into_one(os.path.join(directory, fsf, user))

    for fsf in feat_subf:
        merge_all_csv_into_one(os.path.join(directory, fsf), postfix=postfix)

    print(users, feat_subf)


def get_all_fmt_files(folder, fmt="csv"):
    files = os.listdir(folder)
    files = list(filter(lambda x: os.path.isfile(os.path.join(folder, x)), files))
    # only retain allowed formats
    files = list(filter(lambda x: x.split(".")[-1] == fmt, files))
    return files


def merge_csv_horizontal(fpaths, outfilepath):
    big_df = pd.read_csv(fpaths[0], index_col=None)
    for fpath in fpaths[1:]:
        big_df = big_df.join(pd.read_csv(fpath, index_col=None), lsuffix="", rsuffix="-removeme")
        # Drop the duplicate ("-removeme") columns after EVERY join, not just once at the
        # end of the loop. Newer pandas raises a MergeError if a later join's rsuffix would
        # collide with a "-removeme" column left over from an earlier join in this loop.
        col_names = set(big_df.columns.values)
        for col in col_names:
            if "-removeme" in col:
                big_df = big_df.drop(col, axis=1)

    big_df.to_csv(outfilepath, index=False)
    return True


def merge_all_csv_into_one(directory, keep_folder_name=True, keep_filename=True, postfix=""):
    output = []
    parent_dir = os.sep.join(directory.split(os.sep)[:-1])
    files_to_merge = get_all_fmt_files(directory, fmt="csv")
    for f in files_to_merge:
        filepath = os.path.join(directory, f)
        folder_name = directory.split(os.sep)[-1]
        fname = f.split(".")[0]

        df = pd.read_csv(filepath, index_col=False)
        columns = df.columns.values.tolist()
        this_mat = df.values
        for j in range(this_mat.shape[0]):
            row = []
            if keep_filename and "filename" not in columns:
                row += [fname]
            if keep_folder_name and "folder_name" not in columns:
                row += [folder_name]

            row += this_mat[j].tolist()
            output.append(row)

    col_names = []
    if keep_filename and "filename" not in columns:
        col_names += ["filename"]
    if keep_folder_name and "folder_name" not in columns:
        col_names += ["folder_name"]

    col_names += columns

    df = pd.DataFrame(output, columns=col_names)
    df.to_csv(os.path.join(parent_dir, folder_name + postfix + ".csv"), index=False)


def delete_all_subdirs(base_dir):
    for subdir in os.listdir(base_dir):
        subd_fpath = os.path.join(base_dir, subdir)
        if os.path.isdir(subd_fpath):
            shutil.rmtree(subd_fpath, ignore_errors=True)


def interpolate_beat(signal, dim):
    x = np.arange(signal.shape[0])
    f = interpolate.interp1d(x, signal)
    x_new = np.arange(0, dim)
    ls = np.linspace(0, signal.shape[0] - 1, dim)
    y_new = f(ls)
    return x_new, y_new