"""
Standalone plotting script for the seeing-red PPG reproduction results.

No dependency on the seeing-red pipeline itself -- just matplotlib.
The numbers below are hand-transcribed from `summarize_results.py`'s
post-FTA output (averaged across enrolment sizes for exp3/exp4, since
the paper's own Fig. 5-7 plots only vary aggregation window size on the
x-axis). Edit the arrays directly if you re-run the pipeline and want
to regenerate these with fresh numbers.

Usage:
    python3 plot_results.py
Produces 4 PNG files in the current directory.
"""
import matplotlib.pyplot as plt

WINDOW_SIZES = ["1", "2", "5", "10", "20"]
USERS = [f"u{i}" for i in range(14)]

# ---- Exp1: multi-class, post-FTA ----
exp1 = {
    "SVM": [23.85, 21.27, 14.21, 10.71, 8.22],
    "GBT": [25.69, 21.91, 16.06, 12.36, 8.67],
    "RF":  [26.23, 20.47, 14.24, 11.27, 8.41],
}

# ---- Exp3: one-class same-session, post-FTA, averaged over enrol sizes 10/20/30 ----
exp3 = {
    "OSVM":        [29.09, 26.60, 21.29, 17.31, 14.41],
    "IsFrst":      [32.48, 27.95, 23.61, 19.65, 16.69],
    "OSVM+IsFrst": [28.46, 25.91, 20.50, 16.59, 13.85],
}

# ---- Exp4: one-class cross-session, post-FTA, averaged over enrol sessions 1/2/3 ----
exp4 = {
    "OSVM":        [31.64, 30.11, 28.58, 26.03, 24.02],
    "IsFrst":      [30.87, 28.30, 26.88, 24.42, 22.47],
    "OSVM+IsFrst": [31.55, 30.02, 28.48, 25.91, 23.90],
}

# ---- Per-user EER at window=20, post-FTA, OSVM ----
per_user = {
    "Exp3 OSVM (same-session)":  [24.0, 3.1, 23.9, 36.8, 19.3, 13.3, 8.8, 4.7, 6.4, 0.7, 1.1, 34.7, 17.5, 7.4],
    "Exp4 OSVM (cross-session)": [30.5, 18.8, 28.9, 49.1, 37.6, 21.2, 24.6, 8.3, 15.4, 2.7, 3.4, 54.3, 25.8, 15.9],
}


def line_chart(data, title, xlabel, ylabel, outfile):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, values in data.items():
        ax.plot(WINDOW_SIZES, values, marker="o", label=name)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(linestyle="dashed", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


def bar_chart(data, categories, title, xlabel, ylabel, outfile):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    n_series = len(data)
    width = 0.8 / n_series
    x = range(len(categories))
    for i, (name, values) in enumerate(data.items()):
        offsets = [xi + (i - (n_series - 1) / 2) * width for xi in x]
        ax.bar(offsets, values, width=width, label=name)
    ax.set_xticks(list(x))
    ax.set_xticklabels(categories)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(linestyle="dashed", alpha=0.6, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    line_chart(
        exp1,
        "Exp1 (Multi-class): EER vs Aggregation Window Size \u2014 post-FTA",
        "Aggregation window size (# heartbeats)", "EER (%)",
        "exp1_multiclass.png",
    )
    line_chart(
        exp3,
        "Exp3 (One-class, same-session): EER vs Aggregation Window Size \u2014 post-FTA",
        "Aggregation window size (# heartbeats)", "EER (%)",
        "exp3_oneclass_samesession.png",
    )
    line_chart(
        exp4,
        "Exp4 (One-class, cross-session): EER vs Aggregation Window Size \u2014 post-FTA",
        "Aggregation window size (# heartbeats)", "EER (%)",
        "exp4_oneclass_crosssession.png",
    )
    bar_chart(
        per_user, USERS,
        "Per-User EER at Window Size 20: Same-Session vs Cross-Session (post-FTA, OSVM)",
        "User", "EER (%)",
        "per_user_comparison.png",
    )
    print("Wrote 4 PNG files to the current directory.")
