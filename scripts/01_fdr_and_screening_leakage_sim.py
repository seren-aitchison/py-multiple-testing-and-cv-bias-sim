from math import erf, sqrt
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

m_tests, n_sig, n_grp = 1000, 50, 40
x1 = rng.normal(0.0, 1.0, size=(n_grp, m_tests))
x2 = rng.normal(0.0, 1.0, size=(n_grp, m_tests))
x2[:, :n_sig] += 1.15

t_stat = (x2.mean(axis=0) - x1.mean(axis=0)) / np.sqrt(x2.var(axis=0, ddof=1) / n_grp + x1.var(axis=0, ddof=1) / n_grp)
p_vals = np.array([1.0 - erf(abs(z) / sqrt(2.0)) for z in t_stat])

order = np.argsort(p_vals)
ranks = np.arange(1, m_tests + 1)
bh_raw = np.minimum.accumulate((p_vals[order] * m_tests / ranks)[::-1])[::-1]
bh_q = np.empty(m_tests)
bh_q[order] = np.clip(bh_raw, 0.0, 1.0)
bonf_p = np.minimum(p_vals * m_tests, 1.0)

def summarize_calls(mask):
    tp = int(np.sum(mask[:n_sig]))
    fp = int(np.sum(mask[n_sig:]))
    calls = tp + fp
    fdr = (fp / calls) if calls > 0 else 0.0
    power = tp / n_sig
    return tp, fp, round(fdr, 4), round(power, 4)

rows = []
for name, msk in [
    ("Raw p < 0.05", p_vals < 0.05),
    ("BH FDR < 0.05", bh_q < 0.05),
    ("Bonferroni < 0.05", bonf_p < 0.05),
]:
    tp, fp, fdr_v, pow_v = summarize_calls(msk)
    rows.append({"method": name, "true_positives": tp, "false_positives": fp, "fdr": fdr_v, "power": pow_v})
rows.append({"method": name, "true_positives": tp, "false_positives": fp, "fdr": fdr_v, "power": pow_v})

summary_df = pd.DataFrame(rows)
summary_df.to_csv(results_dir / "multiple_testing_benchmark.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
x_pos = np.arange(len(summary_df))
ax.bar(x_pos - 0.18, summary_df["power"], width=0.35, color="#2b5c8f", label="Power (TPR)")
ax.bar(x_pos + 0.18, summary_df["fdr"], width=0.35, color="#d95f02", label="False Discovery Rate")
ax.set_xticks(x_pos)
ax.set_xticklabels(summary_df["method"])
ax.set_ylim(0, 1.08)
ax.set_title("Multiple-Testing Power vs. False Discovery Rate")
ax.set_ylabel("Proportion")
ax.legend()
fig.tight_layout()
fig.savefig(results_dir / "multiple_testing_power_vs_fdr.png")
plt.close(fig)
