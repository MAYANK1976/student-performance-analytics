"""KMeans student segmentation.

Inputs are behaviour + history only (attendance, internals, assignments, study
hours, previous GPA, backlogs). Final_Score is NOT used to form clusters; it is
only used afterwards to name them, so segments are usable before results exist.
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLUSTER_FEATURES, FIG_DIR, MODEL_DIR, TABLEAU_DIR, RANDOM_STATE

N_SEGMENTS = 3
SEGMENT_NAMES = ["At-Risk", "Borderline", "High Achiever"]   # ordered low -> high
SEGMENT_COLORS = {"At-Risk": "#C8553D", "Borderline": "#E0A458", "High Achiever": "#2E7D6B"}


def run(df: pd.DataFrame) -> pd.DataFrame:
    X = df[CLUSTER_FEATURES]

    # Model selection evidence: silhouette for k = 2..6
    sil = []
    for k in range(2, 7):
        p = make_pipeline(StandardScaler(), KMeans(k, n_init=10, random_state=RANDOM_STATE))
        labels = p.fit_predict(X)
        Xs = p[:-1].transform(X)
        sil.append({"k": k, "Silhouette": round(silhouette_score(Xs, labels), 4),
                    "Inertia": round(p[-1].inertia_, 1)})
    sil = pd.DataFrame(sil)
    sil.to_csv(TABLEAU_DIR / "cluster_k_selection.csv", index=False)

    seg = make_pipeline(StandardScaler(),
                        KMeans(N_SEGMENTS, n_init=10, random_state=RANDOM_STATE))
    raw_labels = seg.fit_predict(X)

    # Name clusters by their average final score (lowest -> "At-Risk")
    order = (pd.Series(df["Final_Score"].values).groupby(raw_labels).mean()
             .sort_values().index.tolist())
    rank = {cluster: i for i, cluster in enumerate(order)}
    out = df.copy()
    out["perf_cluster"] = [rank[c] for c in raw_labels]           # 0 = lowest
    out["Segment"] = out["perf_cluster"].map(dict(enumerate(SEGMENT_NAMES)))

    joblib.dump({"pipeline": seg, "rank": rank, "names": SEGMENT_NAMES},
                MODEL_DIR / "segmenter.joblib")

    # Cluster profile table (feeds the Tableau segmentation dashboard)
    profile = (out.groupby("Segment")
               .agg(Students=("Student_ID", "count"),
                    Avg_Attendance=("Attendance_Pct", "mean"),
                    Avg_Internal=("Internal_Avg", "mean"),
                    Avg_Assignment=("Assignment_Score", "mean"),
                    Avg_Study_Hours=("Study_Hours", "mean"),
                    Avg_Previous_GPA=("Previous_GPA", "mean"),
                    Avg_Backlogs=("Backlog_Count", "mean"),
                    Avg_Final_Score=("Final_Score", "mean"),
                    Pass_Rate=("Pass_Fail", lambda s: (s == "Pass").mean() * 100))
               .reindex(SEGMENT_NAMES).round(2).reset_index())
    profile["Share_Pct"] = (profile["Students"] / profile["Students"].sum() * 100).round(1)
    profile.to_csv(TABLEAU_DIR / "cluster_profile.csv", index=False)

    # Figure: PCA projection of segments
    pcs = PCA(2, random_state=RANDOM_STATE).fit_transform(seg[:-1].transform(X))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.scatterplot(x=pcs[:, 0], y=pcs[:, 1], hue=out["Segment"], palette=SEGMENT_COLORS,
                    hue_order=SEGMENT_NAMES, s=14, alpha=0.6, ax=ax)
    ax.set(title=f"Student Segments (KMeans, k={N_SEGMENTS}) - PCA view",
           xlabel="Principal component 1", ylabel="Principal component 2")
    fig.savefig(FIG_DIR / "07_segments_pca.png", bbox_inches="tight", dpi=130)
    plt.close(fig)

    chosen = sil.loc[sil.k == N_SEGMENTS, "Silhouette"].iat[0]
    print(f"[cluster] k={N_SEGMENTS} (silhouette {chosen:.3f}); segment sizes:",
          dict(zip(profile.Segment, profile.Students)))
    return out


if __name__ == "__main__":
    from src.config import CLEAN_FILE
    run(pd.read_csv(CLEAN_FILE))
