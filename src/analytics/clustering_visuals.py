# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 실제 결제 군집의 EDA·모델 평가·결과 해석을 320 DPI PNG로 그린다.
"""군집 배치의 개발 및 발표용 그림."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from analytics.clustering import METRICS


DPI = 320


def save(fig, directory, name):
    fig.savefig(directory / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return name


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 원 단위 분포와 Spearman 상관, 대표 특성의 전처리 전후 분포를 그린다.
def plot_features(directory, frame, preprocessor, matrix, numeric):
    selected = [col for col in numeric if col in preprocessor.output_indices_
                and preprocessor.output_indices_[col].stop > 0]
    available = selected[:4] or [col for col in numeric if frame[col].notna().any()][:4]
    if not available:
        return []
    fig, axes = plt.subplots(1, len(available) + 1, figsize=(2.8 * len(available) + 7, 5),
                             constrained_layout=True)
    for ax, column in zip(axes, available):
        ax.hist(frame[column].dropna().astype(float), bins=15, color="#246d78")
        ax.set_title(column, fontsize=9)
        ax.set_ylabel("Count")
    correlation = frame[numeric].astype(float).corr(method="spearman")
    panel = axes[-1]
    image = panel.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    panel.set_xticks(range(len(numeric)), numeric, rotation=60, ha="right", fontsize=7)
    panel.set_yticks(range(len(numeric)), numeric, fontsize=7)
    panel.set_title("Spearman correlation")
    fig.colorbar(image, ax=panel, shrink=.6)
    files = [save(fig, directory, "eda.png")]
    if selected:
        fig, axes = plt.subplots(2, len(selected[:4]), squeeze=False,
                                 figsize=(3.4 * len(selected[:4]), 5), layout="constrained")
        for i, column in enumerate(selected[:4]):
            axes[0, i].hist(frame[column].dropna().astype(float), bins=15, color="#246d78")
            axes[1, i].hist(matrix[:, preprocessor.output_indices_[column]].ravel(),
                            bins=15, color="#b45e34")
            axes[0, i].set(title=column)
        axes[0, 0].set_ylabel("Raw count")
        axes[1, 0].set_ylabel("Transformed count")
        files.append(save(fig, directory, "scaling.png"))
    return files


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: K-Means 관성과 Silhouette을 그리고 동일 평가 범위의 알고리즘별 지표를 비교한다.
def plot_evaluation(directory, evaluation):
    candidates = evaluation["candidates"]
    kmeans = [row for row in candidates if row["algorithm"] == "kmeans" and row["inertia"] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    ks = [row["parameters"]["k"] for row in kmeans]
    axes[0].plot([1, *ks], [evaluation["elbow_k1_inertia"], *[r["inertia"] for r in kmeans]], "o-")
    axes[0].set(xlabel="Clusters (k)", ylabel="Inertia", title="K-Means elbow")
    silhouette = [float("nan") if row["silhouette"] is None else row["silhouette"] for row in kmeans]
    axes[1].plot(ks, silhouette, "o-", color="#246d78")
    axes[1].set(xlabel="Clusters (k)", ylabel="Silhouette", title="K-Means silhouette")
    files = [save(fig, directory, "elbow_silhouette.png")]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    names = ["kmeans", "agglomerative", "gaussian_mixture", "dbscan"]
    scored = [row for row in candidates if row.get("evaluation_scope") == "all"
              and row.get("silhouette") is not None]
    representatives = {}
    for name in names:
        rows = [row for row in scored if row["algorithm"] == name]
        if rows:
            selected = evaluation["selected"]
            representatives[name] = selected if selected in rows else max(
                rows, key=lambda row: row["silhouette"])
    for ax, metric in zip(axes, METRICS):
        for i, name in enumerate(names):
            if name in representatives:
                ax.barh(i, representatives[name][metric], color="#246d78")
            else:
                ax.text(.05, i, "No full-sample score", transform=ax.get_yaxis_transform(),
                        fontsize=8, va="center")
        ax.set_yticks(range(len(names)), names)
        ax.set_title(metric.replace("_", " ").title())
    fig.suptitle("Full-sample scores · DBSCAN noise-only exclusions in evaluation.json")
    files.append(save(fig, directory, "algorithm_comparison.png"))
    return files


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 학습과 독립적으로 PCA 좌표를 만들고 군집별 스케일 특성 평균과 표본 수를 그린다.
def plot_clusters(directory, preprocessor, matrix, labels, numeric):
    pca = PCA(n_components=min(2, matrix.shape[1]))
    coordinates = pca.fit_transform(matrix)
    y = coordinates[:, 1] if coordinates.shape[1] == 2 else np.zeros(len(matrix))
    scores = pd.DataFrame({"pc1": coordinates[:, 0], "pc2": y, "cluster": labels})
    scores.to_csv(directory / "pca_coordinates.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.2, 4.6), layout="constrained")
    for label, group in scores.groupby("cluster"):
        ax.scatter(group.pc1, group.pc2, s=20, alpha=.75, label=f"Cluster {label}")
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
           ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})" if coordinates.shape[1] == 2
           else "One input dimension", title="PCA projection")
    ax.legend(fontsize=8)
    files = [save(fig, directory, "pca.png")]

    sizes = pd.Series(labels).value_counts().sort_index()
    fig, (heat, counts) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained",
                                      gridspec_kw={"width_ratios": [2, 1]})
    selected = [col for col in numeric if col in preprocessor.output_indices_
                and preprocessor.output_indices_[col].stop > 0]
    if selected:
        data = np.column_stack([matrix[:, preprocessor.output_indices_[col]].ravel()
                                for col in selected])
        means = pd.DataFrame(data, columns=selected).groupby(labels).mean()
    else:
        means = pd.DataFrame(matrix, columns=preprocessor.get_feature_names_out()).groupby(labels).mean()
        means = means.loc[:, means.var().nlargest(12).index]
    scale = max(abs(means.to_numpy()).max(), 0.01)
    image = heat.imshow(means, cmap="coolwarm", vmin=-scale, vmax=scale, aspect="auto")
    heat.set_xticks(range(len(means.columns)), means.columns, rotation=55, ha="right", fontsize=8)
    heat.set_yticks(range(len(means)), [f"Cluster {i}" for i in means.index])
    heat.set_title("Mean transformed features")
    fig.colorbar(image, ax=heat, shrink=.75)
    counts.barh([f"Cluster {i}" for i in sizes.index], sizes, color="#246d78")
    counts.invert_yaxis()
    counts.set(title="Cluster sizes", xlabel="Observations")
    files.append(save(fig, directory, "cluster_profiles.png"))
    return files


def render_plots(directory, frame, preprocessor, matrix, labels, evaluation, numeric):
    files = plot_features(directory, frame, preprocessor, matrix, numeric)
    files.extend(plot_evaluation(directory, evaluation))
    if labels is not None:
        files.extend(plot_clusters(directory, preprocessor, matrix, labels, numeric))
    return files
