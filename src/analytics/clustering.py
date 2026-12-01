# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 입점사와 결제별 군집 후보를 평가하고 원 단위 특성과 구성비로 군집을 설명한다.
"""비지도 군집 모델 비교 및 결과 해석."""

from math import ceil

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from analytics.forecast import SEED


METRICS = ("silhouette", "davies_bouldin", "calinski_harabasz")
LIMITATION = "군집은 탐색적 분류다. 내부 평가 지표는 금융 사업 성과나 신용위험 예측 정확도를 측정하지 않는다. 군집만으로 신용등급·부도 가능성·대출 승인 여부를 판단하지 않는다."
PROFILE_NAMES = {
    "total_amount": ("총 결제액", "KRW"), "transaction_count": ("결제 건수", "건"),
    "average_amount": ("객단가", "KRW"), "amount": ("결제액", "KRW"),
    "industry_amount_index": ("업종 대비 결제액", "배"),
    "growth_rate": ("순결제 성장률", "%"), "volatility": ("순결제 변동계수", "배"),
    "active_day_rate": ("거래일 비율", "%"), "cancel_rate": ("취소율", "%"),
    "credit_share": ("신용카드 비중", "%"), "installment_share": ("할부 비중", "%"),
    "easy_pay_share": ("간편결제 비중", "%"), "woori_share": ("우리카드 비중", "%"),
    "installment_months": ("할부 개월 수", "개월"), "easy_pay": ("간편결제 비중", "%"),
}
CATEGORY_NAMES = {
    "industry": "업종", "payment_method": "결제수단", "card_type": "카드 유형",
    "card_owner_type": "카드 소유 유형", "card_issuer": "발급사",
    "time_band": "KST 시간대 시작", "weekday": "요일(월=0)",
}


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 평가 가능한 라벨만 점수화하고 DBSCAN의 노이즈와 평가 범위를 기록한다.
def evaluate_labels(matrix, labels):
    included = labels >= 0
    sizes = pd.Series(labels[included]).value_counts().sort_index()
    values = labels[included]
    record = {
        "clusters": len(sizes), "cluster_sizes": sizes.tolist(),
        "noise_count": int((~included).sum()), "noise_ratio": float((~included).mean()),
        "evaluated_rows": len(values), "evaluation_scope": "non_noise" if not included.all() else "all",
        **dict.fromkeys(METRICS),
    }
    if 2 <= len(sizes) < len(values):
        data = matrix[included]
        record.update(silhouette=float(silhouette_score(data, values)),
                      davies_bouldin=float(davies_bouldin_score(data, values)),
                      calinski_harabasz=float(calinski_harabasz_score(data, values)))
    return record


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 네 알고리즘을 제한된 후보로 학습하고 군집 크기와 세 내부 지표 순위를 종합해 모델을 선정한다.
def select_model(matrix):
    n = len(matrix)
    minimum = max(2, ceil(n * 0.03))
    distinct = len(np.unique(matrix, axis=0))
    max_k = min(8, n // minimum, distinct, n - 1)
    if max_k < 2:
        raise ValueError("서로 다른 관측치 또는 군집 평가 표본이 부족합니다.")
    candidates = []
    for k in range(2, max_k + 1):
        candidates.extend([
            ("kmeans", {"k": k}, KMeans(n_clusters=k, random_state=SEED, n_init=10)),
            ("agglomerative", {"k": k}, AgglomerativeClustering(n_clusters=k)),
            ("gaussian_mixture", {"k": k}, GaussianMixture(
                n_components=k, covariance_type="diag", reg_covar=1e-5,
                random_state=SEED, n_init=3)),
        ])
    neighbors = max(3, min(8, ceil(n * 0.01)))
    distances = NearestNeighbors(n_neighbors=neighbors).fit(matrix).kneighbors(matrix)[0][:, -1]
    eps_values = {max(float(np.quantile(distances, q)), 1e-8) for q in (0.5, 0.7, 0.9)}
    candidates.extend(("dbscan", {"eps": eps, "min_samples": neighbors},
                       DBSCAN(eps=eps, min_samples=neighbors)) for eps in sorted(eps_values))
    elbow = KMeans(n_clusters=1, random_state=SEED, n_init=10).fit(matrix).inertia_
    evaluations, eligible = [], []
    for algorithm, parameters, model in candidates:
        record = {"algorithm": algorithm, "parameters": parameters, "inertia": None}
        try:
            labels = model.fit_predict(matrix)
        except (ValueError, np.linalg.LinAlgError) as exc:
            evaluations.append({**record, **dict.fromkeys(METRICS),
                                "selection_exclusion": f"학습 실패 ({type(exc).__name__})"})
            continue
        record.update(evaluate_labels(matrix, labels))
        if algorithm == "kmeans":
            record["inertia"] = float(model.inertia_)
        if record["silhouette"] is None:
            reason = "유효 군집 수가 2 미만 또는 평가 표본 수 이상"
        elif record["noise_count"]:
            reason = "노이즈 제외 점수는 전체 표본 기준 순위에서 제외"
        elif min(record["cluster_sizes"]) < minimum:
            reason = "최소 군집 표본 수 미달"
        elif record["silhouette"] <= 0:
            reason = "Silhouette이 양수가 아님"
        else:
            reason = None
            eligible.append((record, model, labels))
        record["selection_exclusion"] = reason
        evaluations.append(record)
    if not eligible:
        return None, None, {
            "candidates": evaluations, "selected": None, "minimum_cluster_size": minimum,
            "elbow_k1_inertia": float(elbow), "reason": "전체 표본을 분류하는 유효 후보가 없습니다.",
        }
    scores = pd.DataFrame([record for record, _, _ in eligible])
    ranks = pd.DataFrame({
        metric: scores[metric].round(8).rank(ascending=metric == "davies_bouldin",
                                             method="min")
        for metric in METRICS
    }).mean(axis=1)
    best = min(range(len(eligible)), key=lambda i: (ranks[i], scores.at[i, "clusters"],
                                                    -scores.at[i, "silhouette"]))
    selected, model, labels = eligible[best]
    return model, labels, {
        "candidates": evaluations, "selected": selected,
        "minimum_cluster_size": minimum, "elbow_k1_inertia": float(elbow),
        "reason": "전체 표본 군집 최소 크기와 양의 Silhouette 충족 후보 중 세 지표의 평균 순위가 최고. 동률은 군집 수가 적고 Silhouette이 높은 순. K-Means 관성 곡선은 군집 추가의 한계효과 점검에 사용.",
    }


# 담당자: 최윤하 | 날짜: 2026-12-02 | 기능: 군집별 표본 수·실제 수치 분포·대표 특성·소속과 업종별 건수를 요약한다.
def summarize_clusters(frame, labels, family):
    output = frame.assign(cluster=labels)
    numeric = [col for col in PROFILE_NAMES if col in frame]
    categories = [col for col in CATEGORY_NAMES if col in frame]
    numeric_frame = frame[numeric].astype(float)
    medians = numeric_frame.median()
    spread = (numeric_frame.quantile(0.75) - numeric_frame.quantile(0.25))
    spread = spread.where(spread.gt(0), numeric_frame.std(ddof=0))
    cluster_rows = []
    for label, group in output.groupby("cluster"):
        stats, descriptors = {}, []
        for column in numeric:
            values = group[column].astype(float).dropna()
            title, unit = PROFILE_NAMES[column]
            rate = column.endswith(("_rate", "_share")) or column == "easy_pay"
            factor = 100 if rate else 1
            stats[column] = {
                "valid_count": len(values), "unit": unit,
                **({name: float(value * factor) for name, value in [
                    ("mean", values.mean()), ("median", values.median()),
                    ("p25", values.quantile(.25)), ("p75", values.quantile(.75)),
                ]} if len(values) else dict.fromkeys(("mean", "median", "p25", "p75"))),
            }
            if len(values) >= len(group) / 2 and spread[column] > 0:
                center = values.mean() if rate else values.median()
                baseline = numeric_frame[column].mean() if rate else medians[column]
                difference = center - baseline
                if abs(difference) / spread[column] >= 0.2:
                    direction = "높음" if difference > 0 else "낮음"
                    summary_stat = "평균" if rate else "중앙값"
                    descriptors.append((abs(difference) / spread[column], f"{title} {direction}",
                                        f"{title} {summary_stat} {center * factor:,.2f}{unit}"
                                        f" (전체 {baseline * factor:,.2f}{unit})"))
        distributions = {}
        for column in categories:
            values = group[column].fillna("UNKNOWN")
            counts = values.value_counts()
            distributions[column] = {str(key): int(value) for key, value in counts.items()}
            top, count = counts.index[0], int(counts.iloc[0])
            reference = frame[column].fillna("UNKNOWN").eq(top).mean()
            gap = count / len(group) - reference
            if top != "UNKNOWN" and column != "industry" and gap >= 0.1:
                title = CATEGORY_NAMES[column]
                descriptors.append((gap * 3, f"{top} 비중 높음",
                                    f"{title} {top} {count / len(group):.1%} (전체 {reference:.1%})"))
        descriptors.sort(reverse=True)
        heading = " · ".join(item[1] for item in descriptors[:2]) or "전체 분포와 유사"
        description = [item[2] for item in descriptors[:3]]
        if not description:
            column = "average_amount" if family == "merchant" else "amount"
            description = [f"결제액 중앙값 {stats[column]['median']:,.0f}원"]
        cluster = {
            "cluster_id": int(label), "name": heading, "count": len(group),
            "share": len(group) / len(frame), "numeric": stats,
            "categorical_counts": distributions, "description": description,
            "insight": (
                f"{heading}의 결제 분포를 거래처 상담 및 자금 수요 검토의 참고 자료로 활용"
                if family == "merchant" else
                f"{heading}의 결제·카드 분포를 수단별 상품 및 혜택 기획의 참고 자료로 활용"
            ),
        }
        if family == "merchant":
            cluster["merchants"] = group[["platform_id", "merchant_id"]].to_dict("records")
        cluster_rows.append(cluster)
    industry_counts = output.assign(industry=output.industry.fillna("UNKNOWN")).groupby(
        ["industry", "cluster"]).size().rename("count").reset_index()
    industry_counts["share_within_industry"] = (
        industry_counts["count"] / industry_counts.groupby("industry")["count"].transform("sum"))
    return cluster_rows, industry_counts.to_dict("records")
