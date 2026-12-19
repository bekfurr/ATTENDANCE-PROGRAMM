"""Headless Excel reporting, Binomial distribution analysis, OO Matplotlib figures, and pairwise similarity."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from openpyxl.chart import LineChart, Reference
import pandas as pd
from scipy.stats import binom

from attendance_app.config import RecognitionMetric, ReportingUiSettings
from attendance_app.storage import FaceDatabaseStore, LegacyDatabaseError

DAVOMAT_COLUMNS: tuple[str, ...] = (
    "Ism",
    "Familiya",
    "Otasining ismi",
    "Fakultet",
    "Yo'nalish",
    "Guruh",
    "Holati",
    "Kelgan vaqti",
    "Kech qolgan vaqti",
    "O'xshashlik ehtimolligi",
    "O'xshamaslik ehtimolligi",
    "O'rtacha masofa",
    "Dispersiya",
    "Kvadrat chetlanish",
)


@dataclass
class ReportArtifacts:
    """Artifacts and summary tables produced by export_attendance_report."""

    excel_path: Path
    chart_path: Path | None
    k_values: list[int]
    probabilities: list[float]
    p_attend: float
    p_not_attend: float
    total_students: int
    dist_table: pd.DataFrame
    chart_data: pd.DataFrame
    figure: Figure | None


@dataclass(frozen=True)
class SimilarityPair:
    """Pairwise SFace embedding similarity/dissimilarity between two students."""

    student_a: str
    student_b: str
    display_name_a: str
    display_name_b: str
    metric: Literal["cosine", "l2"]
    mean_distance: float
    mean_raw_score: float
    similarity_prob: float
    dissimilarity_prob: float
    pair_count: int


def calculate_binomial_distribution(
    attendance_records: Mapping[str, Mapping[str, Any]],
    fallback_p: float = 0.2,
) -> tuple[list[int], list[float], float, int]:
    """Compute safe Binomial PMF across k = 0..n students."""
    if (
        isinstance(fallback_p, bool)
        or not isinstance(fallback_p, (int, float))
        or not math.isfinite(float(fallback_p))
        or not (0.0 <= float(fallback_p) <= 1.0)
    ):
        raise ValueError("fallback_p must be a finite number in [0, 1].")

    n = len(attendance_records)
    attended = sum(
        1
        for rec in attendance_records.values()
        if isinstance(rec, Mapping) and rec.get("status") in ("Kelgan", "Kech qolgan")
    )
    p_attend = float(attended / n) if n > 0 else float(fallback_p)

    k_values = list(range(n + 1))
    probabilities: list[float] = []
    for k in k_values:
        val = float(binom.pmf(k, n, p_attend))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite binomial PMF encountered for k={k}, n={n}, p={p_attend}.")
        if val == 0.0:
            val = 0.0
        val = max(0.0, min(1.0, val))
        probabilities.append(val)

    prob_sum = sum(probabilities)
    if not (0.999 <= prob_sum <= 1.001):
        raise ValueError(f"Binomial PMF probabilities sum to {prob_sum}, expected ~1.0.")

    return k_values, probabilities, p_attend, n


def create_distribution_figure(
    k_values: Sequence[int],
    probabilities: Sequence[float],
    settings: ReportingUiSettings | None = None,
) -> Figure:
    """Create a thread-safe OO Matplotlib Figure without importing matplotlib.pyplot."""
    if len(k_values) != len(probabilities):
        raise ValueError("k_values and probabilities must have the same length.")
    if not k_values:
        raise ValueError("k_values and probabilities must not be empty.")

    cfg = settings or ReportingUiSettings()
    fig = Figure(figsize=(float(cfg.chart_figsize_w), float(cfg.chart_figsize_h)))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    ks = [int(k) for k in k_values]
    probs = [float(p) for p in probabilities]
    ax.plot(ks, probs, "b-", marker="o", label="Taqsimot ko'pburchagi")
    ax.set_title("Davomat Taqsimot Qonuni (Binomial Taqsimot)")
    ax.set_xlabel("Kelgan o'quvchilar soni (K)")
    ax.set_ylabel("Ehtimollik (P(K))")
    ax.grid(True)
    ax.legend()
    max_p = max(probs) if probs else 0.0
    ax.set_ylim(0.0, max_p * 1.1 if max_p > 0.0 else 1.0)
    ax.set_xlim(-0.5, max(ks) + 0.5)
    fig.tight_layout()
    return fig


def _extract_student_row(student_key: str, rec: Mapping[str, Any]) -> dict[str, Any]:
    status = rec.get("status")
    raw_distances = rec.get("distances")
    has_distances = isinstance(raw_distances, Sequence) and not isinstance(
        raw_distances, (str, bytes)
    ) and len(raw_distances) > 0
    is_recorded = bool(rec.get("recorded")) or status in ("Kelgan", "Kech qolgan") or has_distances

    prob: float | None = None
    dissim: float | None = None
    mean_dist: float | None = None
    variance: float | None = None
    std_dev: float | None = None

    if is_recorded:
        if "similarity_prob" in rec and rec["similarity_prob"] is not None:
            prob = float(rec["similarity_prob"])
        elif "probability" in rec and rec["probability"] is not None:
            prob = float(rec["probability"])
        else:
            prob = 0.0

        if "dissimilarity_prob" in rec and rec["dissimilarity_prob"] is not None:
            dissim = float(rec["dissimilarity_prob"])
        else:
            dissim = max(0.0, min(1.0, 1.0 - prob))

        if rec.get("mean_distance") is not None:
            mean_dist = float(rec["mean_distance"])
        elif has_distances:
            finite_dists = [float(d) for d in raw_distances if math.isfinite(float(d))]
            mean_dist = float(np.mean(np.asarray(finite_dists, dtype=np.float64))) if finite_dists else 0.0
        else:
            mean_dist = 0.0

        if rec.get("variance") is not None:
            variance = float(rec["variance"])
        elif has_distances:
            finite_dists = [float(d) for d in raw_distances if math.isfinite(float(d))]
            variance = float(np.var(np.asarray(finite_dists, dtype=np.float64), ddof=0)) if finite_dists else 0.0
        else:
            variance = 0.0

        if rec.get("std_dev") is not None:
            std_dev = float(rec["std_dev"])
        elif variance is not None:
            std_dev = float(math.sqrt(max(0.0, variance)))
        else:
            std_dev = 0.0

    return {
        "Ism": str(rec.get("name", student_key)),
        "Familiya": str(rec.get("surname", "")),
        "Otasining ismi": str(rec.get("father_name", "")),
        "Fakultet": str(rec.get("faculty", "")),
        "Yo'nalish": str(rec.get("direction", "")),
        "Guruh": str(rec.get("group", "")),
        "Holati": status,
        "Kelgan vaqti": rec.get("arrival_time"),
        "Kech qolgan vaqti": rec.get("late_time"),
        "O'xshashlik ehtimolligi": f"{prob:.2%}" if prob is not None else None,
        "O'xshamaslik ehtimolligi": f"{dissim:.2%}" if dissim is not None else None,
        "O'rtacha masofa": f"{mean_dist:.4f}" if mean_dist is not None else None,
        "Dispersiya": f"{variance:.4f}" if variance is not None else None,
        "Kvadrat chetlanish": f"{std_dev:.4f}" if std_dev is not None else None,
    }


def export_attendance_report(
    attendance_records: Mapping[str, Mapping[str, Any]],
    output_dir: str | Path,
    prefix: str = "attendance_",
    settings: ReportingUiSettings | None = None,
    *,
    charts_dir: str | Path | None = None,
    chart_prefix: str = "distribution_",
    save_chart_png: bool = True,
    timestamp: str | None = None,
) -> ReportArtifacts:
    """Export 3-sheet Excel workbook (with LineChart) and optional OO Matplotlib PNG chart."""
    cfg = settings or ReportingUiSettings()
    ts = timestamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    excel_path = out_path / f"{prefix}{ts}.xlsx"

    rows = [
        _extract_student_row(str(key), rec)
        for key, rec in attendance_records.items()
        if isinstance(rec, Mapping)
    ]
    attendance_df = pd.DataFrame(rows, columns=list(DAVOMAT_COLUMNS))

    k_values, probabilities, p_attend, n = calculate_binomial_distribution(
        attendance_records,
        fallback_p=cfg.binomial_fallback_p,
    )
    p_not_attend = 1.0 - p_attend

    dist_table = pd.DataFrame(
        {
            "K (Kelganlar soni)": k_values,
            "Ehtimollik (P(K))": [f"{p:.6f}" for p in probabilities],
        }
    )
    dist_table.loc[len(dist_table)] = ["P (Kelish)", f"{p_attend:.4f}"]
    dist_table.loc[len(dist_table)] = ["P (Kelmagan)", f"{p_not_attend:.4f}"]

    chart_data = pd.DataFrame(
        {
            "K (Kelganlar soni)": k_values,
            "Ehtimollik (P(K))": probabilities,
        }
    )

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        attendance_df.to_excel(writer, sheet_name="Davomat", index=False)
        dist_table.to_excel(writer, sheet_name="Ehtimollik Tahlili", index=False)
        chart_data.to_excel(writer, sheet_name="ChartData", index=False)

        workbook = writer.book
        chart_sheet = workbook["Ehtimollik Tahlili"]
        chart_data_sheet = workbook["ChartData"]

        chart = LineChart()
        chart.title = "Davomat Taqsimot Qonuni (Binomial Taqsimot)"
        chart.x_axis.title = "Kelgan o'quvchilar soni (K)"
        chart.y_axis.title = "Ehtimollik (P(K))"
        chart.legend = None

        data_ref = Reference(
            chart_data_sheet,
            min_col=2,
            min_row=2,
            max_row=len(chart_data) + 1,
            max_col=2,
        )
        categories_ref = Reference(
            chart_data_sheet,
            min_col=1,
            min_row=2,
            max_row=len(chart_data) + 1,
        )
        chart.add_data(data_ref, titles_from_data=False)
        chart.set_categories(categories_ref)
        chart.height = 10
        chart.width = 15
        chart_sheet.add_chart(chart, "D2")

    fig: Figure | None = None
    chart_path: Path | None = None
    if cfg.enable_binomial_analysis:
        fig = create_distribution_figure(k_values, probabilities, settings=cfg)
        if save_chart_png:
            target_chart_dir = Path(charts_dir) if charts_dir is not None else out_path
            target_chart_dir.mkdir(parents=True, exist_ok=True)
            chart_path = target_chart_dir / f"{chart_prefix}{ts}.png"
            fig.savefig(chart_path)

    return ReportArtifacts(
        excel_path=excel_path,
        chart_path=chart_path,
        k_values=k_values,
        probabilities=probabilities,
        p_attend=p_attend,
        p_not_attend=p_not_attend,
        total_students=n,
        dist_table=dist_table,
        chart_data=chart_data,
        figure=fig,
    )


def _calibrate_pair_probability(
    cos_score: float,
    l2_dist: float,
    metric: RecognitionMetric,
    cosine_threshold: float,
    l2_threshold: float,
) -> float:
    if metric == "cosine":
        t = float(cosine_threshold)
        if cos_score <= 0.0:
            return 0.0
        if t >= 1.0 - 1e-9 and cos_score >= t - 1e-6:
            return 1.0
        if cos_score < t:
            prob = 0.5 * (cos_score / max(1e-6, t))
        else:
            prob = 0.5 + 0.5 * ((cos_score - t) / max(1e-6, 1.0 - t))
        return float(max(0.0, min(1.0, prob)))

    t = float(l2_threshold)
    if l2_dist <= t:
        prob = 1.0 - 0.5 * (max(0.0, l2_dist) / max(1e-6, t))
    else:
        prob = 0.5 * max(0.0, (2.0 - l2_dist) / max(1e-6, 2.0 - t))
    return float(max(0.0, min(1.0, prob)))


def compute_pairwise_similarity(
    database: Mapping[str, Mapping[str, Any]],
    metric: RecognitionMetric = "cosine",
    *,
    cosine_threshold: float = 0.363,
    l2_threshold: float = 1.128,
) -> list[SimilarityPair]:
    """Compute SFace-calibrated pairwise similarity/dissimilarity across sorted student pairs."""
    if metric not in ("cosine", "l2"):
        raise ValueError(f"metric must be 'cosine' or 'l2', got {metric!r}.")
    if not database:
        return []
    if FaceDatabaseStore.is_legacy_dlib_db(database):
        raise LegacyDatabaseError(
            "Eski dlib/CUDA yuz bazasi aniqlandi (model_type='sface_2021dec' emas). "
            "O'quvchilarni qayta ro'yxatdan o'tkazing."
        )

    students: list[tuple[str, str, np.ndarray]] = []
    for key in sorted(database.keys()):
        record = database[key]
        if not isinstance(record, Mapping):
            continue
        encodings = record.get("encodings")
        if not encodings:
            continue

        unit_vecs: list[np.ndarray] = []
        for enc in encodings:
            arr = np.asarray(enc, dtype=np.float32).reshape(-1)
            if arr.shape != (128,) or not np.all(np.isfinite(arr)):
                continue
            norm_val = float(np.linalg.norm(arr))
            if not math.isfinite(norm_val) or norm_val <= 1e-12:
                continue
            unit_vecs.append((arr / norm_val).astype(np.float32))

        if not unit_vecs:
            continue

        name = str(record.get("name", key)).strip()
        surname = str(record.get("surname", "")).strip()
        display_name = f"{name} {surname}".strip() if surname else (name or str(key))
        students.append((str(key), display_name, np.stack(unit_vecs, axis=0)))

    if len(students) < 2:
        return []

    pairs: list[SimilarityPair] = []
    for idx_a in range(len(students)):
        key_a, disp_a, mat_a = students[idx_a]
        for idx_b in range(idx_a + 1, len(students)):
            key_b, disp_b, mat_b = students[idx_b]
            cos_mat = np.clip(mat_a @ mat_b.T, -1.0, 1.0)
            l2_mat = np.linalg.norm(mat_a[:, None, :] - mat_b[None, :, :], axis=-1)

            mean_cos = float(np.mean(cos_mat))
            mean_l2 = float(np.mean(l2_mat))

            sim_prob = _calibrate_pair_probability(
                mean_cos,
                mean_l2,
                metric=metric,
                cosine_threshold=cosine_threshold,
                l2_threshold=l2_threshold,
            )
            dissim_prob = float(max(0.0, min(1.0, 1.0 - sim_prob)))
            mean_distance = (1.0 - mean_cos) if metric == "cosine" else mean_l2

            pairs.append(
                SimilarityPair(
                    student_a=key_a,
                    student_b=key_b,
                    display_name_a=disp_a,
                    display_name_b=disp_b,
                    metric=metric,
                    mean_distance=mean_distance,
                    mean_raw_score=mean_cos,
                    similarity_prob=sim_prob,
                    dissimilarity_prob=dissim_prob,
                    pair_count=int(mat_a.shape[0] * mat_b.shape[0]),
                )
            )

    return pairs
