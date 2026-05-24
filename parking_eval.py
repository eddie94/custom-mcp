"""
주차장 추론 결과 평가 공통 로직.

`mcp_server.py`와 `evaluate.py`가 함께 사용하는 평가 함수들을 모아둔 모듈.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional, Sequence

# GT/추론 결과 파일의 각 줄에서 0/1 상태가 위치한 컬럼 인덱스.
# 형식: x1, y1, x2, y2, x3, y3, x4, y4, status[, confidence]
STATUS_COLUMN_INDEX = 8


def calculate_metrics(
    tp: int, fp: int, tn: int, fn: int
) -> tuple[float, float, float, float]:
    """Confusion matrix로부터 (accuracy, precision, recall, f1)을 계산합니다."""
    total = tp + fp + tn + fn

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return accuracy, precision, recall, f1_score


def _parse_status(line: str) -> Optional[int]:
    """한 줄에서 상태 값을 파싱합니다. 잘못된 줄이면 None을 반환합니다."""
    parts = line.strip().split(",")
    if len(parts) <= STATUS_COLUMN_INDEX:
        return None
    try:
        return int(parts[STATUS_COLUMN_INDEX].strip())
    except ValueError:
        return None


def evaluate_file(gt_file: str, pred_file: str) -> tuple[int, int, int, int]:
    """GT 파일 하나와 추론 결과 파일 하나를 비교하여 (tp, fp, tn, fn)을 반환합니다.

    규약:
    - Positive = 빈 공간(1), Negative = 주차됨(0).
    - 추론 결과 줄 수가 GT보다 적으면 누락 줄은 "예측 = 주차됨(0)"으로 간주.
    - 추론 결과 줄 수가 GT보다 많으면 초과분은 모두 FP로 간주.
    - 형식이 잘못된 줄은 건너뜁니다.
    """
    with open(gt_file, "r") as f:
        gt_lines = f.readlines()

    with open(pred_file, "r") as f:
        pred_lines = f.readlines()

    tp = fp = tn = fn = 0

    for i, gt_line in enumerate(gt_lines):
        gt_status = _parse_status(gt_line)
        if gt_status is None:
            continue

        if i >= len(pred_lines):
            # 누락된 예측은 negative(주차됨)로 간주.
            if gt_status == 1:
                fn += 1
            else:
                tn += 1
            continue

        pred_status = _parse_status(pred_lines[i])
        if pred_status is None:
            # 잘못된 예측 줄은 negative로 보수적으로 처리.
            if gt_status == 1:
                fn += 1
            else:
                tn += 1
            continue

        if gt_status == 1 and pred_status == 1:
            tp += 1
        elif gt_status == 0 and pred_status == 1:
            fp += 1
        elif gt_status == 0 and pred_status == 0:
            tn += 1
        elif gt_status == 1 and pred_status == 0:
            fn += 1

    if len(pred_lines) > len(gt_lines):
        fp += len(pred_lines) - len(gt_lines)

    return tp, fp, tn, fn


def get_available_versions(base_dir: str = "gt_data") -> list[str]:
    """`gt_data/` 아래 사용 가능한 버전 폴더 이름을 정렬해서 반환합니다."""
    if not os.path.exists(base_dir):
        return []
    return sorted(
        d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))
    )


def get_available_dates(version: str = "1.0", base_dir: str = "gt_data") -> list[str]:
    """특정 버전 폴더에 존재하는 YYYYMMDD 형식의 날짜 목록을 반환합니다."""
    gt_folder = os.path.join(base_dir, version)
    if not os.path.exists(gt_folder):
        return []

    dates: set[str] = set()
    for filename in os.listdir(gt_folder):
        if not (filename.endswith(".txt") and "-" in filename):
            continue
        date_part = filename.split("-", 1)[0]
        if len(date_part) == 8 and date_part.isdigit():
            dates.add(date_part)
    return sorted(dates)


def _discover_file_numbers(gt_folder: str, date_str: str) -> list[int]:
    """GT 폴더에서 `{date_str}-{N}.txt` 패턴을 찾아 N 목록을 반환합니다."""
    if not os.path.exists(gt_folder):
        return []

    prefix = f"{date_str}-"
    numbers: list[int] = []
    for f in os.listdir(gt_folder):
        if not (f.startswith(prefix) and f.endswith(".txt")):
            continue
        try:
            numbers.append(int(f[len(prefix) : -len(".txt")]))
        except ValueError:
            continue
    return sorted(numbers)


def evaluate_dataset(
    version: str = "1.0",
    date: Optional[str] = None,
    file_range: Optional[Sequence[int]] = None,
    include_file_details: bool = True,
    base_gt_dir: str = "gt_data",
    base_pred_dir: str = "inference_results",
) -> dict:
    """전체 데이터셋을 평가하고 결과를 dict로 반환합니다.

    Args:
        version: 평가할 모델 버전.
        date: 평가할 날짜 (YYYYMMDD). None이면 오늘 날짜.
        file_range: `[start, end]` 형태의 파일 번호 범위. None이면 모든 파일.
        include_file_details: 파일별 상세 결과를 포함할지 여부.
    """
    from datetime import datetime  # 지연 import (테스트 시 freezegun 등과 친화적)

    gt_folder = os.path.join(base_gt_dir, version)
    pred_folder = os.path.join(base_pred_dir, version)

    date_str = date if date is not None else datetime.now().strftime("%Y%m%d")

    if file_range is None:
        file_numbers = _discover_file_numbers(gt_folder, date_str)
    else:
        file_numbers = list(range(file_range[0], file_range[1] + 1))

    total_tp = total_fp = total_tn = total_fn = 0
    file_results: list[dict] = []
    evaluated_count = 0

    for file_num in file_numbers:
        gt_file = os.path.join(gt_folder, f"{date_str}-{file_num}.txt")
        pred_file = os.path.join(pred_folder, f"{date_str}-{file_num}.txt")

        if not os.path.exists(gt_file) or not os.path.exists(pred_file):
            continue

        tp, fp, tn, fn = evaluate_file(gt_file, pred_file)
        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn
        evaluated_count += 1

        if include_file_details:
            accuracy, precision, recall, f1_score = calculate_metrics(tp, fp, tn, fn)
            file_results.append(
                {
                    "file": f"{date_str}-{file_num}.txt",
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "accuracy": round(accuracy, 4),
                    "precision": round(precision, 4),
                    "recall": round(recall, 4),
                    "f1_score": round(f1_score, 4),
                }
            )

    overall_accuracy, overall_precision, overall_recall, overall_f1 = calculate_metrics(
        total_tp, total_fp, total_tn, total_fn
    )

    result: dict = {
        "version": version,
        "date": date_str,
        "file_range": list(file_range) if file_range else "all",
        "total_files": len(file_numbers),
        "evaluated_files": evaluated_count,
        "confusion_matrix": {
            "TP": total_tp,
            "FP": total_fp,
            "TN": total_tn,
            "FN": total_fn,
        },
        "overall_metrics": {
            "accuracy": round(overall_accuracy, 4),
            "precision": round(overall_precision, 4),
            "recall": round(overall_recall, 4),
            "f1_score": round(overall_f1, 4),
        },
    }

    if include_file_details:
        result["file_results"] = file_results

    return result


__all__: Iterable[str] = (
    "STATUS_COLUMN_INDEX",
    "calculate_metrics",
    "evaluate_file",
    "get_available_versions",
    "get_available_dates",
    "evaluate_dataset",
)
