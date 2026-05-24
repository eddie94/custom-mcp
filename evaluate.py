"""
독립 실행용 평가 스크립트.

`python evaluate.py`로 직접 실행하면 `gt_data/<version>/`의 모든 파일을
평가하여 콘솔에 결과를 출력합니다. 평가 로직은 `parking_eval.py`에 있습니다.
"""

import os
from typing import Optional

from parking_eval import calculate_metrics, evaluate_file


def evaluate_dataset_cli(
    version: str = "1.0",
    num_files: Optional[int] = None,
) -> tuple[list[dict], tuple[int, int, int, int]]:
    """폴더 안의 모든 GT 파일을 평가하고 진행 상황을 콘솔에 출력합니다.

    `parking_eval.evaluate_dataset`이 날짜 기반 매칭을 가정하는 반면,
    이 함수는 폴더의 전체 파일을 파일명 그대로 1:1 매칭하므로 별도로 유지합니다.
    """
    gt_folder = os.path.join("gt_data", version)
    pred_folder = os.path.join("inference_results", version)

    if not os.path.exists(gt_folder):
        print(f"오류: {gt_folder} 폴더가 존재하지 않습니다.")
        return [], (0, 0, 0, 0)

    gt_files = sorted(f for f in os.listdir(gt_folder) if f.endswith(".txt"))

    if not gt_files:
        print(f"오류: {gt_folder} 폴더에 .txt 파일이 없습니다.")
        return [], (0, 0, 0, 0)

    if num_files is not None:
        gt_files = gt_files[:num_files]

    print("=" * 70)
    print(f"평가 시작 - 버전: v{version}")
    print(f"평가할 파일 개수: {len(gt_files)}")
    print("=" * 70)
    print()

    total_tp = total_fp = total_tn = total_fn = 0
    file_results: list[dict] = []

    for idx, gt_filename in enumerate(gt_files, 1):
        gt_file = os.path.join(gt_folder, gt_filename)
        pred_file = os.path.join(pred_folder, gt_filename)

        if not os.path.exists(pred_file):
            print(f"경고: {pred_file} 파일이 없습니다. 건너뜁니다.")
            continue

        tp, fp, tn, fn = evaluate_file(gt_file, pred_file)
        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn

        accuracy, precision, recall, f1_score = calculate_metrics(tp, fp, tn, fn)

        file_results.append(
            {
                "file_num": idx,
                "filename": gt_filename,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
            }
        )

        print(f"파일 {idx}: {gt_filename}")
        print(f"  TP: {tp:3d} | FP: {fp:3d} | TN: {tn:3d} | FN: {fn:3d}")
        print(
            f"  Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | F1: {f1_score:.4f}"
        )
        print()

    print("=" * 70)
    print("전체 평가 결과")
    print("=" * 70)
    print()

    print("총 Confusion Matrix:")
    print(
        f"  TP (True Positive):  {total_tp:4d}  - 실제 빈 공간을 빈 공간으로 올바르게 예측"
    )
    print(
        f"  FP (False Positive): {total_fp:4d}  - 주차된 공간을 빈 공간으로 잘못 예측 (오탐지)"
    )
    print(
        f"  TN (True Negative):  {total_tn:4d}  - 주차된 공간을 주차됨으로 올바르게 예측"
    )
    print(
        f"  FN (False Negative): {total_fn:4d}  - 빈 공간을 주차됨으로 잘못 예측 (미탐지)"
    )
    print()

    overall_accuracy, overall_precision, overall_recall, overall_f1 = calculate_metrics(
        total_tp, total_fp, total_tn, total_fn
    )

    print("전체 평가 지표:")
    print(f"  Accuracy:  {overall_accuracy:.4f}  - 전체 예측 중 정확한 예측의 비율")
    print(
        f"  Precision: {overall_precision:.4f}  - 빈 공간으로 예측한 것 중 실제 빈 공간의 비율"
    )
    print(
        f"  Recall:    {overall_recall:.4f}  - 실제 빈 공간 중 빈 공간으로 예측한 비율"
    )
    print(f"  F1 Score:  {overall_f1:.4f}  - Precision과 Recall의 조화 평균")
    print()
    print("=" * 70)

    return file_results, (total_tp, total_fp, total_tn, total_fn)


if __name__ == "__main__":
    evaluate_dataset_cli(version="1.0", num_files=None)
