import os


def calculate_metrics(tp, fp, tn, fn):
    """
    평가 지표를 계산합니다.

    Args:
        tp: True Positive
        fp: False Positive
        tn: True Negative
        fn: False Negative

    Returns:
        accuracy, precision, recall, f1_score
    """
    total = tp + fp + tn + fn

    # Accuracy: (TP + TN) / Total
    accuracy = (tp + tn) / total if total > 0 else 0

    # Precision: TP / (TP + FP)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    # Recall: TP / (TP + FN)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    # F1 Score: 2 * (Precision * Recall) / (Precision + Recall)
    f1_score = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return accuracy, precision, recall, f1_score


def evaluate_file(gt_file, pred_file):
    """
    단일 파일 쌍을 평가합니다.

    Args:
        gt_file: Ground Truth 파일 경로
        pred_file: 추론 결과 파일 경로

    Returns:
        tp, fp, tn, fn
    """
    # GT 파일 읽기
    with open(gt_file, "r") as f:
        gt_lines = f.readlines()

    # 추론 결과 파일 읽기
    with open(pred_file, "r") as f:
        pred_lines = f.readlines()

    tp = fp = tn = fn = 0

    # GT의 각 행과 추론 결과의 각 행을 1:1로 비교
    for i, gt_line in enumerate(gt_lines):
        if i >= len(pred_lines):
            # 추론 결과가 부족한 경우 (미탐지)
            gt_status = int(gt_line.strip().split(",")[8])
            if gt_status == 1:  # GT가 빈 공간(1)인 경우
                fn += 1  # 빈 공간을 찾지 못함
            else:  # GT가 주차됨(0)인 경우
                tn += 1  # 주차된 것을 찾지 못했으므로 TN (?)
            continue

        # GT와 예측 값 파싱
        gt_parts = gt_line.strip().split(",")
        pred_parts = pred_lines[i].strip().split(",")

        gt_status = int(gt_parts[8].strip())  # 0: 주차됨, 1: 빈 공간
        pred_status = int(pred_parts[8].strip())

        # Confusion Matrix 계산
        # Positive = 빈 공간(1), Negative = 주차됨(0)
        if gt_status == 1 and pred_status == 1:
            tp += 1  # 실제 빈 공간을 빈 공간으로 예측
        elif gt_status == 0 and pred_status == 1:
            fp += 1  # 실제 주차됨을 빈 공간으로 예측 (오탐지)
        elif gt_status == 0 and pred_status == 0:
            tn += 1  # 실제 주차됨을 주차됨으로 예측
        elif gt_status == 1 and pred_status == 0:
            fn += 1  # 실제 빈 공간을 주차됨으로 예측 (미탐지)

    # 추론 결과가 GT보다 많은 경우 (오탐지)
    if len(pred_lines) > len(gt_lines):
        extra_predictions = len(pred_lines) - len(gt_lines)
        fp += extra_predictions  # 모두 오탐지로 간주

    return tp, fp, tn, fn


def evaluate_dataset(version="1.0", num_files=None):
    """
    전체 데이터셋을 평가합니다.

    Args:
        version: 평가할 버전
        num_files: 평가할 파일 개수 (None이면 폴더의 모든 파일 평가)
    """
    gt_folder = os.path.join("gt_data", version)
    pred_folder = os.path.join("inference_results", version)

    # GT 폴더에서 실제 파일 목록 읽기
    if not os.path.exists(gt_folder):
        print(f"오류: {gt_folder} 폴더가 존재하지 않습니다.")
        return [], (0, 0, 0, 0)

    gt_files = sorted([f for f in os.listdir(gt_folder) if f.endswith(".txt")])

    if not gt_files:
        print(f"오류: {gt_folder} 폴더에 .txt 파일이 없습니다.")
        return [], (0, 0, 0, 0)

    # num_files가 지정되면 그 개수만큼만 평가
    if num_files is not None:
        gt_files = gt_files[:num_files]

    print("=" * 70)
    print(f"평가 시작 - 버전: v{version}")
    print(f"평가할 파일 개수: {len(gt_files)}")
    print("=" * 70)
    print()

    total_tp = total_fp = total_tn = total_fn = 0
    file_results = []

    for idx, gt_filename in enumerate(gt_files, 1):
        gt_file = os.path.join(gt_folder, gt_filename)
        pred_file = os.path.join(pred_folder, gt_filename)

        if not os.path.exists(pred_file):
            print(f"경고: {pred_file} 파일이 없습니다. 건너뜁니다.")
            continue

        # 파일별 평가
        tp, fp, tn, fn = evaluate_file(gt_file, pred_file)
        total_tp += tp
        total_fp += fp
        total_tn += tn
        total_fn += fn

        # 파일별 지표 계산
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
            f"  Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1_score:.4f}"
        )
        print()

    # 전체 평가 결과
    print("=" * 70)
    print("전체 평가 결과")
    print("=" * 70)
    print()

    print(f"총 Confusion Matrix:")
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

    # 전체 지표 계산
    overall_accuracy, overall_precision, overall_recall, overall_f1 = calculate_metrics(
        total_tp, total_fp, total_tn, total_fn
    )

    print(f"전체 평가 지표:")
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
    # 설정
    version = "1.0"  # 평가할 버전
    num_files = None  # 평가할 파일 개수 (None이면 모든 파일 평가)

    # 평가 실행
    evaluate_dataset(version=version, num_files=num_files)
