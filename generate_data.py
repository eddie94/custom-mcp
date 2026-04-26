import os
import random
from datetime import datetime


def generate_parking_data(filename="parking_samples.txt", rows=2, cols=5):
    """
    주차장 GT 데이터를 생성합니다.

    Args:
        filename: 저장할 파일명
        rows: 주차장 행 개수
        cols: 주차장 열 개수
    """
    # 주차 칸 설정 (단위: m)
    width = 2.5
    height = 5.0
    gap_y = 6.0  # 주차 통로 (두 열 사이의 간격)

    with open(filename, "w") as f:
        for r in range(rows):
            for c in range(cols):
                # 기준점 (좌하단) 계산
                base_x = c * width
                base_y = r * (height + gap_y)

                # 네 점의 좌표 계산 (시계 방향: 좌하, 좌상, 우상, 우하)
                x1, y1 = base_x, base_y
                x2, y2 = base_x, base_y + height
                x3, y3 = base_x + width, base_y + height
                x4, y4 = base_x + width, base_y

                # 주차 여부 결정 (랜덤)
                status = random.choice([0, 1])

                # 한 줄에 작성: x1, y1, x2, y2, x3, y3, x4, y4, empty(1)/parked(0)
                line = f"{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}, {x3:.2f}, {y3:.2f}, {x4:.2f}, {y4:.2f}, {status}\n"
                f.write(line)


def generate_multiple_datasets(num_files=5, rows=2, cols=5, version="1.0"):
    """
    여러 개의 GT 데이터셋을 생성합니다.

    Args:
        num_files: 생성할 파일 개수
        rows: 주차장 행 개수
        cols: 주차장 열 개수
        version: 버전명
    """
    # GT 폴더 생성: gt_data/version/
    gt_folder = os.path.join("gt_data", version)
    os.makedirs(gt_folder, exist_ok=True)

    # 현재 날짜를 YYYYMMDD 형식으로
    date_str = datetime.now().strftime("%Y%m%d")

    print(f"총 {num_files}개의 GT 데이터셋을 생성합니다...")

    for file_num in range(1, num_files + 1):
        # 파일명: 날짜-번호.txt
        filename = os.path.join(gt_folder, f"{date_str}-{file_num}.txt")
        generate_parking_data(filename=filename, rows=rows, cols=cols)
        print(f"  [{file_num}/{num_files}] GT 파일 '{filename}' 생성 완료")

    print("\n완료! 모든 GT 파일이 생성되었습니다.\n")


def generate_mock_inference(num_files=5, version="1.0"):
    """
    여러 개의 추론 결과 파일을 생성합니다.
    GT 파일의 각 행에 대해 1:1로 대응하는 추론 결과를 생성하고,
    추가로 오탐지(False Positive) 결과를 포함합니다.

    Args:
        num_files: 생성할 파일 개수
        version: 모델 버전
    """
    # 추론 결과 폴더 생성: inference_results/version/
    pred_folder = os.path.join("inference_results", version)
    os.makedirs(pred_folder, exist_ok=True)

    # GT 폴더: gt_data/version/
    gt_folder = os.path.join("gt_data", version)

    # 현재 날짜를 YYYYMMDD 형식으로
    date_str = datetime.now().strftime("%Y%m%d")

    print(f"총 {num_files}개의 추론 결과 파일을 생성합니다 (버전: v{version})")

    for file_num in range(1, num_files + 1):
        # 파일명: 날짜-번호.txt (GT와 동일)
        gt_file = os.path.join(gt_folder, f"{date_str}-{file_num}.txt")
        pred_file = os.path.join(pred_folder, f"{date_str}-{file_num}.txt")

        if not os.path.exists(gt_file):
            print(f"오류: {gt_file} 파일이 없습니다. 먼저 GT 데이터를 생성해주세요.")
            continue

        results = []

        with open(gt_file, "r") as f:
            gt_lines = f.readlines()

        # GT의 각 행에 대해 1:1로 추론 결과 생성
        for line in gt_lines:
            parts = line.strip().split(",")
            coords = [float(p) for p in parts[:8]]
            status = int(parts[8])

            # 위치 오차: 각 좌표를 -0.15m ~ +0.15m 사이로 무작위로 흔듦
            noisy_coords = [c + random.uniform(-0.15, 0.15) for c in coords]

            # 분류 오류: 10% 확률로 상태(0 또는 1)를 반대로 예측
            pred_status = status
            if random.random() < 0.10:
                pred_status = 1 - status

            # 신뢰도 점수: 0.75 ~ 0.99 사이의 신뢰도를 부여
            confidence = round(random.uniform(0.75, 0.99), 2)

            # 문자열 포맷팅 (좌표 8개, 예측 상태, 신뢰도)
            formatted_coords = [f"{c:.2f}" for c in noisy_coords]
            results.append(
                f"{', '.join(formatted_coords)}, {pred_status}, {confidence}"
            )

        # 오탐지 (False Positive) 추가: GT에 없는 가짜 탐지 결과 2개
        for _ in range(2):
            base_x, base_y = random.uniform(-2, 10), random.uniform(-2, 15)
            fp_coords = [
                base_x,
                base_y,
                base_x,
                base_y + 5.0,
                base_x + 2.5,
                base_y + 5.0,
                base_x + 2.5,
                base_y,
            ]
            formatted_coords = [f"{c:.2f}" for c in fp_coords]
            confidence = round(
                random.uniform(0.40, 0.65), 2
            )  # 오탐지는 보통 신뢰도가 낮음
            pred_status = random.choice([0, 1])
            results.append(
                f"{', '.join(formatted_coords)}, {pred_status}, {confidence}"
            )

        # 결과 파일 저장
        with open(pred_file, "w") as f:
            for res in results:
                f.write(res + "\n")

        gt_count = len(gt_lines)
        fp_count = 2
        print(
            f"  [{file_num}/{num_files}] '{pred_file}' 생성 완료 (GT 1:1 매칭 {gt_count}개 + 오탐지 {fp_count}개 = 총 {len(results)}개)"
        )

    print(f"\n완료! 모든 파일이 생성되었습니다. (버전: v{version})")


if __name__ == "__main__":
    # 설정
    num_files = 500  # 생성할 파일 개수
    version = "3.0"  # 모델 버전
    rows = 2  # 주차장 행 개수
    cols = 5  # 주차장 열 개수

    print("=" * 60)
    print(f"파일 개수: {num_files}개")
    print(f"모델 버전: v{version}")
    print(f"주차장 크기: {rows}행 x {cols}열")
    print("매칭 방식: GT와 추론 결과 1:1 행 매칭 + 오탐지 추가")
    print("=" * 60)
    print()

    # 1. GT 데이터 생성
    generate_multiple_datasets(
        num_files=num_files, rows=rows, cols=cols, version=version
    )

    # 2. 추론 결과 파일 생성
    generate_mock_inference(num_files=num_files, version=version)

    print("\n" + "=" * 60)
    print("모든 작업이 완료되었습니다!")
    print(f"- GT 데이터: gt_data/{version}/ 폴더")
    print(f"- 추론 결과: inference_results/{version}/ 폴더")
    print("- 파일명 형식: YYYYMMDD-번호.txt")
    print("- GT와 추론 결과가 파일명으로 매칭됩니다")
    print("- 각 파일 내에서 GT N번째 행 = 추론 결과 N번째 행 (1:1 매칭)")
    print("- 추가로 오탐지 2개가 추론 결과 끝에 포함됩니다")
    print("=" * 60)
