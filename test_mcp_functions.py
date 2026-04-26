#!/usr/bin/env python3
"""
MCP 서버 기능 테스트 스크립트

이 스크립트는 MCP 서버 없이 직접 함수들을 테스트합니다.
"""

import os
import sys

# mcp_server_enhanced.py에서 함수 import
sys.path.insert(0, os.path.dirname(__file__))
from mcp_server_enhanced import (
    evaluate_dataset,
    get_available_dates,
    get_available_versions,
)


def test_list_versions():
    """사용 가능한 버전 목록 테스트"""
    print("=" * 70)
    print("테스트 1: 사용 가능한 버전 목록")
    print("=" * 70)

    versions = get_available_versions()
    if versions:
        print(f"✅ 발견된 버전: {', '.join(versions)}")
    else:
        print("⚠️  사용 가능한 버전이 없습니다.")
    print()


def test_list_dates():
    """사용 가능한 날짜 목록 테스트"""
    print("=" * 70)
    print("테스트 2: 사용 가능한 날짜 목록 (버전 1.0)")
    print("=" * 70)

    dates = get_available_dates("1.0")
    if dates:
        print(f"✅ 발견된 날짜:")
        for date in dates:
            formatted = f"{date[:4]}-{date[4:6]}-{date[6:]}"
            print(f"   - {date} ({formatted})")
    else:
        print("⚠️  버전 1.0에 사용 가능한 날짜가 없습니다.")
    print()


def test_evaluate_all():
    """전체 파일 평가 테스트"""
    print("=" * 70)
    print("테스트 3: 전체 파일 평가 (버전 1.0, 오늘 날짜, 모든 파일)")
    print("=" * 70)

    try:
        result = evaluate_dataset(version="1.0")
        print(f"✅ 평가 완료!")
        print(f"   버전: {result['version']}")
        print(f"   날짜: {result['date']}")
        print(f"   평가 파일 수: {result['evaluated_files']}")
        print(f"   Accuracy: {result['overall_metrics']['accuracy']:.4f}")
        print(f"   F1 Score: {result['overall_metrics']['f1_score']:.4f}")
    except Exception as e:
        print(f"❌ 오류: {e}")
    print()


def test_evaluate_with_date():
    """특정 날짜 평가 테스트"""
    print("=" * 70)
    print("테스트 4: 특정 날짜 평가")
    print("=" * 70)

    dates = get_available_dates("1.0")
    if dates:
        test_date = dates[0]
        print(f"평가 날짜: {test_date}")

        try:
            result = evaluate_dataset(version="1.0", date=test_date)
            print(f"✅ 평가 완료!")
            print(f"   평가 파일 수: {result['evaluated_files']}")
            print(f"   TP: {result['confusion_matrix']['TP']}")
            print(f"   FP: {result['confusion_matrix']['FP']}")
            print(f"   TN: {result['confusion_matrix']['TN']}")
            print(f"   FN: {result['confusion_matrix']['FN']}")
        except Exception as e:
            print(f"❌ 오류: {e}")
    else:
        print("⚠️  테스트할 날짜가 없습니다.")
    print()


def test_evaluate_file_range():
    """파일 범위 평가 테스트"""
    print("=" * 70)
    print("테스트 5: 파일 범위 평가 (1-2번 파일만)")
    print("=" * 70)

    try:
        result = evaluate_dataset(
            version="1.0", file_range=[1, 2], include_file_details=True
        )
        print(f"✅ 평가 완료!")
        print(f"   파일 범위: {result['file_range']}")
        print(f"   평가 파일 수: {result['evaluated_files']}")

        if "file_results" in result:
            print(f"   파일별 결과:")
            for file_res in result["file_results"]:
                print(f"      - {file_res['file']}: F1={file_res['f1_score']:.4f}")
    except Exception as e:
        print(f"❌ 오류: {e}")
    print()


def test_evaluate_summary_only():
    """요약만 반환 테스트"""
    print("=" * 70)
    print("테스트 6: 요약만 반환 (파일별 상세 정보 제외)")
    print("=" * 70)

    try:
        result = evaluate_dataset(version="1.0", include_file_details=False)
        print(f"✅ 평가 완료!")
        print(f"   파일별 상세 결과 포함: {'file_results' in result}")
        print(f"   평가 파일 수: {result['evaluated_files']}")
        print(f"   전체 Accuracy: {result['overall_metrics']['accuracy']:.4f}")
        print(f"   전체 Precision: {result['overall_metrics']['precision']:.4f}")
        print(f"   전체 Recall: {result['overall_metrics']['recall']:.4f}")
    except Exception as e:
        print(f"❌ 오류: {e}")
    print()


def main():
    """모든 테스트 실행"""
    print("\n")
    print("🧪 MCP 서버 기능 테스트 시작\n")

    test_list_versions()
    test_list_dates()
    test_evaluate_all()
    test_evaluate_with_date()
    test_evaluate_file_range()
    test_evaluate_summary_only()

    print("=" * 70)
    print("✅ 모든 테스트 완료!")
    print("=" * 70)
    print()


if __name__ == "__main__":
    main()
