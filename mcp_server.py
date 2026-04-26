#!/usr/bin/env python3
"""
주차장 추론 결과 평가 MCP 서버

이 서버는 주차장 GT 데이터와 추론 결과를 비교하여 평가 지표를 제공합니다.
"""

import asyncio
import json
import os
from datetime import datetime

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool


def calculate_metrics(tp, fp, tn, fn):
    """평가 지표를 계산합니다."""
    total = tp + fp + tn + fn

    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    return accuracy, precision, recall, f1_score


def evaluate_file(gt_file, pred_file):
    """단일 파일 쌍을 평가합니다."""
    with open(gt_file, "r") as f:
        gt_lines = f.readlines()

    with open(pred_file, "r") as f:
        pred_lines = f.readlines()

    tp = fp = tn = fn = 0

    for i, gt_line in enumerate(gt_lines):
        if i >= len(pred_lines):
            gt_status = int(gt_line.strip().split(",")[8])
            if gt_status == 1:
                fn += 1
            else:
                tn += 1
            continue

        gt_parts = gt_line.strip().split(",")
        pred_parts = pred_lines[i].strip().split(",")

        gt_status = int(gt_parts[8].strip())
        pred_status = int(pred_parts[8].strip())

        if gt_status == 1 and pred_status == 1:
            tp += 1
        elif gt_status == 0 and pred_status == 1:
            fp += 1
        elif gt_status == 0 and pred_status == 0:
            tn += 1
        elif gt_status == 1 and pred_status == 0:
            fn += 1

    if len(pred_lines) > len(gt_lines):
        extra_predictions = len(pred_lines) - len(gt_lines)
        fp += extra_predictions

    return tp, fp, tn, fn


def get_available_dates(version="1.0"):
    """특정 버전에서 사용 가능한 날짜 목록을 반환합니다."""
    gt_folder = os.path.join("gt_data", version)
    if not os.path.exists(gt_folder):
        return []

    dates = set()
    for filename in os.listdir(gt_folder):
        if filename.endswith(".txt") and "-" in filename:
            date_part = filename.split("-")[0]
            if len(date_part) == 8 and date_part.isdigit():
                dates.add(date_part)
    return sorted(list(dates))


def get_available_versions():
    """사용 가능한 버전 목록을 반환합니다."""
    versions = []
    if os.path.exists("gt_data"):
        versions = [
            d
            for d in os.listdir("gt_data")
            if os.path.isdir(os.path.join("gt_data", d))
        ]
    return sorted(versions)


def evaluate_dataset(
    version="1.0", date=None, file_range=None, include_file_details=True
):
    """
    전체 데이터셋을 평가합니다.

    Args:
        version: 평가할 모델 버전
        date: 평가할 날짜 (YYYYMMDD 형식, None이면 오늘 날짜)
        file_range: 평가할 파일 범위 [start, end] (None이면 모든 파일)
        include_file_details: 파일별 상세 결과 포함 여부
    """
    gt_folder = os.path.join("gt_data", version)
    pred_folder = os.path.join("inference_results", version)

    # 날짜 설정
    if date is None:
        date_str = datetime.now().strftime("%Y%m%d")
    else:
        date_str = date

    total_tp = total_fp = total_tn = total_fn = 0
    file_results = []

    # 파일 범위 설정
    if file_range is None:
        # 폴더에서 모든 파일 찾기
        if os.path.exists(gt_folder):
            files = [
                f
                for f in os.listdir(gt_folder)
                if f.startswith(date_str) and f.endswith(".txt")
            ]
            file_numbers = []
            for f in files:
                try:
                    num = int(f.replace(date_str + "-", "").replace(".txt", ""))
                    file_numbers.append(num)
                except:
                    continue
            file_numbers = sorted(file_numbers)
        else:
            file_numbers = []
    else:
        file_numbers = list(range(file_range[0], file_range[1] + 1))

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

    result = {
        "version": version,
        "date": date_str,
        "file_range": file_range if file_range else "all",
        "total_files": len(file_numbers),
        "evaluated_files": len(file_results)
        if include_file_details
        else len(
            [
                f
                for f in file_numbers
                if os.path.exists(os.path.join(gt_folder, f"{date_str}-{f}.txt"))
            ]
        ),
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


# MCP 서버 생성
app = Server("parking-evaluation-server")


@app.list_tools()
async def list_tools() -> list[Tool]:
    """사용 가능한 도구 목록을 반환합니다."""
    return [
        Tool(
            name="evaluate_parking_inference",
            description="주차장 추론 결과를 평가하여 정확도, Precision, Recall, F1 Score 등의 지표를 반환합니다. 날짜, 버전, 파일 범위 등 다양한 조건으로 필터링할 수 있습니다.",
            inputSchema={
                "type": "object",
                "properties": {
                    "version": {
                        "type": "string",
                        "description": "평가할 모델 버전 (예: '1.0', '2.0'). 기본값은 '1.0'",
                    },
                    "date": {
                        "type": "string",
                        "description": "평가할 날짜 (YYYYMMDD 형식, 예: '20260421'). 지정하지 않으면 오늘 날짜 사용",
                    },
                    "file_range": {
                        "type": "array",
                        "description": "평가할 파일 번호 범위 [시작, 끝] (예: [1, 5]). 지정하지 않으면 모든 파일 평가",
                        "items": {"type": "integer"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "include_file_details": {
                        "type": "boolean",
                        "description": "파일별 상세 결과 포함 여부. true이면 각 파일의 개별 지표 포함, false이면 전체 요약만 반환",
                        "default": True,
                    },
                },
                "required": [],
            },
        ),
        Tool(
            name="list_available_versions",
            description="평가 가능한 모델 버전 목록을 반환합니다.",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": [],
            },
        ),
        Tool(
            name="list_available_dates",
            description="특정 버전에서 평가 가능한 날짜 목록을 반환합니다.",
            inputSchema={
                "type": "object",
                "properties": {
                    "version": {
                        "type": "string",
                        "description": "조회할 모델 버전 (예: '1.0')",
                        "default": "1.0",
                    },
                },
                "required": [],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """도구 호출을 처리합니다."""

    if name == "list_available_versions":
        try:
            versions = get_available_versions()
            output = "## 사용 가능한 버전 목록\n\n"
            if versions:
                for v in versions:
                    output += f"- **{v}**\n"
            else:
                output += "사용 가능한 버전이 없습니다.\n"

            return [
                TextContent(type="text", text=output),
                TextContent(
                    type="text",
                    text=f"\n```json\n{json.dumps({'versions': versions}, indent=2)}\n```",
                ),
            ]
        except Exception as e:
            return [TextContent(type="text", text=f"❌ 오류 발생: {str(e)}")]

    elif name == "list_available_dates":
        version = arguments.get("version", "1.0")
        try:
            dates = get_available_dates(version)
            output = f"## 버전 {version}의 사용 가능한 날짜 목록\n\n"
            if dates:
                for d in dates:
                    formatted_date = f"{d[:4]}-{d[4:6]}-{d[6:]}"
                    output += f"- **{d}** ({formatted_date})\n"
            else:
                output += f"버전 {version}에 사용 가능한 날짜가 없습니다.\n"

            return [
                TextContent(type="text", text=output),
                TextContent(
                    type="text",
                    text=f"\n```json\n{json.dumps({'version': version, 'dates': dates}, indent=2)}\n```",
                ),
            ]
        except Exception as e:
            return [TextContent(type="text", text=f"❌ 오류 발생: {str(e)}")]

    elif name == "evaluate_parking_inference":
        version = arguments.get("version", "1.0")
        date = arguments.get("date")
        file_range = arguments.get("file_range")
        include_file_details = arguments.get("include_file_details", True)

        try:
            result = evaluate_dataset(
                version=version,
                date=date,
                file_range=file_range,
                include_file_details=include_file_details,
            )

            formatted_date = (
                f"{result['date'][:4]}-{result['date'][4:6]}-{result['date'][6:]}"
            )

            output = f"""
# 주차장 추론 결과 평가

## 📋 평가 조건
- **버전**: v{result["version"]}
- **날짜**: {formatted_date} ({result["date"]})
- **파일 범위**: {result["file_range"]}
- **평가 파일 수**: {result["evaluated_files"]}개

## 📊 전체 평가 결과

### Confusion Matrix
- **TP (True Positive)**: {result["confusion_matrix"]["TP"]} - 빈 공간을 빈 공간으로 정확히 예측
- **FP (False Positive)**: {result["confusion_matrix"]["FP"]} - 주차된 곳을 빈 공간으로 잘못 예측 (오탐지)
- **TN (True Negative)**: {result["confusion_matrix"]["TN"]} - 주차된 곳을 주차됨으로 정확히 예측
- **FN (False Negative)**: {result["confusion_matrix"]["FN"]} - 빈 공간을 주차됨으로 잘못 예측 (미탐지)

### 전체 평가 지표
- **Accuracy**: {result["overall_metrics"]["accuracy"]:.4f}
- **Precision**: {result["overall_metrics"]["precision"]:.4f}
- **Recall**: {result["overall_metrics"]["recall"]:.4f}
- **F1 Score**: {result["overall_metrics"]["f1_score"]:.4f}
"""

            if include_file_details and "file_results" in result:
                output += (
                    f"\n### 파일별 상세 결과 ({len(result['file_results'])}개 파일)\n"
                )
                for file_result in result["file_results"]:
                    output += f"""
**{file_result["file"]}**
- TP: {file_result["tp"]}, FP: {file_result["fp"]}, TN: {file_result["tn"]}, FN: {file_result["fn"]}
- Accuracy: {file_result["accuracy"]:.4f}, Precision: {file_result["precision"]:.4f}, Recall: {file_result["recall"]:.4f}, F1: {file_result["f1_score"]:.4f}
"""

            return [
                TextContent(type="text", text=output),
                TextContent(
                    type="text",
                    text=f"\n\n**JSON 결과:**\n```json\n{json.dumps(result, indent=2, ensure_ascii=False)}\n```",
                ),
            ]
        except Exception as e:
            return [TextContent(type="text", text=f"❌ 평가 중 오류 발생: {str(e)}")]

    return [TextContent(type="text", text=f"알 수 없는 도구: {name}")]


async def main():
    """MCP 서버를 시작합니다."""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
