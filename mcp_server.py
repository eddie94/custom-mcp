#!/usr/bin/env python3
"""
주차장 추론 결과 평가 MCP 서버

이 서버는 주차장 GT 데이터와 추론 결과를 비교하여 평가 지표를 제공합니다.
"""

import asyncio
import json

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from parking_eval import (
    evaluate_dataset,
    get_available_dates,
    get_available_versions,
)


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


def _handle_list_versions() -> list[TextContent]:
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


def _handle_list_dates(version: str) -> list[TextContent]:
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


def _handle_evaluate(arguments: dict) -> list[TextContent]:
    version = arguments.get("version", "1.0")
    date = arguments.get("date")
    file_range = arguments.get("file_range")
    include_file_details = arguments.get("include_file_details", True)

    result = evaluate_dataset(
        version=version,
        date=date,
        file_range=file_range,
        include_file_details=include_file_details,
    )

    formatted_date = f"{result['date'][:4]}-{result['date'][4:6]}-{result['date'][6:]}"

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
        output += f"\n### 파일별 상세 결과 ({len(result['file_results'])}개 파일)\n"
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


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """도구 호출을 처리합니다."""
    try:
        if name == "list_available_versions":
            return _handle_list_versions()
        if name == "list_available_dates":
            version = arguments.get("version", "1.0")
            return _handle_list_dates(version)
        if name == "evaluate_parking_inference":
            return _handle_evaluate(arguments)
        return [TextContent(type="text", text=f"알 수 없는 도구: {name}")]
    except (OSError, ValueError) as e:
        return [TextContent(type="text", text=f"❌ 오류 발생: {e}")]


async def main():
    """MCP 서버를 시작합니다."""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
