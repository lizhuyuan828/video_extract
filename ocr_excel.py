import re
import os
from datetime import datetime, timedelta
from pathlib import Path

# 已使用本地缓存模型；避免每次启动都等待不可用的模型源网络检查。
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import pandas as pd
from paddleocr import PaddleOCR


# 改为你的两个截图文件夹名称
IMAGE_FOLDERS = [
    # Path("1_screenshots"),
    # Path("2_screenshots"),
    Path("test"),
]

OUTPUT_FILE = Path("截图表格数据.xlsx")

# 目标表格在截图中的相对位置（左、上、右、下）。
# 必须包含标题行（其中含实时日期时间）和两行数据；下方趋势图不纳入。
# 表格位置变化时，按实际画面比例调整这些值。
TABLE_REGION = (0.10, 0.05, 0.90, 0.28)

# 限制送入 OCR 的最大宽度，进一步减少计算量；None 表示保留原始尺寸。
# 原图较宽；缩放到 960 像素可显著降低 CPU 推理耗时，同时仍保留表格数值清晰度。
MAX_OCR_WIDTH = 960

# 可见时间戳格式，如 2026-08-25 10:30:00
TIME_PATTERN = re.compile(
    r"(20\d{2})\D?(\d{1,2})\D?(\d{1,2})\D*?(\d{1,2}):(\d{2})(?::(\d{2}))?"
)


def get_screenshot_seconds(filename: str):
    """从 frame_00001_00h00m05s.jpg 读取 5 秒。"""
    match = re.search(r"(\d{2})h(\d{2})m(\d{2})s", filename)
    if not match:
        return None

    hours, minutes, seconds = map(int, match.groups())
    return hours * 3600 + minutes * 60 + seconds


def normalize_timestamp(text: str):
    """将 OCR 识别的中文／斜杠日期统一为 datetime。"""
    text = (
        text.replace("年", "-")
        .replace("月", "-")
        .replace("日", " ")
        .replace("/", "-")
        .replace(".", "-")
    )
    text = re.sub(r"\s+", " ", text).strip()

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    return None


def extract_visible_time(text: str):
    """从 OCR 文本中提取时间；兼容 OCR 把日期和时间粘连的情况。"""
    match = TIME_PATTERN.search(text.replace("：", ":"))
    if not match:
        return None
    year, month, day, hour, minute, second = match.groups()
    try:
        return datetime(
            int(year), int(month), int(day), int(hour), int(minute),
            int(second or 0),
        )
    except ValueError:
        return None


def extract_table_rows(result):
    """根据 OCR 文本框的横纵坐标，把两层表格数值拆分为独立数据行。"""
    column_names = ["开度(°)", "流量(m³/天)", "油压(Mpa)", "套压(Mpa)", "温度(℃)", "湿度(g/m³)"]
    header_keywords = ["开度", "流量", "油压", "套压", "温度", "湿度"]
    detections = []
    for item in result or []:
        texts = item.get("rec_texts", [])
        polygons = item.get("rec_polys", [])
        for text, polygon in zip(texts, polygons):
            center_x = float(polygon[:, 0].mean())
            center_y = float(polygon[:, 1].mean())
            detections.append((str(text), center_x, center_y))

    headers = []
    for text, center_x, center_y in detections:
        for keyword, name in zip(header_keywords, column_names):
            if keyword in text:
                headers.append((name, center_x, center_y))
                break
    # 轻量模型偶尔会把中文表头识别为形近字；表格列顺序固定，
    # 此时仍可按数值从左到右的顺序可靠映射。
    header_y = (
        sum(item[2] for item in headers) / len(headers)
        if len(headers) >= 3 else 60
    )
    value_items = [
        item for item in detections
        if item[2] > header_y + 20 and re.fullmatch(r"\d+(?:\.\d+)?", item[0])
    ]
    row_centers = []
    for _, _, center_y in sorted(value_items, key=lambda item: item[2]):
        if not row_centers or abs(center_y - row_centers[-1]) > 20:
            row_centers.append(center_y)

    rows = []
    for index, row_y in enumerate(row_centers):
        row = {"层级": ("一层", "二层")[index] if index < 2 else f"第{index + 1}行"}
        row_values = sorted(
            (item for item in value_items if abs(item[2] - row_y) <= 20),
            key=lambda item: item[1],
        )
        # 各列横向位置固定。按从左到右的数值顺序映射，不受中文表头误识别影响。
        for name, (text, _, _) in zip(column_names, row_values):
            row[name] = text
        if len(row) > 1:
            rows.append(row)
    return rows


def build_export_rows(raw_df):
    """把同一截图的两层数据横向合并为一行，匹配用户提供的 Excel 表头。"""
    fields = [
        ("流量(m³/d)", "流量(m³/天)"),
        ("嘴前压力(MPa)", "油压(Mpa)"),
        ("嘴后压力(MPa)", "套压(Mpa)"),
        ("温度(℃)", "温度(℃)"),
        ("开度(%)", "开度(°)"),
    ]
    exported = []
    for image_name, group in raw_df.groupby("图片文件名", sort=False):
        first = group.iloc[0]
        record_time = first["最终时间戳"]
        row = {"记录时间": record_time.time() if pd.notna(record_time) else None}
        for layer_number, layer_name in enumerate(("一层", "二层"), start=1):
            layer_data = group[group["层级"] == layer_name]
            layer = layer_data.iloc[0] if not layer_data.empty else {}
            for output_name, source_name in fields:
                value = layer.get(source_name) if hasattr(layer, "get") else None
                if isinstance(value, str) and re.fullmatch(r"\d+(?:\.\d+)?", value):
                    value = float(value)
                row[f"层段 {layer_number}|{output_name}"] = value
        row["截图名称"] = Path(image_name).stem
        exported.append(row)
    return exported


def write_formatted_excel(rows):
    """写出两行合并表头的工作表，布局与用户提供的模板一致。"""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "实时数据"
    sheet.merge_cells("A1:A2")
    sheet.merge_cells("B1:F1")
    sheet.merge_cells("G1:K1")
    sheet.merge_cells("L1:L2")
    sheet["A1"] = "记录时间"
    sheet["B1"] = "【层段 1】"
    sheet["G1"] = "【层段 2】"
    sheet["L1"] = "截图名称"
    subheaders = ["流量(m³/d)", "嘴前压力(MPa)", "嘴后压力(MPa)", "温度(℃)", "开度(%)"]
    for start_column in (2, 7):
        for offset, header in enumerate(subheaders):
            sheet.cell(2, start_column + offset, header)

    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for row_index in (1, 2):
        for cell in sheet[row_index]:
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center")

    for row_index, row in enumerate(rows, start=3):
        sheet.cell(row_index, 1, row.get("记录时间"))
        for layer_number, start_column in ((1, 2), (2, 7)):
            for offset, header in enumerate(subheaders):
                sheet.cell(row_index, start_column + offset, row.get(f"层段 {layer_number}|{header}"))
        sheet.cell(row_index, 12, row.get("截图名称"))
        sheet.cell(row_index, 1).number_format = "hh:mm:ss"

    widths = [13, 14, 17, 17, 14, 12, 14, 17, 17, 14, 12, 30]
    for index, width in enumerate(widths, start=1):
        sheet.column_dimensions[chr(64 + index)].width = width
    sheet.freeze_panes = "A3"
    workbook.save(OUTPUT_FILE)


def collect_images():
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    files = []
    for folder in IMAGE_FOLDERS:
        if folder.exists():
            files.extend(
                image for image in folder.rglob("*")
                if image.suffix.lower() in extensions
            )
        else:
            print(f"跳过不存在的文件夹：{folder}")
    return sorted(files)


def crop_table_region(image):
    """裁剪顶部目标表格，并按需等比缩小。"""
    height, width = image.shape[:2]
    left_ratio, top_ratio, right_ratio, bottom_ratio = TABLE_REGION
    left = int(width * left_ratio)
    top = int(height * top_ratio)
    right = int(width * right_ratio)
    bottom = int(height * bottom_ratio)
    table = image[top:bottom, left:right]

    if table.size == 0:
        return None

    if MAX_OCR_WIDTH and table.shape[1] > MAX_OCR_WIDTH:
        scale = MAX_OCR_WIDTH / table.shape[1]
        table = cv2.resize(
            table,
            (MAX_OCR_WIDTH, round(table.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return table


def main():
    # 当前 PaddleOCR 会默认加载“文本行方向分类”模型。截图中的表格文字
    # 本身是横向的，无需该模型；显式关闭它还可避开本机该模型缓存的权限错误。
    ocr = PaddleOCR(
        lang="ch",
        use_doc_orientation_classify=False,
        # 截图是规则的横向画面，无需文档矫正；关闭后不再加载 UVDoc 模型。
        use_doc_unwarping=False,
        use_textline_orientation=False,
        # server 模型在无 GPU 的本机 CPU 上推理很慢，改用轻量 mobile 模型。
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        # 该环境的 oneDNN 与当前 Paddle 版本不兼容，会在推理时抛出
        # ConvertPirAttribute2RuntimeAttribute 错误。
        enable_mkldnn=False,
    )
    rows = []

    for image_path in collect_images():
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"无法读取：{image_path}")
            continue

        top_table = crop_table_region(image)
        if top_table is None:
            print(f"无法裁剪表格区域：{image_path}")
            continue

        result = ocr.predict(top_table)
        texts = []
        if result:
            # PaddleOCR 返回结果中含 rec_texts
            for item in result:
                texts.extend(item.get("rec_texts", []))

        ocr_text = " | ".join(str(text) for text in texts)
        screenshot_seconds = get_screenshot_seconds(image_path.name)

        visible_time = extract_visible_time(ocr_text)
        table_rows = extract_table_rows(result)
        # 若某张图未成功拆出数值，仍保留原始 OCR 文本，方便核查。
        if not table_rows:
            table_rows = [{"层级": "未识别"}]

        for table_row in table_rows:
            rows.append({
                "截图文件夹": image_path.parent.name,
                "图片文件名": image_path.name,
                "图片路径": str(image_path.resolve()),
                "截图时刻_秒": screenshot_seconds,
                "截图时刻": (
                    str(timedelta(seconds=screenshot_seconds))
                    if screenshot_seconds is not None else ""
                ),
                "表格识别时间戳": visible_time,
                "顶部表格OCR原文": ocr_text,
                **table_row,
            })

        print(f"已识别：{image_path.name}")

    df = pd.DataFrame(rows)

    # 用所有“可见时间戳 - 截图时刻”推算视频起始时间。
    valid = df.dropna(subset=["表格识别时间戳", "截图时刻_秒"]).copy()
    if not valid.empty:
        valid["推算起始时间"] = valid.apply(
            lambda row: row["表格识别时间戳"]
            - timedelta(seconds=int(row["截图时刻_秒"])),
            axis=1,
        )
        # 取最常见的基准时间，降低 OCR 个别误识别的影响
        base_time = valid["推算起始时间"].mode().iloc[0]

        def final_time(row):
            if pd.notna(row["表格识别时间戳"]):
                return row["表格识别时间戳"], "图片表格识别"
            if row["截图时刻_秒"] is not None:
                return base_time + timedelta(seconds=int(row["截图时刻_秒"])), "按截图时刻推算"
            return None, "无法确定"

        result = df.apply(final_time, axis=1)
        df["最终时间戳"] = [item[0] for item in result]
        df["时间来源"] = [item[1] for item in result]
    else:
        df["最终时间戳"] = None
        df["时间来源"] = "未识别到可用时间戳"

    write_formatted_excel(build_export_rows(df))
    print(f"\n完成，Excel 已生成：{OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    main()
