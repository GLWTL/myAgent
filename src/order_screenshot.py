"""Read and verify sales order numbers from screenshots."""

import base64
import binascii
import re
import unicodedata
from functools import lru_cache
from io import BytesIO
from threading import Lock

from .erp_tools import build_erp_tools

MAX_IMAGE_BYTES = 2 * 1024 * 1024
MAX_IMAGE_PIXELS = 8_000_000
MAX_ENCODED_LENGTH = ((MAX_IMAGE_BYTES + 2) // 3) * 4
MAX_CANDIDATES = 8
_ORDER_NUMBER = re.compile(
    r"(?<![A-Z0-9])(?:DEMO\s*-\s*SO\s*-\s*[0-9]{3}|XSDD[0-9]{14,17})(?![A-Z0-9])"
)
_INFERENCE_LOCK = Lock()


class OrderScreenshotError(ValueError):
    """An error the user can resolve before retrying a screenshot query."""


def extract_order_numbers(lines):
    numbers = {}
    for line in lines:
        normalized = unicodedata.normalize("NFKC", line).upper()
        normalized = normalized.translate(str.maketrans("‐‑‒–—−", "------"))
        for match in _ORDER_NUMBER.finditer(normalized):
            number = re.sub(r"\s+", "", match.group())
            numbers[number] = None
    return list(numbers)


@lru_cache(maxsize=1)
def _ocr():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        device="cpu",
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )


def _read_image_text(encoded):
    if len(encoded) > MAX_ENCODED_LENGTH:
        raise OrderScreenshotError("每张截图不能超过 2 MB。")

    import numpy as np
    from PIL import Image, UnidentifiedImageError

    try:
        raw = base64.b64decode(encoded, validate=True)
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise OrderScreenshotError("图片为空或超过 2 MB。")
        with Image.open(BytesIO(raw)) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise OrderScreenshotError("订单截图只支持 PNG 和 JPEG。")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise OrderScreenshotError("图片尺寸过大，请裁剪到订单区域后重试。")
            pixels = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
    except (binascii.Error, UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise OrderScreenshotError("截图无法读取，请重新上传 PNG 或 JPEG。") from exc

    with _INFERENCE_LOCK:
        return [line for result in _ocr().predict(pixels) for line in result["rec_texts"]]


def verify_screenshot_orders(images, authorization, tenant_id):
    if not authorization or not tenant_id:
        raise OrderScreenshotError("请先登录，再查询订单截图。")
    candidates = {}
    for index, encoded in enumerate(images, 1):
        numbers = extract_order_numbers(_read_image_text(encoded))
        if not numbers:
            raise OrderScreenshotError(f"第 {index} 张截图没有识别出销售订单号，请裁剪到订单号附近后重试。")
        candidates.update(dict.fromkeys(numbers))
    if len(candidates) > MAX_CANDIDATES:
        raise OrderScreenshotError("截图里的订单太多，请裁剪到要查询的订单后重试。")

    query_order, _, _ = build_erp_tools(authorization, tenant_id)
    verified = []
    unverified = []
    for number in candidates:
        order = query_order.invoke({"order_no": number})
        if order.get("error"):
            raise OrderScreenshotError("暂时无法到 ERP 核验订单，请检查登录状态、查询权限或稍后重试。")
        if order.get("found"):
            verified.append(order["order_no"])
        else:
            unverified.append(number)
    if unverified:
        raise OrderScreenshotError("以下单号在 ERP 中未查到：" + "、".join(unverified) + "。请核对截图或手动输入单号。")
    return tuple(verified)
