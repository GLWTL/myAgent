"""Preview and confirm a sales order quantity edit."""

import os
import re
from decimal import Decimal
from threading import Lock
from time import monotonic

import httpx
from langchain_core.tools import tool

from .erp_tools import build_erp_tools


_CONFIRM = {"确定", "确认", "确定修改", "确认修改"}
_CANCEL = {"取消", "不修改", "不用修改"}
_QUANTITY = re.compile(r"[0-9]{1,18}(?:\.[0-9]{1,6})?")
_pending = {}
_lock = Lock()


def build_order_quantity_tool(authorization, tenant_id, conversation_id):
    query_order, _, _ = build_erp_tools(authorization, tenant_id)
    scope = (authorization, tenant_id, conversation_id)

    @tool
    def preview_erp_order_quantity_change(
        order_no: str, product_id: int, quantity: str, line_number: int | None = None
    ) -> dict:
        """Preview setting one product line's ordered quantity on an unapproved sales order.

        Require the full order number, ERP product ID and explicit positive target quantity.
        For repeated product lines, ask the user to select a returned line number, without displaying internal IDs.
        Show the order number, product name, old/new quantity and selected line number when applicable. Ask whether to apply it, then wait for 确定 or 取消.
        """
        if not authorization or not tenant_id:
            return {"error": "请先登录后操作。"}
        quantity = quantity.strip()
        if not _QUANTITY.fullmatch(quantity):
            return {"error": "目标订购量必须大于零，最多保留 6 位小数。"}
        target = Decimal(quantity)
        if target <= 0:
            return {"error": "目标订购量必须大于零，最多保留 6 位小数。"}
        order = query_order.invoke({"order_no": order_no})
        if not order.get("found"):
            return order
        if order["status"] != 10:
            return {"error": "该订单不是未审核状态，无法修改。"}
        ordered_items = sorted(order["items"], key=lambda item: int(item["item_id"]))
        choices = [(number, item) for number, item in enumerate(ordered_items, 1)
                   if int(item["product_id"]) == product_id]
        if line_number is not None:
            choices = [(number, item) for number, item in choices if number == line_number]
        if not choices:
            return {"error": "这张订单中找不到对应的商品或明细行。"}
        if len(choices) > 1:
            return {
                "error": "该商品有多条明细，请选择要修改的行号。",
                "lines": [
                    {"line_number": number, "product_name": item["product_name"],
                     "quantity": item["ordered_quantity"], "unit": item["unit"]}
                    for number, item in choices
                ],
            }
        number, item = choices[0]
        if item["ordered_quantity"] is None:
            return {"error": "原订购量缺失，无法确认修改。"}
        previous = Decimal(item["ordered_quantity"])
        if item["shipped_quantity"] is not None and target < Decimal(item["shipped_quantity"]):
            return {"error": "目标订购量不能小于已出库量。"}
        if previous == target:
            return {"message": "目标数量与原订购量相同，无需修改。"}
        payload = {
            "orderId": order["order_id"], "itemId": item["item_id"], "productId": product_id,
            "expectedQuantity": format(previous, "f"), "quantity": format(target, "f"),
        }
        now = monotonic()
        with _lock:
            for key, (expires, *_) in list(_pending.items()):
                if expires <= now:
                    _pending.pop(key)
            if scope in _pending:
                return {"error": "本轮已有一项待确认的修改，请先核对该预览。"}
            _pending[scope] = (now + 300, payload, order["order_no"], item["product_name"], item["unit"])
        return {
            "order_no": order["order_no"],
            "product_name": item["product_name"], "unit": item["unit"],
            **({"line_number": number} if line_number is not None else {}),
            "old_quantity": format(previous.normalize(), "f"),
            "new_quantity": format(target.normalize(), "f"),
            "confirmation_prompt": "确定修改订购量吗？请回复「确定」或「取消」。",
        }

    return preview_erp_order_quantity_change


def confirm_order_quantity_change(question, authorization, tenant_id, conversation_id):
    """Execute a one-use confirmation typed by the user, outside model tool calls."""
    choice = question.strip().rstrip("。！!").strip()
    scope = (authorization, tenant_id, conversation_id)
    with _lock:
        pending = _pending.pop(scope, None)
    if pending is None:
        return None
    if choice in _CANCEL:
        return "已取消这次订购量修改。"
    if choice not in _CONFIRM:
        return None
    expires, payload, order_no, product_name, unit = pending
    if expires <= monotonic():
        return "这次修改预览已过期，请重新发起修改。"

    token = authorization if authorization.lower().startswith("bearer ") else f"Bearer {authorization}"
    base_url = os.getenv("SPRING_BASE_URL", "http://127.0.0.1:48080").rstrip("/")
    try:
        response = httpx.put(
            f"{base_url}/admin-api/erp/sale-order/update-item-quantity", json=payload,
            headers={"Authorization": token, "tenant-id": tenant_id}, timeout=10.0,
        )
        response.raise_for_status()
        result = response.json()
    except (httpx.HTTPError, ValueError):
        return "暂未确认修改结果，请先查订单当前数量，再决定是否重新提交。"
    if result.get("code") not in (0, "0") or result.get("data") is not True:
        return f"修改未完成：{result.get('msg') or 'ERP 未确认修改成功'}。"
    quantity = format(Decimal(payload["quantity"]).normalize(), "f")
    return f"已将 **{order_no}** 中「{product_name}」的订购量改为 **{quantity}{unit or ''}**。"

