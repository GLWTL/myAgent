"""Fetch live ERP inputs for the order fulfillment skill."""

from pathlib import Path

from langchain_core.tools import tool

from .erp_tools import build_erp_tools


SKILL_FILE = Path(__file__).resolve().parent.parent / "skills" / "erp-order-fulfillment" / "SKILL.md"


# Agent 构建时加载 ERP 履约 Skill 的规则。
def fulfillment_instructions() -> str:
    return SKILL_FILE.read_text(encoding="utf-8").split("---", 2)[2].strip()


# Agent 构建时注册 ERP 履约查询和仓库库存工具。
def build_fulfillment_tools(
    authorization: str | None, tenant_id: str | None, *, order_numbers: tuple[str, ...] = ()
):
    query_order, query_stock, list_orders = build_erp_tools(authorization, tenant_id)

    @tool
    def check_erp_order_fulfillment(
        order_no: str, include_stock: bool = False, warehouse: str | None = None,
        stock_product_ids: list[int] | None = None,
    ) -> dict:
        """Get live ERP order lines and optionally fetch book stock for each product.

        Use a complete sales order number. Set include_stock to true for questions
        about stock coverage or shortages. Warehouse can be an exact name or ID.
        For a confirmed backup check, pass the short products in stock_product_ids.
        Without this filter, fetch stock for all products in the order.
        """
        if order_numbers and order_no.strip().upper() not in order_numbers:
            return {"error": "请使用本轮截图核验通过的订单号。"}
        order = query_order.invoke({"order_no": order_no})
        if not order.get("found"):
            return order

        status = order["status"]
        result = {
            "found": True,
            "order_no": order["order_no"],
            "status": status,
            "status_name": {10: "未审核", 20: "已审核"}.get(status),
            "items": [
                {field: value for field, value in item.items() if field != "item_id"}
                for item in order["items"]
            ],
        }
        if not include_stock:
            return result

        result["stocks"] = []
        selected_warehouse = warehouse
        product_ids = dict.fromkeys(item["product_id"] for item in order["items"])
        if stock_product_ids is not None:
            requested_ids = set(stock_product_ids)
            product_ids = {product_id: None for product_id in product_ids if product_id in requested_ids}
        for product_id in product_ids:
            stock = query_stock.invoke({"product_id": product_id, "warehouse": selected_warehouse})
            if stock.get("needs_warehouse"):
                result.update(stock)
                break
            if "warehouse" in stock:
                selected_warehouse = str(stock["warehouse"]["id"])
            result["stocks"].append({**stock, "product_id": product_id})
        return result

    if order_numbers:
        return [check_erp_order_fulfillment, query_stock]
    return [check_erp_order_fulfillment, query_stock, list_orders]
