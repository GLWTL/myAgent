"""Read-only Ruoyi ERP tools with the incoming user's credentials."""

import os
from decimal import Decimal

import httpx
from langchain_core.tools import tool


# Agent 的 ERP 查询封装，按每次请求传入的身份调用芋道接口。
def build_erp_tools(authorization: str | None, tenant_id: str | None):
    base_url = os.getenv("SPRING_BASE_URL", "http://127.0.0.1:48080").rstrip("/")
    primary_warehouse = os.getenv("ERP_PRIMARY_WAREHOUSE", "演示仓库").strip()

    def query(path: str, **params):
        if not authorization or not tenant_id:
            raise ValueError("请先登录，并提供当前租户身份。")
        token = authorization if authorization.lower().startswith("bearer ") else f"Bearer {authorization}"
        response = httpx.get(
            f"{base_url}/admin-api/erp/{path}",
            params=params,
            headers={"Authorization": token, "tenant-id": tenant_id},
            timeout=10.0,
        )
        response.raise_for_status()
        payload = response.json(parse_float=Decimal)
        if payload.get("code") not in (0, "0"):
            code = str(payload.get("code"))
            if code in {"401", "403"}:
                raise ValueError("登录已失效或当前账号没有此 ERP 查询权限。")
            raise ValueError(f"ERP 返回业务错误（{code}）。")
        return payload["data"]

    @tool
    def get_erp_sale_order(order_no: str) -> dict:
        """Look up a live ERP sales order by its full order number, including the ERP order lines."""
        order_no = order_no.strip()
        if not order_no:
            return {"error": "请提供完整销售单号。"}
        try:
            page_no = 1
            page_size = 100
            while True:
                page = query("sale-order/page", no=order_no, pageNo=page_no, pageSize=page_size)
                rows = page["list"]
                match = next((row for row in rows if row["no"].casefold() == order_no.casefold()), None)
                if match:
                    break
                if not rows or page_no * page_size >= page["total"]:
                    return {"found": False, "order_no": order_no}
                page_no += 1
            order = query("sale-order/get", id=match["id"])
            if order is None:
                return {"found": False, "order_no": order_no}
            items = [
                {
                    "product_id": item["productId"],
                    "product_name": item.get("productName"),
                    "unit": item.get("productUnitName"),
                    "ordered_quantity": str(item["count"]) if item["count"] is not None else None,
                    "shipped_quantity": str(item["outCount"]) if item["outCount"] is not None else None,
                }
                for item in order.get("items") or []
            ]
            return {"found": True, "order_no": order["no"], "status": order["status"], "items": items}
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return {"error": "销售订单查询失败，请检查登录状态、ERP 权限或后端连接。"}

    @tool
    def get_erp_warehouse_stock(
        product_id: int, warehouse: str | None = None
    ) -> dict:
        """Query live book stock for one product in a warehouse.

        Warehouse accepts an exact name or ID. If omitted, prefer the configured
        primary warehouse or fall back to the sole enabled warehouse.
        """
        try:
            choices = [{"id": row["id"], "name": row["name"]} for row in query("warehouse/simple-list")]
            name_or_id = warehouse.strip() if warehouse else primary_warehouse
            matches = [
                row for row in choices
                if str(row["id"]) == name_or_id or row["name"] == name_or_id
            ]
            if not warehouse and not matches:
                matches = choices
            if len(matches) != 1:
                return {"needs_warehouse": True, "warehouses": matches or choices}
            selected = matches[0]
            stock = query("stock/get", productId=product_id, warehouseId=selected["id"])
            result = {
                "found": stock is not None,
                "product_id": product_id,
                "warehouse": selected,
                "other_warehouses": [row for row in choices if row["id"] != selected["id"]],
            }
            if stock is not None:
                count = stock["count"]
                result["book_stock"] = str(count) if count is not None else None
            return result
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return {"error": "仓库库存查询失败，请检查登录状态、ERP 权限或后端连接。"}

    return [get_erp_sale_order, get_erp_warehouse_stock]
