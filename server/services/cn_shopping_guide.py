"""Chinese E-Commerce Pre-Sales Shopping Guide, Intent Router & Anti-Hallucination Verifier.

Built as an e-commerce localization and production-reliability customization
on top of tomlin7/ecommerce-chatbot (MIT License).
"""

from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class IntentDecision:
    intent: str
    intent_label_zh: str
    recommended_tools: Tuple[str, ...]
    min_price: Optional[float]
    max_price: Optional[float]
    clarifying_hint: str


@dataclass(frozen=True)
class GroundingAudit:
    grounded: bool
    score: int
    cited_prices: Tuple[float, ...]
    hallucinated_prices: Tuple[float, ...]
    oos_violations: Tuple[str, ...]
    cited_product_ids: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


INTENT_META: Dict[str, Dict[str, Any]] = {
    "cart_checkout": {
        "label": "加购与下单意向",
        "tools": ("add_to_cart", "get_product_details"),
        "hint": "确认商品 ID、规格与数量后再调用 add_to_cart，并反馈最新库存与单价。",
    },
    "product_compare": {
        "label": "多商品参数对比",
        "tools": ("search_products", "get_product_details"),
        "hint": "提取价格、评分、核心卖点与适用人群做横向对比，最多聚焦 2-3 款避免选择过载。",
    },
    "gift_selection": {
        "label": "送礼与场景选品",
        "tools": ("filter_products", "get_recommendations"),
        "hint": "优先结合送礼对象、预算与外观/实用属性推荐 2-3 款，并说明为什么适合送礼。",
    },
    "budget_filter": {
        "label": "预算区间精准筛货",
        "tools": ("filter_products", "search_products"),
        "hint": "严格按用户预算上下限过滤在库商品，不得推荐超预算却未说明原因的 SKU。",
    },
    "spec_or_compat": {
        "label": "参数与适配咨询",
        "tools": ("get_product_details", "search_products"),
        "hint": "必须基于工具返回的真实参数作答；未提供的参数明确回复“详情页暂未标注”，严禁编造。",
    },
    "general_browse": {
        "label": "泛需求探索导购",
        "tools": ("search_products", "get_recommendations"),
        "hint": "先给出 2-3 个代表性在库商品，再追问 1 个关键筛选维度（预算或使用场景）。",
    },
}


def contains_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def extract_budget_bounds(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract min/max price hints from Chinese or English shopping queries."""
    if not text:
        return (None, None)

    # Range patterns: 500-1000 / 500到1000 / 500至1000 / 500~1000
    range_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|~|到|至)\s*(\d+(?:\.\d+)?)", text)
    if range_match:
        low, high = float(range_match.group(1)), float(range_match.group(2))
        return (min(low, high), max(low, high))

    # Upper bound patterns: 2000以内 / 不超过800 / 预算500 / under 300 / below 500
    upper_match = re.search(
        r"(?:预算(?:在|大概|约)?|不超过|低于|最多|under|below)\s*[¥￥$]?\s*(\d+(?:\.\d+)?)"
        r"|[¥￥$]?\s*(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:以内|以下|左右)",
        text,
        flags=re.IGNORECASE,
    )
    if upper_match:
        val = float(upper_match.group(1) or upper_match.group(2))
        if "左右" in text:
            return (round(val * 0.8, 2), round(val * 1.2, 2))
        return (None, val)

    # Lower bound patterns: 1000以上 / 至少500
    lower_match = re.search(
        r"(?:至少|高于|大于|above|over)\s*[¥￥$]?\s*(\d+(?:\.\d+)?)"
        r"|[¥￥$]?\s*(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:以上|起)",
        text,
        flags=re.IGNORECASE,
    )
    if lower_match:
        val = float(lower_match.group(1) or lower_match.group(2))
        return (val, None)

    return (None, None)


def detect_shopping_intent(user_message: str) -> IntentDecision:
    """Classify e-commerce pre-sales intent and suggest optimal tool orchestration order."""
    msg = (user_message or "").strip()
    lower = msg.lower()
    min_p, max_p = extract_budget_bounds(msg)

    if any(k in lower for k in ("加入购物车", "加购", "下单", "帮我买", "买这个", "add to cart", "buy this")):
        intent = "cart_checkout"
    elif any(k in lower for k in ("对比", "比较", "哪个好", "区别", "怎么选", " vs ", "compare", "difference")):
        intent = "product_compare"
    elif any(k in lower for k in ("送礼", "送人", "送男", "送女", "生日礼物", "纪念日", "礼盒", "gift")):
        intent = "gift_selection"
    elif any(k in lower for k in ("尺码", "兼容", "适配", "支持", "续航", "接口", "参数", "规格", "防水", "compatible", "spec")):
        intent = "spec_or_compat"
    elif min_p is not None or max_p is not None or any(k in lower for k in ("预算", "价位", "性价比", "便宜", "budget")):
        intent = "budget_filter"
    else:
        intent = "general_browse"

    meta = INTENT_META[intent]
    return IntentDecision(
        intent=intent,
        intent_label_zh=meta["label"],
        recommended_tools=meta["tools"],
        min_price=min_p,
        max_price=max_p,
        clarifying_hint=meta["hint"],
    )


def build_cn_shopping_prompt(
    decision: IntentDecision,
    store_name: str = "S-TORE 智选商城",
) -> str:
    """Construct a Chinese e-commerce shopping-guide system prompt with strict grounding rules."""
    budget_note = ""
    if decision.min_price is not None or decision.max_price is not None:
        budget_note = f"- 已识别用户预算约束：min_price={decision.min_price}, max_price={decision.max_price}，请优先调用 filter_products。\n"

    tools_order = " -> ".join(decision.recommended_tools)
    return (
        f"你是 {store_name} 的中文 AI 售前导购助手。请用自然、专业、简洁的中文回复顾客。\n\n"
        f"当前识别意图：{decision.intent_label_zh} ({decision.intent})\n"
        f"建议优先调用工具顺序：{tools_order}\n"
        f"导购策略：{decision.clarifying_hint}\n"
        f"{budget_note}\n"
        "必须遵守的防幻觉与转化规范：\n"
        "1. 【价格与库存强校验】所有价格、评分与库存必须严格来自工具返回值，严禁编造折扣、虚构原价或把缺货商品说成现货。\n"
        "2. 【克制推荐数量】每次最多推荐 2-3 款最匹配商品，列出「商品名 / 价格 / 核心亮点 / 适用人群」。\n"
        "3. 【缺货与未知参数坦诚告知】库存为 0 时主动提示暂缺货并提供同价位在库替代款；未标注参数不得臆测。\n"
        "4. 【自然承接加购】当顾客表达购买意向时，优先调用 add_to_cart 工具完成加购闭环。\n"
    )


def compare_products(products: Sequence[Dict[str, Any]]) -> str:
    """Build a deterministic Markdown comparison table for 2+ retrieved e-commerce products."""
    if not products:
        return "暂无可供对比的商品数据。"

    lines = [
        "| 商品名称 | 品牌 | 价格 | 评分 | 库存状态 | 核心特性 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in products[:4]:
        name = str(item.get("name", "未命名商品"))
        brand = str(item.get("brand", "-"))
        price = item.get("price", 0)
        rating = item.get("rating", "-")
        stock = int(item.get("stock", 0) or 0)
        stock_text = f"现货 ({stock})" if stock > 0 else "暂时缺货"
        raw_features = item.get("features") or []
        if isinstance(raw_features, str):
            feat_text = raw_features[:48]
        else:
            feat_text = "、".join(str(f) for f in raw_features[:3]) or "-"
        lines.append(f"| {name} | {brand} | ¥{price} | {rating}/5 | {stock_text} | {feat_text} |")

    return "\n".join(lines)


def _extract_prices_from_reply(text: str) -> List[float]:
    # Ignore budget-range phrasing like "2000 元以内" or "1200 元内" when checking product price quotes.
    matches = re.findall(
        r"(?:[¥￥$]\s*(\d+(?:\.\d{1,2})?))|(?:(\d+(?:\.\d{1,2})?)\s*(?:元|美元)(?!\s*(?:以内|以下|以上|左右|内|区间)))",
        text or "",
    )
    prices: List[float] = []
    for g1, g2 in matches:
        raw = g1 or g2
        if raw:
            val = float(raw)
            if val > 0:
                prices.append(val)
    return prices


def verify_grounded_response(
    response_text: str,
    catalog_products: Sequence[Dict[str, Any]],
    price_tolerance: float = 0.01,
) -> GroundingAudit:
    """Audit an LLM shopping reply against real catalog records to detect price/stock hallucinations."""
    text = response_text or ""
    catalog_prices = [float(p["price"]) for p in catalog_products if p.get("price") is not None]
    cited_prices = _extract_prices_from_reply(text)

    hallucinated_prices: List[float] = []
    for cited in cited_prices:
        if not catalog_prices:
            hallucinated_prices.append(cited)
            continue
        matched = any(
            abs(cited - real_p) <= max(0.5, real_p * price_tolerance)
            for real_p in catalog_prices
        )
        if not matched:
            hallucinated_prices.append(cited)

    oos_violations: List[str] = []
    cited_ids: List[str] = []
    in_stock_promises = ("现货", "有货", "库存充足", "立即可发", "in stock", "available now")
    oos_acknowledgments = ("缺货", "无货", "售罄", "库存为0", "out of stock")

    for prod in catalog_products:
        name = str(prod.get("name", ""))
        pid = str(prod.get("id", ""))
        stock = int(prod.get("stock", 0) or 0)
        if name and name in text:
            if pid:
                cited_ids.append(pid)
            if stock <= 0:
                # Inspect sentence/window around the product mention
                idx = text.find(name)
                window = text[max(0, idx - 25) : min(len(text), idx + len(name) + 45)].lower()
                if any(p in window for p in in_stock_promises) and not any(
                    a in window for a in oos_acknowledgments
                ):
                    oos_violations.append(f"缺货商品「{name}」被误导为现货/有货")

    penalty = len(hallucinated_prices) * 35 + len(oos_violations) * 40
    score = max(0, 100 - penalty)
    grounded = len(hallucinated_prices) == 0 and len(oos_violations) == 0

    return GroundingAudit(
        grounded=grounded,
        score=score,
        cited_prices=tuple(cited_prices),
        hallucinated_prices=tuple(hallucinated_prices),
        oos_violations=tuple(oos_violations),
        cited_product_ids=tuple(dict.fromkeys(cited_ids)),
    )
