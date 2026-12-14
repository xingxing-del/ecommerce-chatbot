"""Unit tests for the Chinese e-commerce shopping guide and offline eval suite."""

import sys
import unittest
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]
SERVICES_DIR = SERVER_DIR / "services"
for p in (str(SERVER_DIR), str(SERVICES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.shopping_eval import run_eval
from cn_shopping_guide import (
    build_cn_shopping_prompt,
    compare_products,
    contains_chinese,
    detect_shopping_intent,
    extract_budget_bounds,
    verify_grounded_response,
)


class TestCnShoppingGuide(unittest.TestCase):
    def test_budget_extraction_and_intent_routing(self):
        self.assertEqual(extract_budget_bounds("预算 1500 以内轻薄本"), (None, 1500.0))
        self.assertEqual(extract_budget_bounds("300到600元桌面小家电"), (300.0, 600.0))
        self.assertTrue(contains_chinese("送男朋友生日礼物"))

        decision = detect_shopping_intent("帮我挑一个送男朋友的生日礼物，预算 500 左右")
        self.assertEqual(decision.intent, "gift_selection")
        self.assertEqual(decision.min_price, 400.0)
        self.assertEqual(decision.max_price, 600.0)

        prompt = build_cn_shopping_prompt(decision)
        self.assertIn("价格与库存强校验", prompt)
        self.assertIn("送礼与场景选品", prompt)

    def test_compare_products_table(self):
        table = compare_products(
            [
                {"id": "1", "name": "A耳机", "brand": "BrandA", "price": 499, "rating": 4.9, "stock": 10, "features": ["降噪", "续航长"]},
                {"id": "2", "name": "B耳机", "brand": "BrandB", "price": 599, "rating": 4.8, "stock": 0, "features": ["低延迟"]},
            ]
        )
        self.assertIn("| A耳机 | BrandA | ¥499 | 4.9/5 | 现货 (10) |", table)
        self.assertIn("| B耳机 | BrandB | ¥599 | 4.8/5 | 暂时缺货 |", table)

    def test_grounding_verifier_catches_price_and_oos_hallucinations(self):
        catalog = [
            {"id": "sku-1", "name": "KeyCraft 75", "price": 599, "stock": 10},
            {"id": "sku-2", "name": "UltraWatch 钛金属", "price": 2999, "stock": 0},
        ]
        bad_price = verify_grounded_response("KeyCraft 75 今天只要 ¥299 限时秒杀！", catalog)
        self.assertFalse(bad_price.grounded)
        self.assertEqual(bad_price.hallucinated_prices, (299.0,))

        bad_oos = verify_grounded_response("UltraWatch 钛金属（¥2999）目前现货立即可发！", catalog)
        self.assertFalse(bad_oos.grounded)
        self.assertEqual(len(bad_oos.oos_violations), 1)

        good_oos = verify_grounded_response("UltraWatch 钛金属（¥2999）目前暂时缺货，建议看看同价位在库款。", catalog)
        self.assertTrue(good_oos.grounded)
        self.assertEqual(good_oos.score, 100)

    def test_offline_10_case_eval_benchmark(self):
        summary = run_eval()
        self.assertEqual(summary["total_cases"], 10)
        self.assertEqual(summary["intent_accuracy"], 1.0)
        self.assertEqual(summary["tool_hit_rate"], 1.0)
        self.assertEqual(summary["budget_extraction_accuracy"], 1.0)
        self.assertEqual(summary["hallucination_guardrail_accuracy"], 1.0)
        self.assertEqual(summary["failures"], [])


if __name__ == "__main__":
    unittest.main()
