import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from azure_prices import build_record, pick_prices  # noqa: E402


def item(price, sku="ND96isrH100v5", product="Virtual Machines NDsr H100 v5 Series"):
    return {"retailPrice": price, "skuName": sku, "productName": product, "unitOfMeasure": "1 Hour"}


class PickPrices(unittest.TestCase):
    def test_linux_ondemand_and_spot_only(self):
        items = [item(98.32), item(102.7, product="Virtual Machines NDsr H100 v5 Series Windows"),
                 item(18.17, sku="ND96isrH100v5 Spot"), item(30.0, sku="ND96isrH100v5 Low Priority")]
        self.assertEqual(pick_prices(items), (98.32, 18.17))

    def test_missing_price_stays_candidate(self):
        rec = build_record("Standard_ND96isr_H100_v5", "nowhere", [], "2026-12-07")
        self.assertEqual(rec["status"], "candidate")
        self.assertIsNone(rec["fields"]["usd_per_hour"]["value"])
        self.assertEqual(rec["fields"]["usd_per_hour"]["status"], "candidate")


if __name__ == "__main__":
    unittest.main()
