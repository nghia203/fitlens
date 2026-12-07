"""Write data/prices/azure-*.json from the public Azure Retail Prices API (no login needed).

    uv run python3 tools/azure_prices.py [--region eastus ...]

Only SKUs in SKUS are fetched: each needs a GPU in data/hardware and a sourced GPU count.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA  # noqa: E402

API = "https://prices.azure.com/api/retail/prices"

# arm SKU -> (hardware_id, gpu_count source). Add a row when the GPU exists in data/hardware.
SKUS = {
    "Standard_ND96isr_H100_v5": {
        "hardware_id": "nvidia-h100-sxm",
        "gpu_count": 8,
        "source": {
            "url": "https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ndh100v5-series",
            "title": "ND-H100-v5 sizes series (Microsoft Learn)",
            "excerpt": "Accelerators 8 GPUs Nvidia H100 GPU (80GB) ... Standard_ND96isr_H100_v5 8 640",
        },
        "note": "Microsoft không ghi SXM hay PCIe; 80 GB + NVLink khớp H100 SXM.",
    },
}


def api_url(sku: str, region: str) -> str:
    flt = (f"serviceName eq 'Virtual Machines' and armSkuName eq '{sku}' "
           f"and armRegionName eq '{region}' and priceType eq 'Consumption'")
    return f"{API}?{urllib.parse.urlencode({'$filter': flt})}"


def pick_prices(items: list[dict]) -> tuple[float | None, float | None]:
    """(on-demand, spot) Linux hourly USD; Windows and Low Priority meters are skipped."""
    ondemand = spot = None
    for it in items:
        if "Windows" in it["productName"] or "Low Priority" in it["skuName"] or it["unitOfMeasure"] != "1 Hour":
            continue
        if it["skuName"].endswith(" Spot"):
            spot = it["retailPrice"]
        else:
            ondemand = it["retailPrice"]
    return ondemand, spot


def price_field(value: float | None, url: str, today: str, label: str) -> dict:
    src = {"url": url, "title": "Azure Retail Prices API", "retrieved_at": today,
           "excerpt": f"{label}, Linux, retailPrice {value} USD / 1 Hour"}
    if value is None:
        return {"value": None, "unit": "USD/h", "method": "vendor_spec", "status": "candidate",
                "sources": [src], "note": f"API không trả giá {label} cho region này"}
    return {"value": value, "unit": "USD/h", "method": "vendor_spec", "status": "provisional", "sources": [src]}


def build_record(sku: str, region: str, items: list[dict], today: str) -> dict:
    meta = SKUS[sku]
    url = api_url(sku, region)
    ondemand, spot = pick_prices(items)
    return {
        "id": f"azure-{sku.lower().replace('_', '-')}-{region}",
        "provider": "azure",
        "instance": sku,
        "region": region,
        "hardware_id": meta["hardware_id"],
        "status": "provisional" if ondemand is not None else "candidate",
        "fields": {
            "gpu_count": {"value": meta["gpu_count"], "method": "vendor_spec", "status": "provisional",
                          "sources": [{**meta["source"], "retrieved_at": today}], "note": meta["note"]},
            "usd_per_hour": price_field(ondemand, url, today, "on-demand"),
            "usd_per_hour_spot": price_field(spot, url, today, "Spot"),
        },
        "notes": ["Giá bán lẻ công khai, chưa trừ giảm giá cam kết; Spot có thể bị thu hồi bất cứ lúc nào."],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", nargs="+", default=["eastus"])
    args = ap.parse_args()
    today = date.today().isoformat()
    out = DATA / "prices"
    out.mkdir(exist_ok=True)
    for sku in SKUS:
        for region in args.region:
            with urllib.request.urlopen(api_url(sku, region), timeout=60) as resp:
                items = json.load(resp)["Items"]
            rec = build_record(sku, region, items, today)
            path = out / f"{rec['id']}.json"
            path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(path.relative_to(DATA.parent))


if __name__ == "__main__":
    main()
