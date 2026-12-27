"""Export audited runs to one local dashboard. No server, polling, or simulation."""
import argparse
import json
from pathlib import Path

from emergent_money.dashboard import ArtifactDashboardController


def snapshot(folder):
    controller = ArtifactDashboardController(folder)
    try:
        status = controller.get_status_payload()
        status.pop("artifact_dir", None)
        liquidity = controller.get_liquidity_payload()
        if (status["last_error"] or not liquidity["windows"]
                or len(liquidity["goods"]) != status["config"]["goods"]
                or liquidity["cycle"] != status["cycle"]):
            raise ValueError(f"{folder}: missing audit or stale goods")
        history = controller.get_history_payload()
        # The four plots only need these series, not the complete simulation log.
        fields = ("cycle", "utility_proxy_total", "production_total", "living_standard_median",
                  "living_standard_mean", "fixed_basket_living_standard_median",
                  "living_standard_p10", "living_standard_p90", "accepted_trade_volume",
                  "inventory_trade_volume", "rare_goods_monetary_share",
                  "value_weighted_rare_goods_monetary_share", "rare_goods_exchange_media_share",
                  "monetary_concentration")
        data = dict(status=status, liquidity=liquidity, market=controller.get_market_payload(),
                    history=[{k: row[k] for k in fields} for row in history],
                    goods=controller.get_goods_payload(limit=12, sort_by="exchange_media_score"),
                    phenomena=controller.get_phenomena_payload(),
                    recentTrends=controller.get_recent_trends_payload(),
                    roleGoods=controller.get_role_mix_payload(limit=12),
                    inequality=controller.get_inequality_payload(), progress={})
        if status["cycle"] != controller.get_status_payload()["cycle"]:
            raise ValueError(f"{folder}: run changed while exporting")
        return data
    finally:
        controller.close()


def render(runs):
    page = (Path(__file__).resolve().parents[1]/"src"/"emergent_money"/"dashboard_page.html")
    template = page.read_text(encoding="utf-8")
    marker = "<!-- dashboard archive -->"
    if not runs or template.count(marker) != 1:
        raise ValueError("Missing data or archive slot")
    data = json.dumps(runs, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return template.replace(marker, f'<script type="application/json" id="dashboardArchive">{data}</script>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.write_text(render([snapshot(path) for path in args.folders]), encoding="utf-8")
