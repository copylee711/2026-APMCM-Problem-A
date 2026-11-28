"""Probe available datasets over Hengzhou on Microsoft Planetary Computer (no login required)."""
import pystac_client, planetary_computer as pc
BBOX = [108.7, 22.1, 109.9, 23.2]
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
for coll, dt, q in [
    ("jrc-gsw", None, None),
    ("sentinel-1-rtc", "2026-06-20/2026-07-20", None),
    ("sentinel-1-grd", "2026-06-20/2026-07-20", None),
    ("sentinel-2-l2a", "2026-03-01/2026-07-20", {"eo:cloud_cover": {"lt": 30}}),
    ("cop-dem-glo-30", None, None),
]:
    try:
        items = list(cat.search(collections=[coll], bbox=BBOX, datetime=dt, query=q, max_items=60).items())
        print(f"== {coll}: {len(items)}")
        for it in items[:40]:
            p = it.properties
            print("  ", it.id, str(p.get("datetime"))[:10], p.get("eo:cloud_cover", ""), p.get("sat:orbit_state", ""), p.get("sat:relative_orbit", ""), list(it.assets)[:6])
    except Exception as e:
        print("!!", coll, e)
