"""Download blue whale occurrences from the OBIS API into data/obis_blue_whale.csv (lat,lon,year,month)."""
import csv
import os

import requests

URL = "https://api.obis.org/v3/occurrence"
# bounding box matching whale_routing.py  (lon_min lat_min, ...)
WKT = "POLYGON((79.4 5.0, 82.4 5.0, 82.4 7.2, 79.4 7.2, 79.4 5.0))"
params = {"scientificname": "Balaenoptera musculus", "geometry": WKT, "size": 5000,
          "fields": "id,decimalLatitude,decimalLongitude,date_year,month"}

os.makedirs("data", exist_ok=True)
rows, after = [], None
while True:
    if after:
        params["after"] = after
    r = requests.get(URL, params=params, timeout=60); r.raise_for_status()
    res = r.json().get("results", [])
    if not res:
        break
    rows += res; after = res[-1]["id"]
    print(len(rows), "records")
with open("data/obis_blue_whale.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["lat", "lon", "year", "month"])
    for x in rows:
        w.writerow([x.get("decimalLatitude"), x.get("decimalLongitude"), x.get("date_year", ""), x.get("month", "")])
print("saved", len(rows), "records to data/obis_blue_whale.csv")
