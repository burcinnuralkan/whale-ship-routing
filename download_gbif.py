"""Download blue whale occurrences from GBIF and merge them with the OBIS file.

Outputs
  data/gbif_blue_whale.csv     raw GBIF records in the study box   (lat,lon,year,month)
  data/blue_whale_merged.csv   OBIS + GBIF, duplicates removed       (lat,lon,year,month)
Duplicates: OBIS and GBIF share many datasets, so records with the same position
(rounded to 0.01 deg) and the same year/month are kept once.
"""
import csv
import math
import os

import requests

URL = "https://api.gbif.org/v1/occurrence/search"
WKT = "POLYGON((79.4 5.0,82.4 5.0,82.4 7.2,79.4 7.2,79.4 5.0))"
params = {"scientificName": "Balaenoptera musculus", "geometry": WKT, "hasCoordinate": "true",
          "hasGeospatialIssue": "false", "limit": 300}


def val(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else x


os.makedirs("data", exist_ok=True)
rows, offset = [], 0
while True:
    params["offset"] = offset
    r = requests.get(URL, params=params, timeout=60); r.raise_for_status()
    js = r.json()
    for x in js["results"]:
        rows.append((x["decimalLatitude"], x["decimalLongitude"], val(x.get("year")), val(x.get("month"))))
    offset += len(js["results"])
    if js.get("endOfRecords", True) or not js["results"]:
        break
print("GBIF records:", len(rows))
with open("data/gbif_blue_whale.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["lat", "lon", "year", "month"]); w.writerows(rows)


def key(lat, lon, year, month):
    def n(v):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return -1
    return round(float(lat), 2), round(float(lon), 2), n(year), n(month)


merged = {}
for path in ["data/obis_blue_whale.csv", "data/gbif_blue_whale.csv"]:
    with open(path) as f:
        for r in csv.DictReader(f):
            merged.setdefault(key(r["lat"], r["lon"], r["year"], r["month"]),
                              (r["lat"], r["lon"], r["year"], r["month"]))
with open("data/blue_whale_merged.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["lat", "lon", "year", "month"]); w.writerows(merged.values())
print("merged (deduplicated):", len(merged))
