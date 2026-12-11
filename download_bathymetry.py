"""Download ETOPO1 Bedrock bathymetry (stride 2 -> 2 arcmin ~ 3.7 km) for the Sri Lanka study box
from PacIOOS ERDDAP into data/bathymetry.csv."""
import os
import requests

URL = "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/etopo1_bedrock.csv?z[(5.0):2:(7.2)][(79.4):2:(82.4)]"
os.makedirs("data", exist_ok=True)
r = requests.get(URL, timeout=60)
r.raise_for_status()
lines = r.text.strip().splitlines()
# ERDDAP CSV has 2 header rows (column names, units); keep column names + data
with open("data/bathymetry.csv", "w") as f:
    f.write("lat,lon,elev_m\n")
    for line in lines[2:]:
        f.write(line + "\n")
print("saved", len(lines) - 2, "ETOPO1 bathymetry points to data/bathymetry.csv")
