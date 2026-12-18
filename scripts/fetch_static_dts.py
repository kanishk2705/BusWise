"""Download the official static GTFS (routes, stops, trips) for Delhi buses
from the Delhi Transport Stack, using the same API key as the live feed.

The exact file name of the static dataset is not documented in the approval
email, so this script first tries the dataset listing endpoints and then a
small set of likely category/file names. It prints only status codes, content
types, sizes and file listings (never the key). If a valid GTFS zip is found it
is saved to out/static_gtfs.zip.

Usage: OTD_API_KEY=... python scripts/fetch_static_dts.py [hint words...]
Hint words found in the web app's JavaScript (category or file names) are tried
first.
"""

import io
import json
import os
import sys
import zipfile

import requests

BASE = "https://dts-backend.transportstack.in/api/dataset/otd"
AGENCY = "delhi-buses"
key = os.environ["OTD_API_KEY"]
H = {"x-api-key": key}
os.makedirs("out", exist_ok=True)


def show(label, r):
    ct = r.headers.get("content-type", "")
    print(f"{r.status_code} {ct[:40]:40} {len(r.content):>10} B  {label}")
    if ("json" in ct or (r.status_code == 200 and "text" in ct)) and len(r.content) < 200_000:
        txt = r.text.replace(key, "***")
        print("   ", txt[:1500].replace("\n", " "))


def try_zip(label, r):
    if r.status_code != 200 or not r.content.startswith(b"PK"):
        return False
    try:
        z = zipfile.ZipFile(io.BytesIO(r.content))
    except zipfile.BadZipFile:
        return False
    names = z.namelist()
    print(f"    ZIP with {len(names)} files: {names}")
    if not any(n.endswith("stops.txt") for n in names):
        return False
    for n in names:
        if n.endswith(".txt"):
            with z.open(n) as fh:
                rows = sum(1 for _ in fh) - 1
            print(f"      {n}: {rows} rows")
    with open("out/static_gtfs.zip", "wb") as fh:
        fh.write(r.content)
    print(f"SAVED out/static_gtfs.zip from {label}")
    return True


s = requests.Session()

# 1. Listing endpoints (these may describe what files exist).
for path in ["", "/list", "/files", "/catalog", "/datasets", "/get-files", "/list-files"]:
    for params in ({"agency": AGENCY}, {"agency": AGENCY, "category": "static_gtfs"}):
        try:
            r = s.get(BASE + path, params=params, headers=H, timeout=60)
            show(f"GET {path or '/'} {params}", r)
        except requests.RequestException as exc:
            print(f"ERR {type(exc).__name__} {path}")

# 2. Candidate static files.
hints = [h for h in sys.argv[1:] if h]
cats = list(dict.fromkeys([h for h in hints if "static" in h.lower()] +
                          ["static_gtfs", "static", "gtfs_static", "static-gtfs", "gtfs", "static_data", "otd_static"]))
files = list(dict.fromkeys([h for h in hints if h.lower().endswith(".zip")] +
                           ["GTFS.zip", "gtfs.zip", "static.zip", "google_transit.zip",
                            "GTFS_Static.zip", "gtfs_static.zip", "static_gtfs.zip", "delhi-buses.zip"]))
found = False
for c in cats:
    for f in files:
        try:
            r = s.get(BASE + "/get-file", params={"agency": AGENCY, "category": c, "filename": f},
                      headers=H, timeout=120)
        except requests.RequestException as exc:
            print(f"ERR {type(exc).__name__} {c}/{f}")
            continue
        show(f"get-file category={c} filename={f}", r)
        if try_zip(f"{c}/{f}", r):
            found = True
            break
    if found:
        break

# 3. If no zip, try the individual text files.
if not found:
    for c in cats:
        got = {}
        for f in ["stops.txt", "routes.txt", "trips.txt", "stop_times.txt", "stops", "routes",
                  "stops.zip", "routes.zip", "stops.csv", "Stops.txt", "GTFS/stops.txt"]:
            r = s.get(BASE + "/get-file", params={"agency": AGENCY, "category": c, "filename": f},
                      headers=H, timeout=120)
            show(f"get-file category={c} filename={f}", r)
            if r.status_code == 200 and r.content[:200].count(b",") >= 2:
                got[f.split("/")[-1].lower().replace(".csv", ".txt") if "." in f else f + ".txt"] = r.content
            elif r.status_code == 200 and r.content.startswith(b"PK"):
                z = zipfile.ZipFile(io.BytesIO(r.content))
                for n in z.namelist():
                    got[n.split("/")[-1]] = z.read(n)
                print("    zip members:", z.namelist())
        if "stops.txt" in got:
            with zipfile.ZipFile("out/static_gtfs.zip", "w", zipfile.ZIP_DEFLATED) as z:
                for f, b in got.items():
                    z.writestr(f, b)
            print(f"SAVED out/static_gtfs.zip from separate files in category={c}: {sorted(got)}")
            found = True
            break

print(json.dumps({"found": found}))
sys.exit(0 if found else 1)
