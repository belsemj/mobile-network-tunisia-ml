"""
download_data.py  -- cross-platform (Windows / Mac / Linux), no bash needed.
Run from the project root:   python code/download_data.py
Downloads the real data into ./data/. Optional files that fail are just skipped.
"""
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
os.makedirs(DATA, exist_ok=True)

# ---- EDIT HERE if the latest Ookla quarter is not 2026 Q3 ----
# Quarter start dates: Q1=01-01  Q2=04-01  Q3=07-01  Q4=10-01
# Check the latest at: https://github.com/teamookla/ookla-open-data
OOKLA_YEAR, OOKLA_Q, OOKLA_DATE = 2026, 3, "2026-07-01"

OOKLA_URL = (f"https://ookla-open-data.s3.amazonaws.com/parquet/performance/"
             f"type=mobile/year={OOKLA_YEAR}/quarter={OOKLA_Q}/"
             f"{OOKLA_DATE}_performance_mobile_tiles.parquet")

FILES = [
    # (url, local filename, required?)
    (OOKLA_URL, f"ookla_mobile_{OOKLA_YEAR}Q{OOKLA_Q}.parquet", True),
    ("https://github.com/wmgeolab/geoBoundaries/raw/main/releaseData/gbOpen/TUN/ADM1/geoBoundaries-TUN-ADM1.geojson",
     "geoBoundaries-TUN-ADM1.geojson", True),
    ("https://github.com/wmgeolab/geoBoundaries/raw/main/releaseData/gbOpen/TUN/ADM2/geoBoundaries-TUN-ADM2.geojson",
     "geoBoundaries-TUN-ADM2.geojson", False),
    ("https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/TUN/tun_ppp_2020.tif",
     "tun_worldpop_2020.tif", False),
]


def _progress(block_num, block_size, total):
    if total > 0:
        pct = min(100, block_num * block_size * 100 // total)
        sys.stdout.write(f"\r   {pct:3d}%")
        sys.stdout.flush()


def fetch(url, fname, required):
    dest = os.path.join(DATA, fname)
    print(f"-> {fname}")
    try:
        urllib.request.urlretrieve(url, dest, _progress)
        print(f"\r   OK  ({os.path.getsize(dest)/1e6:.1f} MB)")
    except Exception as e:
        print(f"\r   FAILED: {e}")
        if required:
            print("      ^ this file is REQUIRED. Check the URL / your connection.")
        else:
            print("      (optional - the pipeline still runs without it)")


if __name__ == "__main__":
    print(f"Ookla quarter: {OOKLA_YEAR} Q{OOKLA_Q} ({OOKLA_DATE})")
    print("NOTE: the Ookla mobile file is the GLOBAL file (can be a few hundred MB);")
    print("pipeline.py clips it to Tunisia automatically.\n")
    for url, fname, required in FILES:
        fetch(url, fname, required)
    print("\nDONE. Files are in ./data")
    print("OpenCellID (towers) is optional and needs a free token -> see README section 3/4.")
