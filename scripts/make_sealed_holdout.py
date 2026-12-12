"""Create the sealed holdout workbook (different seed) once. Run it only after the code is committed."""
from svf.fiveyear import build_five_year_data, write_frozen
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "data" / "sealed_holdout.xlsx"
SEED = 777

if __name__ == "__main__":
    print("written", PATH, "sha256", write_frozen(PATH, build_five_year_data(seed=SEED)))
