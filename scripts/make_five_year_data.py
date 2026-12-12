"""Create the frozen five-year workbook once. Refuses to overwrite an existing file."""
from svf.fiveyear import DATA_PATH, write_frozen

if __name__ == "__main__":
    print("written", DATA_PATH, "sha256", write_frozen())
