"""Run the walk-forward test on the frozen workbook (read-only) and write results.

Outputs reports/walkforward_results.xlsx and appends to var/prediction_log.sqlite.
Re-running recomputes the same predictions; if any stored prediction would change, it stops.
"""
from pathlib import Path

from svf import walkforward as W
from svf.fiveyear import DATA_PATH, data_hash, load_frozen
from svf.predlog import PredictionLog

if __name__ == "__main__":
    data = load_frozen(DATA_PATH)  # raises if the frozen file was altered
    res = W.run(data)
    out = Path(__file__).resolve().parents[1] / "reports" / "walkforward_results.xlsx"
    W.write_results(res, out, data_hash(data))
    log = PredictionLog()
    print(W.to_prediction_log(res, log), "->", out)
    log.close()
    print(res["summary"].to_string(index=False))
