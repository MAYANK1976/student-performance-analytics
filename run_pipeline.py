"""Run the complete pipeline end to end.

    python run_pipeline.py              # generate synthetic data, then run everything
    python run_pipeline.py --use-existing-raw   # keep your own data/raw/student_performance_raw.csv
"""
import argparse
import time

import pandas as pd

from src import classification, clean, clustering, eda, export, generate_data, regression
from src.config import CLEAN_FILE, RAW_FILE


def main(use_existing_raw: bool = False) -> pd.DataFrame:
    t0 = time.time()
    print("=" * 70, "\nStudent Performance Analysis & Prediction - pipeline\n" + "=" * 70)

    if use_existing_raw and RAW_FILE.exists():
        print(f"[generate] skipped - using existing {RAW_FILE.name}")
    else:
        generate_data.main()

    clean.main()
    df = pd.read_csv(CLEAN_FILE)
    eda.run(df)
    df = clustering.run(df)
    df = regression.run(df)
    df = classification.run(df)
    export.run(df)

    print(f"\nDone in {time.time() - t0:.1f}s. Load outputs/powerbi/*.csv into Power BI, "
          "or run:  streamlit run app/streamlit_app.py")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--use-existing-raw", action="store_true",
                    help="do not regenerate data/raw/student_performance_raw.csv")
    main(ap.parse_args().use_existing_raw)
