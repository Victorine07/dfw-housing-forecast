# importing the FRED datasets and resampling them to calendar quarters
import urllib.request

import pandas as pd

from .config import base, files, fred_url, start_date


def download_data(base=base, files=files):
    "downloads the FRED csv files into data/ (skips the ones already there)"
    base.mkdir(parents=True, exist_ok=True)
    for file in files:
        path = base.joinpath(file)
        if not path.exists():
            urllib.request.urlretrieve(fred_url.format(path.stem), path)


def load_data(base=base):
    "returns the monthly permits and the weekly mortgage rates"
    download_data(base)
    # FRED writes missing values as "."
    permits = pd.read_csv(base.joinpath(files[0]), index_col="observation_date",
                          parse_dates=["observation_date"], na_values=".")
    mortgages = pd.read_csv(base.joinpath(files[2]), index_col="observation_date",
                            parse_dates=["observation_date"], na_values=".")
    return permits.dropna(), mortgages.dropna()


def to_quarterly(permits, mortgages, start=start_date):
    "resampling the data to calendar quarters: sum on the permits, mean on the mortgage rates"
    mortgages_quarters = mortgages.resample("QE").mean()

    # filtering quarters with less than 3 months (e.g. a single oct-2026 month),
    # otherwise the last quarter would look like a sudden drop
    count = permits["DALL148BP1FH"].resample("QE").count()
    permits_quarters = permits.resample("QE").sum()[count == 3]

    # removing data before jan 1st 2000
    permits_quarters = permits_quarters[start:]
    mortgages_quarters = mortgages_quarters[start:]

    # join on observation date
    quarterly = permits_quarters.join(mortgages_quarters, how="inner")
    quarterly = quarterly.rename(columns={"DALL148BP1FH": "permits", "MORTGAGE30US": "mortgages"})
    return quarterly


def load_quarterly(base=base):
    "loads the raw files and returns the quarterly table (permits, mortgages)"
    permits, mortgages = load_data(base)
    return to_quarterly(permits, mortgages)
