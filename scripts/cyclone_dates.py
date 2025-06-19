import pandas as pd


def main():
    # 1) build the full hourly range
    rng = pd.date_range(start="2024-01-01 00:00", end="2025-01-30 23:00", freq="H")

    # 2) initialize DataFrame
    df = pd.DataFrame({"datetime": rng})
    df["is_cyclone"] = 0

    # 3) define your cyclone intervals (as strings)
    cyclone_periods = [
        ("2024-09-05 18:20", "2024-09-06 12:40"),
        ("2024-11-13 23:20", "2024-11-14 10:20"),
    ]

    # 4) for each interval, round both start and end up to the next hour,
    #    then mark all hours >= start_rounded and < end_rounded as cyclone
    for start_str, end_str in cyclone_periods:
        start = pd.to_datetime(start_str)
        end = pd.to_datetime(end_str)

        start_rounded = start.ceil("h")
        end_rounded = end.ceil("h")

        mask = (df["datetime"] >= start_rounded) & (df["datetime"] <= end_rounded)
        df.loc[mask, "is_cyclone"] = 1

    # 5) write out
    df.to_csv("data/cyclone_data.csv", index=False)
    print("Written  cyclones to cyclone_data.csv")


if __name__ == "__main__":
    main()
