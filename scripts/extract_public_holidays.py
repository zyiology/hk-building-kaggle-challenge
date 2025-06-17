"""
Script to extract Hong Kong public holiday calendar from data/en.json, and produce a CSV with:
  - date (YYYY-MM-DD)
  - is_public_holiday (0 or 1)
  - days_until_next_holiday (int days until next holiday, 0 on holiday)

Usage:
  python scripts/extract_public_holidays.py
"""

import json
from datetime import datetime, timedelta
import pandas as pd
import os


def load_en_json(path):
    """Load and clean the en.json file (strip comment lines)."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    # Remove lines starting with //
    cleaned = "\n".join(
        line for line in text.splitlines() if not line.strip().startswith("//")
    )
    return json.loads(cleaned)


def extract_holiday_dates(data):
    """Extract a set of holiday dates (as date objects) from the parsed JSON."""
    events = data.get("vcalendar", [])[0].get("vevent", [])
    holidays = set()
    for ev in events:
        # dtstart and dtend are ["YYYYMMDD", {"value": "DATE"}]
        start_str = ev["dtstart"][0]
        end_str = ev["dtend"][0]
        start = datetime.strptime(start_str, "%Y%m%d").date()
        end = datetime.strptime(end_str, "%Y%m%d").date()
        # dtend is exclusive; iterate from start to end-1
        current = start
        while current < end:
            holidays.add(current)
            current += timedelta(days=1)
    return holidays


def build_holiday_calendar(holidays, start_date=None, end_date=None):
    """Create a DataFrame over a daily range, annotating holidays and days until next."""
    if not holidays:
        raise ValueError("No holidays found in JSON data.")
    if start_date is None:
        start_date = min(holidays)
    if end_date is None:
        end_date = max(holidays)
    all_dates = pd.date_range(start=start_date, end=end_date, freq="D").date
    df = pd.DataFrame({"date": all_dates})
    df["is_public_holiday"] = df["date"].isin(holidays).astype(int)
    # Pre-sort the holiday list for efficient lookup
    sorted_holidays = sorted(holidays)

    def days_to_next(d):
        # Find the first holiday >= d
        for h in sorted_holidays:
            if h >= d:
                return (h - d).days
        return None  # or a large sentinel

    df["days_until_next_holiday"] = df["date"].apply(days_to_next)
    return df


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json_path = os.path.join(root, "data", "en.json")
    out_path = os.path.join(root, "data", "public_holidays_calendar.csv")
    data = load_en_json(json_path)
    holidays = extract_holiday_dates(data)
    df = build_holiday_calendar(holidays)
    df.to_csv(out_path, index=False)
    print(f"Public holiday calendar written to {out_path}")


if __name__ == "__main__":
    main()
