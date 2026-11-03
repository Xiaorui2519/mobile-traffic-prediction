"""Read regional telecom records and aggregate activity over time."""

from pathlib import Path

import pandas as pd


def load_region_records(file_path, region_id):
    """Read a daily file and return records for one region."""

    columns = [
        "square_id", "timestamp_ms", "country_code",
        "sms_in", "sms_out", "call_in", "call_out", "internet",
    ]

    selected_parts = []

    reader = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=columns,
        usecols=[
            "square_id", "timestamp_ms", "country_code", "internet"
        ],
        chunksize=100_000,
    )

    for chunk in reader:
        selected = chunk.loc[
            chunk["square_id"] == region_id
        ].copy()

        if not selected.empty:
            selected_parts.append(selected)

    if not selected_parts:
        raise ValueError(
            f"No records found for region {region_id} in {file_path.name}"
        )

    records = pd.concat(selected_parts, ignore_index=True)

    duplicate_count = records.duplicated(
        subset=["square_id", "timestamp_ms", "country_code"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Duplicate keys found in {file_path.name}: {duplicate_count}"
        )

    records["time_milan"] = pd.to_datetime(
        records["timestamp_ms"],
        unit="ms",
        utc=True,
    ).dt.tz_convert("Europe/Rome")

    records = records.sort_values(
        ["timestamp_ms", "country_code"]
    ).reset_index(drop=True)

    return records

def aggregate_daily_activity(records, date):
    """Aggregate one region's activity into ten-minute intervals."""

    # Sum recorded activity across country codes.
    activity = (
        records.groupby("time_milan")["internet"]
        .sum(min_count=1)
        .sort_index()
    )

    # Build the expected timestamps for the local calendar day.
    day_start = pd.Timestamp(date, tz="Europe/Rome")
    day_end = day_start + pd.DateOffset(days=1)

    expected_times = pd.date_range(
        start=day_start,
        end=day_end,
        freq="10min",
        inclusive="left",
    )

    missing_times = expected_times.difference(activity.index)
    unexpected_times = activity.index.difference(expected_times)

    # Stop if records contain times outside the expected schedule.
    if len(unexpected_times) > 0:
        raise ValueError(
            f"Unexpected timestamps found for {date}: "
            f"{len(unexpected_times)}"
        )

    # Keep missing intervals as missing values.
    activity = activity.reindex(expected_times)
    activity.index.name = "time_milan"
    activity.name = "internet_activity"

    result = activity.reset_index()

    print("Date:", date)
    print("Missing timestamps:", len(missing_times))
    print("Missing activity values:", result["internet_activity"].isna().sum())
    print("Rows after aggregation:", len(result))

    return result

def aggregate_hourly_activity(activity_table):
    """Sum six ten-minute activity values into each hourly interval."""
    table = activity_table.sort_values("time_milan").copy()

    if table["time_milan"].duplicated().any():
        raise ValueError("Duplicate ten-minute timestamps found.")

    time_steps = table["time_milan"].diff().dropna()

    if not time_steps.eq(pd.Timedelta(minutes=10)).all():
        raise ValueError("Ten-minute timestamps must be continuous.")

    activity = table.set_index("time_milan")["internet_activity"]

    hourly_groups = activity.resample(
        "1h",
        closed="left",
        label="right",
    )

    hourly = pd.DataFrame({
        "internet_activity": hourly_groups.sum(min_count=6),
        "valid_intervals": hourly_groups.count(),
    })

    hourly.index.name = "hour_end"
    hourly = hourly.reset_index()

    hourly["hour_start"] = (
        hourly["hour_end"] - pd.Timedelta(hours=1)
    )

    return hourly

def main():
    """Process one month of region 1 activity."""
    project_dir = Path(__file__).resolve().parent
    raw_dir = project_dir / "data" / "raw"
    processed_dir = project_dir / "data" / "processed"

    processed_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2013-11-01", "2013-11-30")

    # Check all input files before processing.
    for date in dates:
        date_text = date.strftime("%Y-%m-%d")
        file_path = raw_dir / f"sms-call-internet-mi-{date_text}.txt"

        if not file_path.is_file():
            raise FileNotFoundError(f"Missing input file: {file_path}")

    daily_tables = []
    quality_rows = []

    for date in dates:
        date_text = date.strftime("%Y-%m-%d")
        file_path = raw_dir / f"sms-call-internet-mi-{date_text}.txt"

        print(f"\nProcessing: {date_text}")

        records = load_region_records(
            file_path=file_path,
            region_id=1,
        )

        daily_activity = aggregate_daily_activity(
            records=records,
            date=date_text,
        )

        daily_tables.append(daily_activity)

        quality_rows.append({
            "date": date_text,
            "source_rows": len(records),
            "observed_timestamps": records["timestamp_ms"].nunique(),
            "output_rows": len(daily_activity),
            "missing_activity": int(
                daily_activity["internet_activity"].isna().sum()
            ),
        })

    activity_table = (
        pd.concat(daily_tables, ignore_index=True)
        .sort_values("time_milan")
        .reset_index(drop=True)
    )

    hourly_table = aggregate_hourly_activity(activity_table)
    quality_table = pd.DataFrame(quality_rows)

    # Save to new filenames, preserving the earlier experiment files.
    activity_table.to_csv(
        processed_dir / "region_1_2013-11_10min.csv",
        index=False,
    )

    hourly_table.to_csv(
        processed_dir / "region_1_2013-11_hourly.csv",
        index=False,
    )

    quality_table.to_csv(
        processed_dir / "region_1_2013-11_quality.csv",
        index=False,
    )

    print("\nPreprocessing completed.")
    print("Ten-minute rows:", len(activity_table))
    print("Hourly rows:", len(hourly_table))
    print(
        "Incomplete hours:",
        (hourly_table["valid_intervals"] != 6).sum(),
    )
    print("Output directory:", processed_dir)


if __name__ == "__main__":
    main()