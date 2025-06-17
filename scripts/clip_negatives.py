import pandas as pd


def fix_negative_predictions(input_file, output_file=None):
    """
    Read CSV file and replace negative predicted_load values with 0.

    Args:
        input_file (str): Path to input CSV file
        output_file (str): Path to output CSV file (if None, overwrites input)
    """
    # Read the CSV file
    df = pd.read_csv(input_file)

    # Check for negative values before fixing
    negative_count = (df["predicted_load"] < 0).sum()
    print(f"Found {negative_count} negative predicted_load values")

    # Replace negative values with 0
    df["predicted_load"] = df["predicted_load"].clip(lower=0)

    # Save the corrected file
    output_path = output_file if output_file else input_file
    df.to_csv(output_path, index=False)

    print(f"Fixed predictions saved to: {output_path}")
    print(f"Replaced {negative_count} negative values with 0")


# Usage
if __name__ == "__main__":
    # Option 1: Overwrite the original file
    # fix_negative_predictions("test.csv", )

    # Option 2: Save to a new file
    fix_negative_predictions("test.csv", "test_fixed.csv")
