from pathlib import Path
import pandas as pd

def load_sales_data(file_path:str) -> pd.DataFrame:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Sales file not found at {path}")

    df = pd.read_excel(path)
    expected_columns = [
        "order_id",
        "order_date",
        "region",
        "product_category",
        "product_name",
        "customer_segment",
        "sales_channel",
        "sales_rep",
        "units_sold",
        "unit_price_inr",
        "discount_percent",
        "revenue_inr",
        "deal_notes",
    ]

    missing = [c for c in expected_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in provided excel {missing}")

    ## Convert types
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce").fillna(0).astype(int)
    df["unit_price_inr"] = pd.to_numeric(df["unit_price_inr"], errors="coerce")
    df["discount_percent"] = pd.to_numeric(df["discount_percent"], errors="coerce")
    df["revenue_inr"] = pd.to_numeric(df["revenue_inr"], errors="coerce")

    ## Drop rows that somehow have no revenue and units
    df = df.dropna(subset = ["revenue_inr", "units_sold"])

    ## For safety fill NA text fields with empty strings
    text_cols = [
        "region",
        "product_category",
        "product_name",
        "customer_segment",
        "sales_channel",
        "sales_rep",
        "deal_notes",
    ]
    for col in text_cols:
        df[col] = df[col].fillna("")

    return df
 