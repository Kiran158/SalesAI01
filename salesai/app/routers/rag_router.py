from fastapi import APIRouter, HTTPException
from typing import List, Optional
from datetime import datetime

from app.services.weaviate_service import semantic_search
from app.models.schemas import (
    Analytics_Deal,
    RAG_Analytics_Request,
    RAG_Analytics_Response,
    )

from app.services.data_service import load_sales_data

router = APIRouter(prefix = "/rag", tags = ["Retrieval Augemented Generation and Analytics"])

def _parse_date_safe(date_str:Optional[str]) -> Optional[datetime]:
    if not date_str:
        return None
    try:
        return datetime.fromisoformat(date_str)
    except Exception as e:
        return None

## RAG style analytics over historical deals
## current supported intent (max_revenue_deal)
## which is to find the deal with max rev among retrieved candidate optionally on product name and date range filters
@router.post("/analytics", response_model=RAG_Analytics_Response)
def rag_analytics(payload: RAG_Analytics_Request):
    """
    TRUE analytics over historical deals (no semantic subset):
 
    For intent = 'max_revenue_deal', we:
    - Load the full Excel dataset
    - Apply filters (product_name, date range)
    - Find the row with maximum revenue_inr
    - Return that as the best_deal
    """
    if payload.intent != "max_revenue_deal":
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported intent: {payload.intent}. Only 'max_revenue_deal' is implemented.",
        )
 
    # 1) Load full dataset from Excel
    try:
        df = load_sales_data("data/sales_ai_large_sample.xlsx")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load data: {e}")
 
    # 2) Apply filters from payload.filters
    f = payload.filters
 
    if f:
        # product_name filter – contains match (e.g. "Laptop" matches "Laptop")
        if f.product_name:
            df = df[df["product_name"].str.contains(f.product_name, case=False, na=False)]
 
        # date range filter
        if f.start_date:
            df = df[df["order_date"].dt.date >= f.start_date]
        if f.end_date:
            df = df[df["order_date"].dt.date <= f.end_date]
 
    # If nothing left after filtering
    if df.empty:
        return RAG_Analytics_Response(
            question=payload.question,
            intent=payload.intent,
            answer_text="No deals matched the filters for this query.",
            metric_value=None,
            best_deal=None,
            candidates_considered=0,
        )
 
    # 3) Find row with maximum revenue_inr
    try:
        max_idx = df["revenue_inr"].idxmax()
        best_row = df.loc[max_idx]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to compute max revenue: {e}")
 
    # 4) Build AnalyticsDeal from the row
    best_deal = Analytics_Deal(
        order_id=str(best_row.get("order_id")),
        product_name=str(best_row.get("product_name")),
        region=str(best_row.get("region")),
        customer_segment=str(best_row.get("customer_segment")),
        revenue_inr=float(best_row.get("revenue_inr")),
        deal_notes=str(best_row.get("deal_notes")),
        order_date=best_row.get("order_date").strftime("%Y-%m-%d")
        if best_row.get("order_date") is not None
        else None,
        distance=None,  # not meaningful here, no vector search
    )
 
    # 5) Build a human-friendly answer_text
    answer_text = (
        f"The highest deal in the filtered data is ₹{best_deal.revenue_inr:,.2f} "
        f"for product {best_deal.product_name} (Order ID: {best_deal.order_id}, "
        f"Region: {best_deal.region}, Segment: {best_deal.customer_segment})."
    )
 
    return RAG_Analytics_Response(
        question=payload.question,
        intent=payload.intent,
        answer_text=answer_text,
        metric_value=best_deal.revenue_inr,
        best_deal=best_deal,
        candidates_considered=len(df),
    )
 