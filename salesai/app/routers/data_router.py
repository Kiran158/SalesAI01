from fastapi import APIRouter, HTTPException
from app.services.weaviate_service import index_sales_deals
from app.services.data_service import load_sales_data

router = APIRouter(
    prefix="/data",
    tags=["data and indexing"]
)


##Load sample data excel file and index it into weaviate
##Insert all rows as vectors
@router.post("/index-sample")
def index_sample_data():
    try:
        df = load_sales_data("data/sales_ai_large_sample.xlsx")

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"failed to load excel {e}")
    
    try:
        count = index_sales_deals(df)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")
    
    return{
        "status" : "ok",
        "rows_in_dataframe" : len(df),
        "rows_indexed_into_weaviate" : count
    }

