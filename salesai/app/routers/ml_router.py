from fastapi import APIRouter, HTTPException
from app.services.data_service import load_sales_data
from app.services.ml_service import trained_model, predict_revenue
from app.services.weaviate_service import semantic_search
from app.models.schemas import (DealPredictionRequest, DealPredictResponse, SemanticSearchResults)
 
router = APIRouter(prefix="/ml",tags=["ml and prediction"])
 
@router.post("/train-sample")
def train_on_sampleData():
    #train the ml model on the sample excel file located in data folder
    #numerical features are already in numerics units_sold, discount_percent
    #categorical features are in english, we converted them using onehotencoder into 0's and 1's
    #all the features are in numerics where machine understands to build the context
    #steps:
    #   1.load data
    #   2.train on regression model
    #   3.save the model
 
    try:
        df = load_sales_data("data/sales_ai_large_sample.xlsx")
    except Exception as e:
        raise HTTPException(status_code=400, detail= f"failed to load excel: {e}")
   
    try:
        metrics = trained_model(df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"indexing failed: {e}")
   
    return {
        "status" : "ok",
        "metrics" : metrics
    }
 
@router.post("/predict", response_model=DealPredictResponse)
def predict_deal_revenue(payload:DealPredictionRequest):
    #predict revenue for a new deal and optionally return similar deals as context
    #flow:
    #   1. use trained ml model to predict revenue inr
    #   2. if deals notes is provided run semantic search over deal_notes
    #   3. run semantic search over weavite using deal_notes
    #   return top_k context similar deals
   
    # converts pydantic model to plain dictionary
    payload_dict = payload.model_dump()  
 
    #predicting revenue using the ml model
    try:
        predicted=predict_revenue(payload_dict)
    except Exception as e:
        raise HTTPException(status_code=400, detail= str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail= f"prediction failed with the e")
   
    similar:list[SemanticSearchResults]=[]
 
    #if we have deal notes use them for semantic search
    if payload.deal_notes:
        try:
            hits = semantic_search(
                query = payload.deal_notes,
                top_k = payload.top_k_context
            )
            similar = [SemanticSearchResults(**hit) for hit in hits]
        except Exception as e:
            #dont block prediction if search fails
            similar = []
 
    return DealPredictResponse(
        predicted_revenue = predicted,
        similar_deals = similar
    )