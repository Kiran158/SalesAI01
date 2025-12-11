import json     #to write or read a json text from LLM
import logging  #logging the error and debugging info
from typing import Any, Dict, List, Optional
from openai import OpenAI
from pydantic import BaseModel

from app.config import settings
from app.services.ml_service import predict_revenue
from app.services.weaviate_service import semantic_search


logger = logging.getLogger(__name__)
client =  OpenAI(api_key = settings.OPENAI_API_KEY)

#Agent planner(LLM)
#tells gpt by reading the user question think about what tools need to be used and generate
#A json plan and no english explanation and a planner become a brain choosing between semantic_search and predict_revenue
PLANNER_PROMPT = """
You are  plannning assitnace for a sales ai system.
User query:{user_query}

you have two tools:
1.predict_revenue(payload)
Required fileds:
    -units sold
    -discount_percent
    -product name
Optional fields:
    -region
    -product category
    -customer_segment
    -sales_channel
    -sales_rep

2.semantic_search(query, top_k)
your job:
    -understand the question
    -decide which tools to call and in what order
    -produce only JSON of this format:
        {
            "plan": [
                { "tool": "semantic_search", "args": {...} },
                { "tool": "predict_revenue", "args": {...} }
            ],
            "explain": "short explanation"
        }
rules:
    -no extra text outside JSON
    -if question is retrival-based, call semantic search
    -if question as prediction, call predict_revenue
    -if question needs both, semantic_search first then predict_revenue
"""

#use it to send prompt plus to use question to gpt,
#function accepts user question it calls gpt by taking input with two message
#system instruction and user with actual question
def plan_with_llm(user_query:str):
    prompt = PLANNER_PROMPT.format(user_query=user_query)

    try:
        #max_output tokens - like limits  final json to 500 tokens

        response = client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {
                    "role":"system",
                    "content":"your planner agent.produce only valid JSON matching schema"
                    #system message, instructs the model how to behave
                },
                {
                    "role":"user",
                    "content":user_query
                    #user message, the actual question we want the planner to interpret
                }
            ],
            test_format = {
                "format":"json",
                "json schema":PLANNER_PROMPT
                #Attempt to tell the SDK to give JSON shaped output
                #we pass the planned prompt as schema text
            },
            max_output_tokens=500,
            temperature=0.0
        )

    #If api call fails log it and return a structured error
    except Exception as e:
        logger.debug("json_schema response_format failed, trying text.format: %s", e)
        #Fallback:try another form of calling the responses API
        response = client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {
                    "role":"system",
                    "content":"your planner agent.produce only valid JSON matching schema"
                },
                {
                    "role":"user",
                    "content":user_query
                }
            ],
            test_format = {
                "format":"json",
                "json schema":PLANNER_PROMPT
            },
            max_output_tokens=500,
            temperature=0.0
        )


    #now robustly extract JSON from the model response
    #First try
    #Many SDK's provide response.output_text in the form of string
    #try response.output_text
    try:
        if getattr(response, "output_text", None):
            return json.loads(response.output_text)
    except Exception:
        pass
    
    try:
        #out_list = some SDK put structured pieces under response.output
        #handle both attributes and key actions
        out_list = getattr(response,"output",None) or response.output

        for item in out_list:
            #if item is a dictionary like a block it may contain a content             
            if isinstance(item, dict):
                if "content" in item:
                    #Blocks can be dictionary or string
                    for block in item["content"]:
                        if isinstance(block, dict):
                            #if the block contains dictionary return directly as it is structured output
                            if "json_schema" in block:
                                return block["json_schema"]
                            #if the block contains text try to parse text has JSON
                            if "text" in block:
                                try:
                                    parsed = json.load(block["text"])
                                    return parsed
                                except Exception:
                                    pass
                        elif isinstance(block, str):
                            try: 
                                return json.loads(block)
                            except Exception:
                                pass
            else:
                #item might not be a dictionary it could be an object 
                text = getattr(item, "text", None) or getattr(item, "content", None)
                #if it is a object format parse into a JSON
                if isinstance(text, str):
                    try:
                        return json.loads(text)
                    except Exception:
                        pass
    #if any unexpected error happens response.output log it before the debugging
    except Exception as e:
        logger.exception("Failed to pass response.output: %s", e)

    return {"Error":"couldn't parse structured response", "raw":response}


def tool_predict_revenue(args:Dict[str, Any])->Dict[str, Any]:
    #validate args to call a predict_revenue and return a structured result
    #required field for prediction
    required=["units_sold", "discount_percent", "product_name"]

    #make sure all required fields exist
    for r in required:
        if r not in args:
            return {"ok":False, "error":f"missing required field {r}"}
        
    #build payload for ML model
    payload = {
        "units_sold": args["units_sold"],
        "discount_percent": args["discount_percent"],
        "product_name": args["product_name"],
        "region": args.get("region", "NA"),
        "product_category": args.get("product_category", "Unknown"),
        "customer_segment": args.get("customer_segment", "NA"),
        "sales_channel": args.get("sales_channel", "NA"),
        "sales_rep": args.get("sales_rep", "AutoAgent"),
    }
 
    try:
        predicted = predict_revenue(payload=payload)
        return{"ok":True, "predicted_revenue":float(predicted), "payload":payload}
    except Exception as e:
        logger.exception("predict_revenue failed", e)
        return{"ok":False, "error":str(e)}

