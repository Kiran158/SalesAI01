#This particular ml service for training and supervise regression model to predict revenue_inr
#uses pandas for dataframe, scikit learn for pipeline cilumn transformer, regressive
#joblib-m to save or load the trained model
 
from pathlib import Path
from typing import Dict, Any
 
import joblib           #save or load the trained model to the disk
import pandas as pd     #used to store training data in data frames
from sklearn.compose import ColumnTransformer       #applies different preprocessing to numeric vs categorical
from sklearn.pipeline import Pipeline               #chain preprocessing + model
from sklearn.preprocessing import OneHotEncoder, StandardScaler     #one hot encoder categories to 0 or 1 coulmns
from sklearn.ensemble import RandomForestRegressor      #ML model we use
from sklearn.model_selection import train_test_split    #spiltting the model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score       #Error calculation, to evluate model performance
 
MODEL_PATH = Path("models/sales_model.pkl")     #Where we save the trained model
 
def _build_pipeline(df:pd.DataFrame)->Pipeline:
    #build a sklearn pipeline for preprocessing + regression
    #numeric feature: imput missing values
    #Categorical feature: imput categorical missing values + one hot encode
    numeric_features = ["units_sold", "discount_percent"]
    categorical_features = [
        "region",
        "product_category",
        "product_name",
        "sales_channel",
        "sales_rep"
    ]
 
    numeric_trsanformer = StandardScaler()  #convert numerics into a scaled numeric values
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")    #convert catogery many columns to zero or one
 
    #num=name of the transformer, and applying numeric transformer to only numeric feature
    #cat=categorical of the transformer and one hot encode to only to categorical feature
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_trsanformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )
 
    #Linear regression, y=mx+b
    #m-->slope, how much y changes if x increases by 1
    #b-->intercept, y value when x=0
    #Once each expert gives us prediction random forest
    ##averages all prediction
    ##reduces the chance of overfitting
    #when to use -->
    ##when the data has non-linear relationships
    ##when there are many features
    ##when we have high accuracy without heavy tuning
    ##it also handles missing values, categorical variables in one hot encoding
    regressor = RandomForestRegressor(
        n_estimators=150,       #build 150 decision trees each decision tree gives a expert
        random_state=42,        #seed value to make sure results are repeatable
    )
 
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ]
    )
 
    return model
 
 
def trained_model(df:pd.DataFrame)->Dict[str, Any]:
    #train the regression model, y=mx+b on the given dataframe
    #target -> revenue_inr
    #features -> numerical and categorical columns
    #save the model to disc(model/sales_model.pkl)
    #return --> a dictionary of trained metrics
    df = df.dropna(subset=["revenue_inr"])      #drop rows with missing target
 
    feature_cols = [
        "units_sold",
        "discount_percent",
        "region",
        "product_category",
        "product_name",
        "customer_segment",
        "sales_channel",
        "sales_rep",
    ]
 
    X = df[feature_cols]        
    y = df["revenue_inr"]
 
    #pandas df --> pandas data frame with columns of sales data
    #feature_coulmns --> list of column names we want to use as input to the models
    #train_test_split --> utility from sklearn to split data into x_train, y_train use to train the model
    #X_test and y_test to evaluate after training, test_size = 0.2 gives 20% of data goes to test_set
    #and 80% goes to training data set, random_state fixes random suffelsto get exact same split every time
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
 
    model = _build_pipeline(df=df)
 
    model.fit(X_train, y_train)     #fit=learn from data,
    #fit the preprocessor(learn, scaling for numeric feature, category for one hot encoding)
    #fit the random forest on transformed features on labels
 
    #evaluation
    #uses the trained pipeline to predict revenue_inr for the unseen X_test data
    #preprocessor transform X_test
    #random forest predicts re enues
    #y_pred is an array of predicted revenue_inr values
    y_pred = model.predict(X_test)    
    #mean absolute error
    #average absolute difference between actual and predicted values
    mae = float(mean_absolute_error(y_test, y_pred))
    #mean squared error
    #take a sqrt to get rmse - it pinalize big error more
    rmse = float(mean_squared_error(y_test, y_pred)**0.5)
    #r2_score --> r**2 coefficent of determination 1.0
    #1.0 means perfect prediction
    #0.0 means model is as good as predicting the mean
    #-ve worse than a constant base line
    r2 = float(r2_score(y_test, y_pred))
 
    #saving the model to "models/sales_model.pkl"
    #parent = True --> it creates directory under the parent directory
    #exist_ok = don't crash it directory exist
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
 
    #serializes the entire pipeline to disk
    joblib.dump(model, MODEL_PATH)
 
    metrics ={
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "model_path": str(MODEL_PATH),
    }
 
    return metrics
 
def load_model()->Pipeline:
    #load the train model from disk
    #raises file not found error if file not exists
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"model file not found at {MODEL_PATH}, tarin it first via /ml, /trained-sample")
   
    model:Pipeline = joblib.load(MODEL_PATH)
 
    return model
 
def predict_revenue(payload: dict) -> float:
    """
    Predict revenue for a single deal payload.
 
    Args:
        payload: dict with keys:
            region, product_category, product_name, customer_segment,
            sales_channel, sales_rep, units_sold, discount_percent
 
    Returns:
        Predicted revenue_inr as float.
    """
    model = load_model()
 
    # Create a single-row DataFrame with the same columns as during training
    df_input = pd.DataFrame(
        [
            {
                "units_sold": payload["units_sold"],
                "discount_percent": payload["discount_percent"],
                "region": payload["region"],
                "product_category": payload["product_category"],
                "product_name": payload["product_name"],
                "customer_segment": payload["customer_segment"],
                "sales_channel": payload["sales_channel"],
                "sales_rep": payload["sales_rep"],
            }
        ]
    )
 
    pred = model.predict(df_input)[0]
    return float(pred)
 
#setting the schema according to dataframe
#for schema data prediction request class and data prediction response class
#and for ml routing load the data and raise exception
#metrics = train_model(), exception, return metrics
#routing
#load it to main