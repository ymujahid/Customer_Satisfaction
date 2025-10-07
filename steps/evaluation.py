import logging
import pandas as pd
from zenml import step


@step
def model_train_step(df: pd.DataFrame, target_column: str) -> dict:
    
    pass