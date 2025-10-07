import logging
import pandas as pd
from zenml import step


@step
def model_train_step(df: pd.DataFrame, target_column: str) -> dict:
    """
    Trains a simple model on the input DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame containing features and target.
        target_column (str): The name of the target column in the DataFrame.

    Returns:
        dict: A dictionary containing model metrics.
    """
    pass