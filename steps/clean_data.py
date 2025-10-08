import logging
import pandas as pd
from zenml import step
from src.data_cleaning import DataPreProcessStrategy, DataDivideStrategy, DataCleaning

from typing_extensions import Annotated
from typing import Tuple

@step
def clean_df(df: pd.DataFrame) -> Tuple[
    Annotated[pd.DataFrame, "X_train"],
    Annotated[pd.DataFrame, "X_test"],
    Annotated[pd.Series, "y_train"],
    Annotated[pd.Series, "y_test"]
]:
    """
    Cleans the input DataFrame by handling missing values and removing duplicates.

    Args:
        df (pd.DataFrame): The input DataFrame to be cleaned.
    Returns:
        X_train (pd.DataFrame): The training feature set.
        X_test (pd.DataFrame): The testing feature set. 
        y_train (pd.Series): The training target variable.
        y_test (pd.Series): The testing target variable.  
    """
    try:
        process_strategy = DataPreProcessStrategy()
        data_cleaning = DataCleaning(df, strategy=process_strategy)
        processed_data = data_cleaning.handle_data()

        divide_strategy = DataDivideStrategy()
        data_cleaning = DataCleaning(processed_data, divide_strategy)
        X_train, X_test, y_train, y_test = data_cleaning.handle_data()
        logging.info("Data cleaning and division completed successfully.")
    except Exception as e:
        logging.error(f"Error in cleaning data: {e}")
        raise e