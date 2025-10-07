from zenml import pipeline
from steps.ingest_data import ingest_data_step
from steps.clean_data import clean_data_step
from steps.model_train import model_train_step
from steps.evaluation import model_train_step as evaluation_step

@pipelines():
def training_pipeline(data_path: str):
    df= ingest_data_step(data_path=data_path)
    df_clean = clean_data_step(df=df)
    model_metrics = model_train_step(df=df_clean, target_column='target')
    evaluation_step(df=df_clean, target_column='target')
      