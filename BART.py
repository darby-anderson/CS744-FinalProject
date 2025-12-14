import torch
from transformers import pipeline
import pandas as pd
from tqdm import tqdm

from DatasetLoader import text_labels


# Based on example from documentation: https://huggingface.co/facebook/bart-large-mnli
class BARTModel:


    def __init__(self):

        self.classification_pipeline = pipeline(
            task="zero-shot-classification",
            model="facebook/bart-large-mnli",
            device= 0 if torch.cuda.is_available() else 'cpu'
        )


    def predict(self, dataframe: pd.DataFrame) -> list[int]:

        text_list = dataframe['abstract_text'].tolist()

        predictions: list[int] = []
        for abstract in tqdm(text_list):
            label_pred = self.classification_pipeline(abstract, text_labels)["labels"][0]
            int_pred = text_labels.index(label_pred)
            predictions.append(int_pred)

        return predictions
