import torch
from transformers import BertConfig, BertModel, BertTokenizer

import pandas as pd
from sklearn.linear_model import LogisticRegression


# Based on example from documentation: https://huggingface.co/docs/transformers/en/model_doc/bert
class BERTModel:

    def __init__(self, weights_path:str=None):

        if weights_path is None:
            weights_path = "google-bert/bert-base-uncased"

        self.model = BertModel.from_pretrained(weights_path)
        self.tokenizer = BertTokenizer.from_pretrained(weights_path)

        self.classifying_model = LogisticRegression(max_iter=200)


    def train(self, dataframe: pd.DataFrame) -> None:

        text_list = dataframe['abstract_text'].tolist()
        target_list = dataframe['int_label'].tolist()

        tokens = self.tokenizer(text_list, padding=True, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**tokens)
        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy().tolist()

        self.classifying_model.fit(embeddings, target_list)


    def predict(self, dataframe: pd.DataFrame) -> list[int]:

        text_list = dataframe['abstract_text'].tolist()

        tokens = self.tokenizer(text_list, padding=True, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**tokens)
        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy().tolist()

        predictions = self.classifying_model.predict(embeddings)
        return predictions
