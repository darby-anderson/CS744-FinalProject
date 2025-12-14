from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, losses
from datasets import Dataset
import pandas as pd
from sklearn.linear_model import LogisticRegression


# Based on example from documentation: https://sbert.net/docs/package_reference/sentence_transformer/losses.html#softmaxloss
class SBERTModel:

    def __init__(self, weights_path:str=None):

        if weights_path is None:
            # weights_path = "all-MiniLM-L6-v2"
            weights_path = "sentence-transformers/all-mpnet-base-v2"

        self.encoding_model = SentenceTransformer(weights_path)
        self.classifying_model = LogisticRegression(max_iter=200)


    def train(self, dataframe: pd.DataFrame) -> None:

        text_list = dataframe['abstract_text'].tolist()
        target_list = dataframe['int_label'].tolist()

        embeddings = self.encoding_model.encode(text_list)
        self.classifying_model.fit(embeddings, target_list)


    def predict(self, dataframe: pd.DataFrame) -> list[int]:

        text_list = dataframe['abstract_text'].tolist()
        embeddings = self.encoding_model.encode(text_list)
        predictions = self.classifying_model.predict(embeddings)

        return predictions
