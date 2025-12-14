from sklearn.model_selection import train_test_split
from DatasetLoader import load_pubmedrct_dataset, create_submission_datset, text_labels
from SBERT import SBERTModel
from BERT import BERTModel
from BART import BARTModel
from Evaluator import Evaluator
import pandas as pd
import numpy as np
from scipy import stats

SAMPLE_SIZE = -1  # -1 represents not using a subset when loading the dataset


def test_sBERT_model(training_dataset: pd.DataFrame, testing_dataset: pd.DataFrame, checkpoint_path:str=None) -> list[int]:
    sBERT = SBERTModel(checkpoint_path)
    sBERT.train(training_dataset)
    return sBERT.predict(testing_dataset)


def test_BERT_model(training_dataset: pd.DataFrame, testing_dataset: pd.DataFrame, checkpoint_path:str=None) -> list[int]:
    BERT = BERTModel(checkpoint_path)
    BERT.train(training_dataset)
    return BERT.predict(testing_dataset)


def test_zero_shot_BART_model(testing_dataset: pd.DataFrame) -> list[int]:
    BART = BARTModel()
    return BART.predict(testing_dataset)


def test_all_models(dataset_path: str):
    """
    Runs and evaluations SBERT, BERT, BART and
    :param dataset_path:
    :return:
    """

    full_dataset = load_pubmedrct_dataset(dataset_path, SAMPLE_SIZE)
    training_dataset, testing_dataset = train_test_split(full_dataset, train_size=0.8, random_state=0)

    evaluator = Evaluator()

    basic_sBERT_predictions = test_sBERT_model(training_dataset, testing_dataset)
    evaluator.calculate_method_metrics(testing_dataset, basic_sBERT_predictions, "Basic sBERT")
    print("Basic sBERT Complete")

    pubmed_sBERT_predictions = test_sBERT_model(training_dataset, testing_dataset, "neuml/pubmedbert-base-embeddings")
    evaluator.calculate_method_metrics(testing_dataset, pubmed_sBERT_predictions, "PubMed sBERT")
    print("PubMed sBERT Complete")

    basic_BERT_predictions = test_BERT_model(training_dataset, testing_dataset)
    evaluator.calculate_method_metrics(testing_dataset, basic_BERT_predictions, "Basic BERT")
    print("Basic BERT Complete")

    sci_BERT_predictions = test_BERT_model(training_dataset, testing_dataset, "allenai/scibert_scivocab_uncased")
    evaluator.calculate_method_metrics(testing_dataset, sci_BERT_predictions, "Science BERT")
    print("Science BERT Complete")

    bioclinical_BERT_predictions = test_BERT_model(training_dataset, testing_dataset, "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext")
    evaluator.calculate_method_metrics(testing_dataset, bioclinical_BERT_predictions, "Bio-Clinical BERT")
    print("Bio-Clinical BERT Complete")

    zeroshot_BART_predictions = test_zero_shot_BART_model(testing_dataset)
    evaluator.calculate_method_metrics(testing_dataset, zeroshot_BART_predictions, "Zero-Shot BART")
    print("Zero-Shot BART Complete")

    full_ensemble = np.array([basic_sBERT_predictions, pubmed_sBERT_predictions, basic_BERT_predictions, sci_BERT_predictions, bioclinical_BERT_predictions, zeroshot_BART_predictions])
    full_ensemble_pred = stats.mode(full_ensemble, axis=0).mode.tolist()
    evaluator.calculate_method_metrics(testing_dataset, full_ensemble_pred, "Full Ensemble")
    print("Full Ensemble Complete")

    select_ensemble = np.array([pubmed_sBERT_predictions, sci_BERT_predictions, bioclinical_BERT_predictions])
    select_ensemble_pred = stats.mode(select_ensemble, axis=0).mode.tolist()
    evaluator.calculate_method_metrics(testing_dataset, select_ensemble_pred, "Select Ensemble")
    print("Select Ensemble Complete")

    # Select ensemble routinely performs the best in testing. Use this to make our predictions
    testing_dataset['sciBERT_predicted_labels'] = [text_labels[index] for index in sci_BERT_predictions]

    evaluator.write_evaluation_file()
    testing_dataset.to_csv("./Data/output.csv", index=False)


if __name__ == '__main__':
    # create_submission_datset(1000)
    test_all_models("./Data/submission_dataset.csv")

