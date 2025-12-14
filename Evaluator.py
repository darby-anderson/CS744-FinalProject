import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, \
    balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay

from DatasetLoader import text_labels


class Evaluator:

    def __init__(self):

        self.model_performance_dict = {}


    def calculate_method_metrics(self, training_data: pd.DataFrame, predictions: list[int], method_name: str) -> None:
        """
        Adds method's metrics to the evaulation.json file. Also creates confusion matrix figures.
        :param method_name: name of model being used
        :param predictions: predictions from model
        :param training_data: dataframe of the training data, including the gt labels
        :return: None
        """

        gt_labels = training_data["target"].tolist()
        named_predictions = [text_labels[label_index] for label_index in predictions]

        precision = precision_score(gt_labels, named_predictions, average="weighted")
        recall = recall_score(gt_labels, named_predictions, average="weighted")
        f1 = f1_score(gt_labels, named_predictions, average="weighted")
        balanced_accuracy = balanced_accuracy_score(gt_labels, named_predictions)

        self.model_performance_dict[method_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "balanced_accuracy": balanced_accuracy,
        }

        fig, ax = plt.subplots(figsize=(7, 5))

        disp = ConfusionMatrixDisplay.from_predictions(
            gt_labels,
            named_predictions,
            cmap=plt.cm.Blues,
            display_labels = ["Background", "Objective", "Methods", "Results", "Conclusions"],
            ax=ax,
        )
        ax.set_title(f"{method_name} Confusion Matrix", pad=10)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

        plt.tight_layout()
        plt.savefig(f"./ConfusionMatrices/{method_name}_ConfusionMatrix.png", dpi=300)
        plt.close()

    def write_evaluation_file(self) -> None:

        with open('./evaluation.json', 'w+') as f:
            json.dump(self.model_performance_dict, f, indent=4)