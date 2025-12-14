import pandas as pd

text_labels: list[str] = [
    "BACKGROUND",
    "OBJECTIVE",
    "METHODS",
    "RESULTS",
    "CONCLUSIONS"
]

def load_pubmedrct_dataset(path: str, sample_size: int = -1) -> pd.DataFrame:
    """
    Loads PubMedRCT dataset and drops unnecessary columns
    :param path: path to either the dev, test or train .csv files included in the PubMedRCT dataset
    :param sample_size: how many samples to take from PMC dataset. -1 retrieves entire dataset
    :return: affected PMC dataframe
    """

    if sample_size < 0:  # negative sample_size flags to use the whole dataset
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(path).sample(sample_size, random_state=0)

    df = df.drop(['abstract_id', 'line_number', 'total_lines'], axis=1)
    df = df.dropna()

    df['abstract_text'] = df['abstract_text'].apply(lambda x: x.lower())
    df['int_label'] = pd.to_numeric(df['target'].apply(lambda x : text_labels.index(x)))

    return df


def create_submission_datset(num_samples: int) -> None:
    df: pd.DataFrame = pd.read_csv("./Data/test.csv").sample(num_samples, random_state=0)
    df.to_csv("./Data/submission_dataset.csv", index=False)
