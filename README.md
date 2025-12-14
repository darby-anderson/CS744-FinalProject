PubMed Text Classification - Darby Anderson

Goal:
Test BERT, SBERT and BART methods, alongside various pre-trained weights, on classification of the sentences of abstracts from PubMed.

To Run:
`python ./main` in the main directory. 

Output:
 - Confusion matrices for each method are output to ./ConfusionMatrices/*.
 - Predicted labels for each example are output to ./Data/output.csv.
 - Evalution for each method in ./evaluation.json.

Note:
Warnings about failure to converge may appear from Scikit-Learn's LogisticRegression class. These can be ignored. Also, errors during cleanup of the program occasionally occur, but do not affect the program or output, meaning those can also be ignored.
