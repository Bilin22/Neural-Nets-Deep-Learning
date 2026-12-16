# -*- coding: utf-8 -*-
"""Homework 8 — Transformers I: Fine-tuning BERT-style Models (CSC413/2516 Neural Networks and Deep Learning, University of Toronto, Fall 2025).

My solutions to the course homework; problem scaffolding and tests by the course staff.

In this homework, you will train a multi-label text classifier on a subset of [AG News](https://huggingface.co/datasets/r-three/ag_news_subset) dataset using a pre-trained BERT model. The AG News dataset consists of news articles categorized into one of four topics (0 - World, 1 - Sports, 2 - Business, 3 - Sci/Tech).

**In part 1**, you will fine-tune a BERT-style model on the AG News dataset and evaluate its performance. You can find a tutorial for loading BERT and fine-tuning [here](https://huggingface.co/docs/transformers/training). For simplicity, I recommend using the [Hugging Face Transformers library](https://huggingface.co/docs/transformers/index).You're welcome to use a different framework if you prefer.

**In part 2**, instead of fine-tuning a BERT-style model directly, you will use the representations from the BERT-style model as input to a linear classifier. Does this approach perform better or worse?

For both part 1 and part 2, your goal is to achieve a test accuracy above the specified thresholds. You won’t have access to the test labels—just like in real-world applications!

**Tips about fine-tuning**

* Data preprocessing: raw text data should be tokenized before being fed to the model as batches during trainig.
* Hyperparameter choices: Experiment with settings such as learning rate, warmup ratio, optimizer, number of training steps, and batch size.
* Avoid overfitting: remember that your fine-tuned model will be evaluated on the test set!

Training code is placed under `if __name__ == '__main__':` so that it does not run when the script is imported.

# Part 1
"""

# !pip install datasets
# !pip install evaluate
# !pip install -U sentence-transformers

from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer
# Removed: from torch.utils.data import DataLoader
import torch # Uncommented and moved outside __main__
import evaluate

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
import joblib

if __name__ == '__main__':
    torch.cuda.empty_cache()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    ################# Import additional packages you need #################
    #####################################################################################
    from huggingface_hub import login
    from transformers import AutoModelForSequenceClassification,TrainingArguments,DataCollatorWithPadding,Trainer
    from datasets import load_dataset
    import numpy as np
    import pandas as pd
    import os

################## HELPER CODE FOR SAVING RELEVANT FILES ##################
if __name__ == '__main__':
    def in_colab():
        try:
            import google.colab
            return True
        except ImportError:
            return False

    if in_colab():
        from google.colab import drive
        drive.mount('/content/drive')
        SAVE_PATH = '/content/drive/MyDrive/'
    else:
        SAVE_PATH = '.'

"""## Part 1.a

Fine-tune [TinyBERT](https://huggingface.co/huawei-noah/TinyBERT_General_4L_312D) on AG News and evaluate the results. You can find a tutorial for loading BERT and fine-tuning [here](https://huggingface.co/docs/transformers/training). In that tutorial, you will need to change the dataset from `"yelp_review_full"` to the correct dataset path and the model from `"bert-base-uncased"` to `"huawei-noah/TinyBERT_General_4L_312D"`. You'll also need to modify the code since AG New is a four-class classification dataset (unlike the Yelp Reviews dataset, which is a five-class classification dataset).

**TODO**
* After fine-tuning the model, save model predictions on the test set to *part1_tiny_bert_model_test_prediction.csv*. The csv file should contain "index" columns, corresponding to the unique sample index, and "pred" column, the model prediction on that sample. The target is >= 80% test accuracy.

```
index, pred
0,model_pred_value_0
1,model_pred_value_1
2,model_pred_value_2
...
```
"""



######################## DO NOT MODIFY THE CODE ########################
if __name__ == '__main__':
    dataset = load_dataset('r-three/ag_news_subset')
    model = AutoModelForSequenceClassification.from_pretrained("huawei-noah/TinyBERT_General_4L_312D", num_labels=4)
    tokenizer = AutoTokenizer.from_pretrained("huawei-noah/TinyBERT_General_4L_312D")
    print(dataset["train"][100])
#########################################################################

# login()

import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

"""**Your trianing code here...**"""

if __name__ == '__main__':
    from transformers import TrainingArguments, Trainer, AutoModelForSequenceClassification, DataCollatorWithPadding
    import numpy as np
    import torch
    import pandas as pd
    # Removed: from datasets import load_dataset # Import load_dataset

    # Data Preprocessing
    def tokenize_function(examples):
        # The tokenizer output already includes input_ids, attention_mask, and token_type_ids
        return tokenizer(examples["description"], padding="max_length", truncation=True)

    # Use the dataset loaded in the previous cell (R3Zr_lHDWVTU)
    # Removed: dataset = load_dataset("r-three/ag_news_subset")

    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    # Rename the 'label' column to 'labels' to match the Trainer's expected input
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")


    # Use the full train and test datasets for fine-tuning and final prediction
    train_dataset = tokenized_datasets["train"]
    test_dataset = tokenized_datasets["test"]

    # Replace -1 labels with -100 in the test set for evaluation
    test_dataset = test_dataset.map(lambda examples: {'labels': [label if label != -1 else -100 for label in examples['labels']]}, batched=True)


    # Model Fine-tuning
    # Reduced batch size for potential CUDA error mitigation, can be adjusted if error is resolved
    training_args = TrainingArguments(
        output_dir="test_trainer",
        eval_strategy="epoch", # Still evaluate during training for monitoring
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
    )

    metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        # Exclude ignored labels (-100) from accuracy calculation
        true_labels = labels[labels != -100]
        true_predictions = predictions[labels != -100]
        return metric.compute(predictions=true_predictions, references=true_labels)


    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        # We evaluate on a small sample during training for monitoring, but predict on the full test set later
        eval_dataset=test_dataset.shuffle(seed=42).select(range(1000)),
        compute_metrics=compute_metrics,
        data_collator=data_collator, # Pass the data collator to the Trainer
    )

    print("Starting model training...")
    trainer.train()
    print("Model training finished.")

    # Prediction Generation on the full test set
    print("Generating predictions on the test set...")
    predictions = trainer.predict(test_dataset)

    # Save Predictions to CSV
    predicted_labels = np.argmax(predictions.predictions, axis=-1)
    test_indices = test_dataset["index"] # Assuming 'index' is available in the test dataset

    SAVE_PATH = '/content/drive/MyDrive' # Assuming SAVE_PATH is defined as in the helper code cell
    prediction_df = pd.DataFrame({'index': test_indices, 'pred': predicted_labels})

    # Save the dataframe to a CSV file
    prediction_df.to_csv(f"{SAVE_PATH}/part1_tiny_bert_model_test_prediction.csv", index=False)

    print(f"Predictions saved to {SAVE_PATH}/part1_tiny_bert_model_test_prediction.csv")

"""If your prediction is saved in pandas dataframe, you can do something like:
```
if __name__ == '__main__':
   part1_tiny_bert_pred.to_csv(f"{SAVE_PATH}/part1_tiny_bert_model_test_prediction.csv", index=False)
```
"""

torch.cuda.empty_cache()

"""## Part 1.b

For this section, choose a different pre-trained BERT-style model from the [Hugging Face Model Hub](https://huggingface.co/models) and fine-tune it. There are tons of options - part of the homework is navigating the hub to find different models! I recommend picking a model that is smaller than BERT-Base (as TinyBERT is) just to make things computationally cheaper. Is the final validation accuracy higher or lower with this other model?

**TODO**
* As in part 1.a, save model predictions on the test set to *part1_hf_bert_model_test_prediction.csv*. The csv file should contain "index" columns, corresponding to the unique sample index, and "pred" column, the model prediction on that sample. The target is >= 80% test accuracy.
"""

if __name__ == '__main__':
    ############### YOUR CODE ###############
    # TODO: find a new HF BERT based model from HuggingFace and load it.
    HF_BERT_BASED_MODEL = "Intel/bert-mini-sst2-distilled-sparse-90-1X4-block"

    #########################################

if __name__ == '__main__':
    from transformers import AutoModelForSequenceClassification,TrainingArguments,DataCollatorWithPadding,Trainer
    from datasets import load_dataset
    import numpy as np
    import torch
    import pandas as pd
    import os
    # Load the dataset
    dataset = load_dataset('r-three/ag_news_subset')

    # Load the new model and tokenizer
    # HF_BERT_BASED_MODEL is defined in a previous cell
    model_hf = AutoModelForSequenceClassification.from_pretrained(HF_BERT_BASED_MODEL, num_labels=4, ignore_mismatched_sizes=True)
    tokenizer_hf = AutoTokenizer.from_pretrained(HF_BERT_BASED_MODEL)

    # Data Preprocessing
    def tokenize_function_hf(examples):
        return tokenizer_hf(examples["description"], padding="max_length", truncation=True)

    tokenized_datasets_hf = dataset.map(tokenize_function_hf, batched=True)

    # Rename the 'label' column to 'labels'
    tokenized_datasets_hf = tokenized_datasets_hf.rename_column("label", "labels")

    # Use the full train and test datasets
    train_dataset_hf = tokenized_datasets_hf["train"]
    test_dataset_hf = tokenized_datasets_hf["test"]

    # Replace -1 labels with -100 in the test set for evaluation (if any)
    test_dataset_hf = test_dataset_hf.map(lambda examples: {'labels': [label if label != -1 else -100 for label in examples['labels']]}, batched=True)


    # Model Fine-tuning
    training_args_hf = TrainingArguments(
        output_dir="test_trainer_hf",
        eval_strategy="epoch",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
    )

    metric_hf = evaluate.load("accuracy")

    def compute_metrics_hf(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        # Exclude ignored labels (-100) from accuracy calculation
        true_labels = labels[labels != -100]
        true_predictions = predictions[labels != -100]
        return metric_hf.compute(predictions=true_predictions, references=true_labels)

    data_collator_hf = DataCollatorWithPadding(tokenizer=tokenizer_hf)

    trainer_hf = Trainer(
        model=model_hf,
        args=training_args_hf,
        train_dataset=train_dataset_hf,
        eval_dataset=test_dataset_hf.shuffle(seed=42).select(range(1000)), # Evaluate on a sample
        compute_metrics=compute_metrics_hf,
        data_collator=data_collator_hf,
    )

    print(f"Starting training for model: {HF_BERT_BASED_MODEL}...")
    trainer_hf.train()
    print("Training finished.")

    # Prediction Generation on the full test set
    print("Generating predictions on the test set...")
    predictions_hf = trainer_hf.predict(test_dataset_hf)

    # Save Predictions to CSV
    predicted_labels_hf = np.argmax(predictions_hf.predictions, axis=-1)
    test_indices_hf = test_dataset_hf["index"] # Assuming 'index' is available

    SAVE_PATH = '/content/drive/MyDrive' # Assuming SAVE_PATH is defined
    prediction_df_hf = pd.DataFrame({'index': test_indices_hf, 'pred': predicted_labels_hf})

    # Save the dataframe to a CSV file
    output_filename_hf = f"{SAVE_PATH}/part1_hf_bert_model_test_prediction.csv"
    prediction_df_hf.to_csv(output_filename_hf, index=False)

    print(f"Predictions saved to {output_filename_hf}")

"""**Your training code here...**

Similarly, you can consider something like:

```
if __name__ == '__main__':
   part1_hf_bert_pred.to_csv(f"{SAVE_PATH}/part1_hf_bert_model_test_prediction.csv", index=False)
```

# Part 2

Instead of fine-tuning the full model on a target dataset, it's also possible to use the output representations from a BERT-style model as input to a linear classifier and *only* train the classifier (leaving the rest of the pre-trained parameters fixed). You can do this easily using the [`sentence-transformers`](https://www.sbert.net/) library. Using `sentence-tranformers` gives you back a fixed-length representation of a given text sequence. To achieve this, you need to
1. Pick a pre-trained sentence Transformer.
2. Load the AG News dataset and feed the text from each example into the model.
3. Train a linear classifier on the representations.
4. Evaluate performance on the validation set.

For the second step, you can learn more about how to use Hugging Face datasets [here](https://huggingface.co/docs/datasets/index). For the third and fourth step, it's possible to either do this directly in PyTorch, or collect the learned representations and use them as feature vectors to train a linear classifier in any other library (e.g. [scikit-learn](https://scikit-learn.org/stable/modules/linear_model.html)). For this homework, you will implement the second approach.

After you complete the above steps, is the accuracy on the validation set higher or lower using a fixed sentence Transformer?

**TODO**:
* Complete the `encode_data` function: the function embeds each text sample into an output representation using the provided sentence encoder. The function is called to map a text data sample to the model representation, as shown below:
```
dataset.map(lambda x: encode_data(sen_model, x), batched=True)
```
* Train a Logistic Regression classifier: use sklearn.linear_model.LogisticRegression to fit the model on the encoded text data.
* Save your trained model: After training, saved teh fitted logistic regression model as `sentence_encoder_classification.pkl`. The target is >= 85% test accuracy.
"""

def encode_data(model, x):
    """Takes the model and the dataset object
        Returns a dictionary consisting of "encoded_input" and "label" as keys.
        - "encoded_input" contains the tokenized text features produced by the sentence transformer.
        - "label" is the target class label for each example.
        encoded_input is the encoded text input, and label is the target label.
        NOTE: Please assume the dataset object is the original one loaded via
              load_dataset('r-three/') for reproducibility.
              Which means if you want to create additional features to create the encoded_input,
              do so within this function.
    """
    ####################### YOUR CODE ##########################
    # TODO: encoded_input
    # The input 'x' is a dictionary representing a batch of data
    # Embed the 'description' text using the sentence transformer model
    encoded_inputs = model.encode(x['description'], convert_to_numpy=True).tolist()

    d = {'encoded_input': encoded_inputs, 'label': x['label']}
    return d
    ############################################################

########### PUT YOUR MODEL HERE ###########
SENTENCE_TRANSFORMER_MODEL = 'all-MiniLM-L6-v2'
###########################################

########### DO NOT CHANGE THIS CODE ###########
if __name__ == "__main__":
    from transformers import AutoModelForSequenceClassification,TrainingArguments,DataCollatorWithPadding,Trainer
    from datasets import load_dataset
    import numpy as np
    import torch
    import pandas as pd
    import os
    sen_model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
    # Prepare the dataset
    tokenized_dataset = dataset.map(lambda x: encode_data(sen_model, x), batched=True)
    print(tokenized_dataset['train'][100])
    X_train = np.stack([np.array(x['encoded_input']) for x in tokenized_dataset['train']])
    X_val = np.stack([np.array(x['encoded_input']) for x in tokenized_dataset['validation']])
    y_train = np.stack([np.array(x['label']) for x in tokenized_dataset['train']])
    y_val = np.stack([np.array(x['label']) for x in tokenized_dataset['validation']])

    print(X_train.shape)
    print(X_val.shape)
    print(y_train.shape)
    print(y_val.shape)

########### COMPLETE THE FOLLOWING LOGISTIC REGRESSION CODE ###########
if __name__ == "__main__":
    classifier = LogisticRegression(max_iter=1000)
    # Your logistic regression training code here
    print("Starting Logistic Regression training...")
    classifier.fit(X_train, y_train)
    print("Logistic Regression training finished.")

######################## TO SUBMIT ########################
if __name__ == "__main__":
    joblib.dump(classifier, f"{SAVE_PATH}/sentence_encoder_classification.pkl")
    # test if it loads as expected
    loaded_model = joblib.load(f"{SAVE_PATH}/sentence_encoder_classification.pkl")
