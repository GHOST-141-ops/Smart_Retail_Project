# Data sources

The original training datasets are not committed to this repository. Download them
yourself, accept their licences, and update the notebook paths before retraining.

| Module | Dataset | Source |
| --- | --- | --- |
| Sentiment analysis | Women's E-Commerce Clothing Reviews | [Kaggle dataset](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) |
| Product classification | Fashion-MNIST | [Kaggle dataset](https://www.kaggle.com/datasets/zalando-research/fashionmnist) |
| Face-recognition demonstration | Labeled Faces in the Wild (LFW) | [Official LFW site](https://vis-www.cs.umass.edu/lfw/) |

`intents.json` is original project data: 20 retail-support intents with five sample
phrases each. It trains the chatbot's fallback intent classifier.

`retail.db` is created automatically during local use. It stores only demonstration
visit, review, and chat events. Do not commit real customer data to this repository.
