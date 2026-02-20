# Image Caption Generator

## Overview
This project implements an Image Caption Generator using a hybrid deep learning architecture that bridges Computer Vision and Natural Language Processing (NLP). It leverages a pre-trained Convolutional Neural Network (CNN) to extract visual features and a Recurrent Neural Network (RNN) to generate descriptive captions sequentially. 

## Architecture
The model is built using PyTorch and follows an **Encoder-Decoder** structure with a merge architecture:
* **Image Feature Extractor (Encoder):** A pre-trained **ResNet50** model. The final fully connected layer is removed to extract a 2048-dimensional feature vector for each image.
* **Text Embedding:** Utilizes pre-trained **GloVe (6B, 200d)** word embeddings to convert tokenized words into dense vectors.
* **Sequence Generator (Decoder):** A deep **LSTM (Long Short-Term Memory)** network that processes the embedded text sequences.
* **Merge Module:** Fuses the 2048-dimensional image features with the hidden states of the LSTM to predict the next word in the sequence using a Categorical Cross-Entropy Loss function.

## Dataset
The project is trained on the **Flickr8k Dataset**, downloaded directly via the `kagglehub` library. 
* **Images:** 8,000+ images depicting various scenarios.
* **Captions:** 5 reference captions per image (provided in `captions.txt`).

## Dependencies
* Python 3.x
* PyTorch & Torchvision
* NumPy
* Pillow (PIL)
* NLTK (for BLEU score evaluation)
* Matplotlib (for visualization)
* Kagglehub (for dataset retrieval)
* tqdm (for progress tracking)

## Workflow and Pipeline
1.  **Data Acquisition:** Automatically downloads the Flickr8k dataset and GloVe 200d embeddings.
2.  **Feature Extraction:** Passes all images through ResNet50 to generate and pickle a dictionary of feature vectors.
3.  **Text Preprocessing:** Builds a custom `Vocabulary` class to tokenize captions, remove punctuation, filter words by frequency (threshold = 3), and numericalize the text. Includes special tokens (`<pad>`, `<start>`, `<end>`, `<unk>`).
4.  **Training:** * Custom PyTorch `Dataset` and `DataLoader` with padding via `pad_sequence`.
    * Trained using the Adam Optimizer (Learning Rate: 3e-4) over 10 epochs.
    * GloVe embeddings are frozen initially and unfrozen after the first epoch for fine-tuning.
5.  **Inference:** Generates captions for new images word-by-word until the `<end>` token is predicted. Both **Greedy Search** and **Beam Search** (in development) generation methods are explored.
6.  **Evaluation:** Model performance is assessed using **BLEU scores** (BLEU-1, BLEU-2, and BLEU-4) against the ground-truth human captions using NLTK's `corpus_bleu`.

## Project Structure
```text
├── data/
│   ├── Images/             # Flickr8k raw images
│   ├── captions.txt        # Flickr8k text descriptions
│   ├── glove.6B.200d.txt   # GloVe embeddings
├── model/
│   ├── features.pkl        # Extracted ResNet50 feature vectors
│   ├── vocab.pkl           # Pickled custom Vocabulary object
│   ├── captions.pkl        # Processed image-caption mapping
│   └── model.pth           # Saved PyTorch model weights
└── notebook.ipynb          # Main execution notebook

```

## Future Improvements

* Complete the implementation of the Beam Search algorithm for improved caption generation accuracy.
* Implement attention mechanisms (e.g., Bahdanau or Luong attention) to allow the model to focus on specific parts of the image while generating specific words.
