# T5 Text Summarization

**A notebook experiment in abstractive summarization using pretrained T5-small and CNN/Daily Mail articles.**

[Open the notebook](text-summarization.ipynb) · [Portfolio](https://github.com/Frey-Lee-6)

## Overview

This project explores how a text-to-text transformer can generate a shorter version of a news article, and how that output can be compared with a reference summary.

The notebook loads a news dataset, performs text preprocessing, runs pretrained T5-small inference, and computes ROUGE scores for a sample. It is an exploratory inference and evaluation workflow. A model-training loop and a held-out benchmark have not yet been added.

## Workflow

```mermaid
flowchart LR
    Data[CNN/Daily Mail] --> Prep[Lowercase and tokenize]
    Prep --> Tokens[T5 tokenizer]
    Tokens --> Model[Pretrained T5-small]
    Model --> Summary[Generated summary]
    Reference[Reference highlights] --> Score[ROUGE evaluation]
    Summary --> Score
```

## Implementation details

| Component | Current notebook configuration |
| --- | --- |
| Dataset | Hugging Face Datasets, `abisee/cnn_dailymail`, configuration `1.0.0` |
| Model | `t5-small`, loaded with `T5ForConditionalGeneration` |
| Tokenizer | `T5Tokenizer` |
| Text preprocessing | Lowercasing and NLTK word tokenization |
| Input length | Truncated to a maximum of 512 tokens |
| Generation | Maximum length 150, four beams, length penalty 2.0, early stopping |
| Evaluation | ROUGE-1, ROUGE-2, and ROUGE-L with stemming |

The notebook streams one training example at a time. The article and reference come from a single record, so changing the index also changes the model input and the reference used for scoring.

## Environment

The notebook metadata records Python 3.11.9. The dependencies are currently unpinned. A starting environment can be created with the following commands.

```sh
git clone https://github.com/Frey-Lee-6/nlp-text-summarizer.git
cd nlp-text-summarizer
python -m venv .venv
```

Activate the environment using the appropriate command for your shell.

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```sh
# macOS or Linux
source .venv/bin/activate
```

```sh
python -m pip install jupyterlab torch transformers datasets nltk rouge-score sentencepiece
jupyter lab
```

Open `text-summarization.ipynb`. The notebook downloads NLTK resources, dataset files, and model assets, so the first run requires network access. Compatibility with current package and dataset versions has not been revalidated.

## Run and interpret the example

Open the notebook and run the cells in order. Change `sample_index` in the last code cell and rerun that cell to inspect another example. No local dataset directory is required.

The original saved run on training example 0 recorded these F1 scores, rounded to three decimal places.

| ROUGE-1 | ROUGE-2 | ROUGE-L |
| ---: | ---: | ---: |
| 0.600 | 0.477 | 0.578 |

These values describe one article. The revised notebook has been checked for sample pairing, but the model has not been rerun to reproduce the scores. Package versions and dataset ordering can affect the result.

ROUGE measures word and sequence overlap. A summary can reuse a name or number while attributing it to the wrong event. Review the article alongside the output, especially when the 512-token input limit removes part of the article.

## Next experiment

Compare the existing direct input with a `summarize:` prefix and a lead-sentence baseline on the same held-out articles. Record factual errors separately from overlap scores.

## References

- The model architecture and text-to-text formulation are described in the [T5 paper](https://arxiv.org/abs/1910.10683).
- Dataset details are available in the [CNN/Daily Mail dataset card](https://huggingface.co/datasets/abisee/cnn_dailymail).
