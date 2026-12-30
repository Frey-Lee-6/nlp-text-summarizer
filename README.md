# T5-small and a simple news baseline

[Open the notebook](text-summarization.ipynb) · [Portfolio](https://github.com/Frey-Lee-6)

Can the opening sentences of a news article cover the same facts as a generated summary? The notebook compares pretrained T5-small with Lead-3, the first three sentences of the same article. Both summaries use the same reference highlights. Inspect the text alongside the scores to catch errors that word overlap misses.

## Method

The notebook streams a single training example from CNN/Daily Mail. It selects the lead sentences before lowercasing and tokenisation. T5 sees up to 512 tokens, with no explicit task prefix. The two outputs can differ in length, which affects the comparison.

| Component | Current notebook configuration |
| --- | --- |
| Dataset | Hugging Face Datasets, `abisee/cnn_dailymail`, configuration `1.0.0` |
| Model | `t5-small`, loaded with `T5ForConditionalGeneration` |
| Tokenizer | `T5Tokenizer` |
| Text preprocessing | Lowercasing and NLTK word tokenization |
| Input length | Truncated to a maximum of 512 tokens |
| Generation | Maximum length 150, four beams, length penalty 2.0, early stopping |
| Evaluation | ROUGE-1, ROUGE-2, and ROUGE-L with stemming |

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

Before adding Lead-3, the original saved T5 run on training example 0 recorded these F1 scores, rounded to three decimal places.

| ROUGE-1 | ROUGE-2 | ROUGE-L |
| ---: | ---: | ---: |
| 0.600 | 0.477 | 0.578 |

These values describe one article. The revised notebook has been checked for sample pairing, but the model has not been rerun to reproduce the scores. Package versions and dataset ordering can affect the result.

ROUGE measures word and sequence overlap. A summary can reuse a name or number while attributing it to the wrong event. Review the article alongside the output, especially when the 512-token input limit removes part of the article.

## Limits

The original example provides no Lead-3 score. A stronger experiment would freeze a held-out sample, compare both methods at similar lengths and report omissions and factual errors separately.

## References

- The model architecture and text-to-text formulation are described in the [T5 paper](https://arxiv.org/abs/1910.10683).
- Dataset details are available in the [CNN/Daily Mail dataset card](https://huggingface.co/datasets/abisee/cnn_dailymail).
