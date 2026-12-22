<div align="center">

<h1><img src="assets/logo-title.svg" alt="MuPACE logo" width="72" align="absmiddle">&ensp;MuPACE</h1>

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue.svg)](https://arxiv.org/abs/2610.28072)
[![arXiv](https://img.shields.io/badge/arXiv-2610.28072-b31b1b.svg)](https://arxiv.org/abs/2610.28072)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](https://github.com/machinelearningnuremberg/mupace/blob/main/LICENSE)

**LoRA fine-tuning with Muon. No learning rate to tune.**

</div>

Give MuPACE a model, a dataset, and a training budget. One Python call trains a LoRA adapter with Muon and returns a model you can use right away. A pretrained, meta-learned scheduler automatically adjusts the learning rate throughout training.

> **[MuPACE: Learning to Pace Muon for LoRA Fine-Tuning](https://arxiv.org/abs/2610.28072)**<br>
> Jan Kobiolka · Christian Frey · Josif Grabocka · *ICLR 2027*

[Quickstart](#quickstart) · [Use your own data](#use-your-own-data) · [Supported models](#supported-models) · [Examples](https://github.com/machinelearningnuremberg/mupace/tree/main/examples) · [JAX](#jax) · [Citation](#paper-and-citation)

## Quickstart

Use Python 3.11+ with Git installed. This command installs MuPACE and its dependencies, including PyTorch and Transformers 5.21.0+.

```bash
python -m pip install git+https://github.com/machinelearningnuremberg/mupace.git
```

This example teaches Qwen3-0.6B to rephrase sentences. Set `budget=25` for a short run of 25 training updates. MuPACE runs on an NVIDIA GPU, Apple MPS, or CPU and picks one for you. The pretrained scheduler is included in the package. The base model and dataset are downloaded on first use.

```python
import mupace

model = mupace.adapt(
    model="Qwen/Qwen3-0.6B",
    dataset="Lots-of-LoRAs/task045_miscellaneous_sentence_paraphrasing",
    budget=25,
)
print(model.generate("Rewrite the following sentence. The train arrived early."))
model.save_pretrained("./paraphraser")
```

To use the adapter later, load it in a fresh Python process. MuPACE loads the original model and applies the saved adapter. The learning rate scheduler only runs during training.

```python
import mupace

model = mupace.load("./paraphraser")
print(model.generate("Rewrite the following sentence. We moved the meeting to Friday."))
```

## Use your own data

Create a file called `train.jsonl` with one example per line. Put the user's request in `prompt` and the response you want in `completion`. For example, a translation dataset might start like this.

```jsonl
{"prompt":"Translate into German: See you tomorrow.","completion":"Bis morgen."}
{"prompt":"Translate into German: I have a question.","completion":"Ich habe eine Frage."}
```

Add more examples, then pass the file path to `adapt`. Try a new prompt to see how the model responds.

```python
import mupace

model = mupace.adapt(model="Qwen/Qwen3-0.6B", dataset="train.jsonl")
print(model.generate("Translate into German: Where is the train station?"))
model.save_pretrained("./translator")
```

| Input | What to pass as `dataset` |
| --- | --- |
| Local file | A path ending in `.jsonl`, `.json`, `.csv`, or `.parquet` |
| Directory | A folder containing split files such as `train.jsonl` and `validation.jsonl` |
| Hugging Face | A dataset ID, as in the [quickstart](#quickstart) |
| Python | A list of prompt/completion dictionaries or pairs, or a dictionary mapping split names to lists |

MuPACE recognizes common column pairs such as `input`/`output` and `question`/`answer`. For custom names, pass `column_map={"prompt": "article", "completion": "summary"}`.

MuPACE checks how well the model predicts responses on a separate set of examples to adjust the learning rate. If you omit the validation split, MuPACE sets aside about 10% of your training data for this purpose. It uses test examples only for reporting.

## Supported models

| Model family | Support |
| --- | --- |
| Qwen3 dense | Built in, including Qwen3-0.6B and Qwen3-32B |
| Qwen3.8 text | Built in, including Qwen3.8-27B |
| Other architectures | See how to adapt a Llama-based model in the [SmolLM2 example](https://github.com/machinelearningnuremberg/mupace/blob/main/examples/custom_model.py) |

The full base model must fit on one device. MuPACE supports text only. It does not support mixture-of-experts models or quantized checkpoints. For data parallelism, see [Multiple GPUs](#multiple-gpus).

## Training settings

Start with the defaults and use `budget` to control how many updates to run. MuPACE chooses the batch size, gradient accumulation, and sequence length from your examples unless you override them.

| Argument | Default | Meaning |
| --- | --- | --- |
| `budget` | `200` | Number of Muon updates. The quickstart uses 25 for a short run. |
| `rank` | `8` | LoRA rank for the query and value projections |
| `alpha` | `16` | LoRA scaling factor, applied as `alpha / rank` |
| `batch_size` | `None` | Microbatch size, selected from the data |
| `gradient_accumulation_steps` | `None` | Accumulation steps, selected from the data |
| `seq_len` | `None` | Sequence length, selected from the data |
| `max_examples` | `4000` | Maximum examples per split. Set to `0` to use all examples. |

<details>
<summary>What happens inside <code>adapt</code>?</summary>

1. Check model support, estimate batch settings from example lengths, and check memory requirements.
2. Select a device and precision. MuPACE uses bfloat16 on CUDA devices that support it and float32 otherwise. It uses FlashAttention-2 when available on CUDA and SDPA otherwise.
3. Freeze the base model and attach LoRA adapters to the query and value projections. Initialize A from a zero-mean normal distribution with variance 1/dᵢₙ and B to zero.
4. Format inputs with the model’s chat template and compute the supervised loss on completion tokens only.
5. For each optimizer step, feed training statistics and a validation batch loss to the frozen scheduler, then apply the Muon update.
6. Report loss on the training, validation, and available test splits before training, every 25 updates, and at the end. By default, evaluation uses up to 256 examples per split.

</details>

## Multiple GPUs

To run a training script on four GPUs, use PyTorch data parallelism.

```bash
torchrun --standalone --nproc_per_node=4 train.py
```

Each worker needs enough memory for a full model replica. Leave `device` unset or use `"cuda"` for automatic placement. If you preload a model, place it on the worker’s GPU first.

> [!IMPORTANT]
> Call both `adapt` and `save_pretrained` on every rank. Only rank zero writes the adapter. Wrapping `save_pretrained` in `is_main_process()` can cause a hang. Use that guard for your own logging and file writes.

## JAX

Install the optional JAX dependencies.

```bash
python -m pip install "mupace[jax] @ git+https://github.com/machinelearningnuremberg/mupace.git"
```

Use the JAX optimizer in your own training loop. This example assumes you already have the LoRA parameters, gradients, and training and validation losses.

```python
import mupace.jax

optimizer = mupace.jax.MuPACE(budget=200, rank=8, alpha=16)
state = optimizer.init(lora)  # Example structure: {"L0.q_proj": {"A": a, "B": b}}
lora, state, lr = optimizer.update(state, grads, lora, loss, valid_loss)
```

## Paper and citation

MuPACE adapts the learning rate during LoRA fine-tuning without requiring a separate learning rate sweep for each problem. Muon determines the update direction, while a pretrained scheduler included in the package sets the step size. The scheduler is a small LSTM with about 20,000 parameters that uses training statistics and validation loss to adjust a cosine learning rate schedule within fixed bounds. Its weights remain frozen throughout fine-tuning.

[**MuPACE: Learning to Pace Muon for LoRA Fine-Tuning**](https://arxiv.org/abs/2610.28072)<br>
Jan Kobiolka · Christian Frey · Josif Grabocka · ICLR 2027

We evaluated MuPACE on **64 fine-tuning problems**. At a shared default peak learning rate, MuPACE achieved lower test loss than fixed schedules on **64–78% of problems**, depending on the schedule. A single MuPACE run performed comparably to fixed schedules whose peak learning rates were tuned separately for each problem.

Although meta-trained only on models with up to 16 layers, MuPACE remained competitive with tuned schedules on **Qwen3-32B and Qwen3.8-27B (both 64 layers)** across eight unseen datasets, without retraining the scheduler or tuning the learning rate.

<details>
<summary>How we trained the scheduler</summary>

We meta-trained the scheduler on pretrained nanochat models with 8–16 layers and widths ranging from 128 to 2,048. Across 100 Lots-of-LoRAs tasks, we used LoRA ranks of 8, 16, and 32, alpha values from 8 to 32, and budgets of 100 to 300 updates.

We plan to release the meta-training pipeline separately.

</details>

<details>
<summary>Cite MuPACE (BibTeX)</summary>

```bibtex
@inproceedings{kobiolka2027mupace,
  title     = {{MuPACE}: Learning to Pace {Muon} for {LoRA} Fine-Tuning},
  author    = {Kobiolka, Jan and Frey, Christian and Grabocka, Josif},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.28072}
}
```

</details>

## License and acknowledgments

[Apache License 2.0](https://github.com/machinelearningnuremberg/mupace/blob/main/LICENSE) · Copyright 2026 Jan Kobiolka, Technische Universität Nürnberg.

The scheduler and optimizer build on a modified port of [amoudgl/celo](https://github.com/amoudgl/celo) (MIT), which adapts [google/learned_optimization](https://github.com/google/learned_optimization) (Apache-2.0). See [NOTICE](https://github.com/machinelearningnuremberg/mupace/blob/main/NOTICE) for attribution.
