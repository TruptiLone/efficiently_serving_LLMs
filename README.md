# Efficiently Serving LLMs: my lab notebooks

My own Colab notebooks for the DeepLearning.AI short course
[**Efficiently Serving LLMs**](https://www.deeplearning.ai/short-courses/efficiently-serving-llms/),
built in partnership with [Predibase](https://predibase.com/) and taught by
**Travis Addair** (co-founder and CTO of Predibase), with an introduction by **Andrew Ng**.

All credit for the course material goes to the instructors and to the DeepLearning.AI and
Predibase teams. The notebooks here are my re-runs and notes, written so they run in Google
Colab using the public `gpt2` model from the Hugging Face Hub.

## What the course is about

Calling a hosted LLM API is the easy way to start. Once a team wants to run an open-source or
fine-tuned model itself, it has to serve that model. A model wrapped in a simple web server
handles one request at a time, so most users just wait, even on a strong GPU.

The course shows, step by step, the ideas that real serving systems use to fix this:

| Idea | What it means in plain words |
|---|---|
| **Token-by-token generation** | An LLM writes one token at a time. Each new token is fed back in to get the next one. |
| **Prefill and decode** | Prefill reads the whole prompt once. Decode then makes one token per step. |
| **KV caching** | Keep the attention keys and values from earlier tokens in memory, so each decode step only does work for the newest token. |
| **Batching** | Put several prompts into one tensor so the GPU works on all of them at once. |
| **Continuous batching** | Let new requests join the batch and finished ones leave it at every step, instead of waiting for the whole batch to end. |
| **Quantization** | Store the model weights in lower precision (for example 8-bit) to use less memory. |
| **LoRA** | Small "adapter" weights that turn a base model into a fine-tuned one, loaded at runtime. |
| **Multi-LoRA** | Serve many fine-tuned adapters on one base model, in the same batch. |

### Two numbers that matter

- **Latency**: how long one user waits. Two parts are worth tracking:
  - **TTFT (time to first token)**: time until the first word appears. Mostly prefill.
  - **Time per output token (TPOT)**: time between later tokens. Mostly decode.
- **Throughput**: how many tokens (or requests) per second the server handles across all users.

Most of these techniques are trade-offs between the two. Bigger batches raise throughput but
can make each user wait a bit longer.

## Focus now (lessons 1 to 3)

| # | Lesson | Notebook | Status |
|---|---|---|---|
| 1 | Text Generation: prefill, decode, KV cache | [`lesson1_text_generation.ipynb`](lesson1_text_generation.ipynb) | In progress |
| 2 | Batching | coming next | Planned |
| 3 | Continuous Batching | coming next | Planned |

## Later

| # | Lesson | Status |
|---|---|---|
| 4 | Quantization | Later |
| 5 | Low-Rank Adaptation (LoRA) | Later |
| 6 | Multi-LoRA inference | Later |

## How I connect this to a real server

Alongside the course I ran vLLM with Qwen2.5-1.5B on a T4 GPU. The same ideas show up in the
numbers:

- **KV cache**: time per output token stayed around 18 ms.
- **Continuous batching**: throughput went from 53 to 860 tokens/s at 32 users.
- **The trade-off**: TTFT rose from 93 ms to 546 ms as more users shared the GPU.

## How to run

1. Open a notebook in Google Colab.
2. Run the first cell to install packages (`torch`, `transformers`, `matplotlib`, `numpy`).
3. A CPU runtime is fine. No Hugging Face token is needed for `gpt2`.
