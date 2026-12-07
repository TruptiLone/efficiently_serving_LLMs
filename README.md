# Efficiently Serving LLMs: 

## What it covers:

Calling a hosted LLM API is the easy way to start. Once a team wants to run an open-source or
fine-tuned model itself, it has to serve that model. A model wrapped in a simple web server
handles one request at a time, so most users just wait, even on a strong GPU.

Here we are doing, step by step, the ideas that real serving systems use to fix this:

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

| # | Purpose | Notebook | Status |
|---|---|---|---|
| 1 | Text Generation: prefill, decode, KV cache | [`lesson1_text_generation.ipynb`](lesson1_text_generation.ipynb) | In progress |
| 2 | Batching: padding, position ids, throughput vs latency | [`lesson2_batching.ipynb`](lesson2_batching.ipynb) | In progress |
| 3 | Continuous Batching: swap requests in and out every step | [`lesson3_continuous_batching.ipynb`](lesson3_continuous_batching.ipynb) | In progress |
| 4 | Quantization | Later |
| 5 | Low-Rank Adaptation (LoRA) | Later |
| 6 | Multi-LoRA inference | Later |

## Lesson by lesson

### Lesson 1: Text Generation (prefill, decode, KV cache)

Notebook: [`lesson1_text_generation.ipynb`](lesson1_text_generation.ipynb)

**Idea.** A decoder-only LLM such as GPT-2 makes **one token at a time**. It reads the text and scores all 50,257 words in its vocabulary (the **logits**). We pick the top one (greedy decoding), append it, and run again. This loop is called **autoregressive** generation.

![One token at a time](images/l1_autoregressive.png)

**The waste.** Without a cache, every step re-reads the whole sequence, so it recomputes the attention **keys (k)** and **values (v)** for tokens it has already seen. Attention is the biggest cost in a transformer, and the k and v matrices grow with the length of the text.

**The fix: KV cache.** Store each token's k and v the first time they are computed. Generation then splits into two phases:

| Phase | What goes in | Limited by | Sets |
|---|---|---|---|
| **Prefill** | the whole prompt, all at once | compute (big matrix math) | **TTFT** |
| **Decode** | only the newest token, plus the cached k and v | memory bandwidth (read all weights for 1 token) | **TPOT** |

![KV cache prefill](images/l1_kv_prefill.png)
![KV cache decode](images/l1_kv_decode.png)

**My result** (Colab CPU, 10 tokens, prompt "The quick brown fox jumped over the"):

| | No cache | KV cache |
|---|---|---|
| Total time | **1.11 s** | **0.48 s** (about 2.3x faster) |
| Output | " fence and ran to the other side of the fence" | same words |

The first token takes about the same time either way (about 100 ms), because that is prefill. After that, the cached run drops to about 40 ms per token and **stays flat**, while the uncached run keeps creeping up.

![My Lesson 1 timing](images/l1_result_cache_vs_no_cache.png)

**Trade-off.** The cache costs memory, and it grows with every token and every user. That is why serving systems such as vLLM (PagedAttention) work hard to manage it.

---

### Lesson 2: Batching

Notebook: [`lesson2_batching.ipynb`](lesson2_batching.ipynb)

**Idea.** Put several prompts into **one tensor** and run one forward pass for all of them. During decode the GPU mostly waits on memory, so extra prompts are almost free at first.

**What it takes:**
- **Left padding:** short prompts are padded on the left so that every row ends at the same edge, where new tokens are added.
- **Attention mask:** 0 for padding, so the model ignores it.
- **Position ids:** count only real tokens, so each prompt still starts at position 0.
- **`argmax(dim=1)`:** one next token per prompt, without mixing rows.

![Left padding](images/l2_left_padding.png)

**Throughput vs latency.** The same three requests are handled two ways (course example numbers):

![Throughput vs latency](images/l2_throughput_vs_latency.png)

| | A. One at a time | B. Wait, then batch |
|---|---|---|
| Per-request time | 1.0 s, 1.2 s, 1.4 s | 2.4 s, 1.6 s, 1.0 s |
| **Avg latency** | **1.2 s/request** | **1.67 s/request** (worse) |
| **Throughput** | **1 request/s** | **1.25 requests/s** (better) |

Batching makes the early users wait (idle) until the batch is full, so average latency goes up. All three requests then run together and finish sooner overall, so throughput goes up. You can't get the best of both, which is the trade-off this lesson is about.

**My result:** _to fill in after my Colab run (batch sizes 1 to 128: throughput in tok/s and latency in ms per step)._

| Batch size | Throughput (tok/s) | Latency (ms/step) |
|---|---|---|
| 1 | | |
| 8 | | |
| 32 | | |
| 128 | | |

**Limit.** In a static batch, everyone waits for the longest request, and new requests can't join until the batch finishes. Lesson 3 fixes this.

---

### Lesson 3: Continuous Batching

Notebook: [`lesson3_continuous_batching.ipynb`](lesson3_continuous_batching.ipynb)

**Idea.** Every token step is independent, so the batch can change after **every step**. A finished request leaves, and a waiting request takes its slot. The result is the throughput of batching without short requests waiting on long ones.

![Three ways to serve the same 3 requests](images/l3_three_way_timeline.png)

| | Avg latency | Throughput |
|---|---|---|
| One at a time | 1.2 s/request | 1 request/s |
| Synchronous batching | 1.67 s/request (worse) | 1.25 requests/s |
| **Continuous batching** | **1.17 s/request (best)** | **1.25 requests/s** |

![Static vs continuous batching](images/l3_static_vs_continuous.png)

**The loop.** The helpers `init_batch`, `generate_next_token`, `merge_batches` and `filter_batch` are written from scratch in the notebook:

![Continuous batching loop](images/l3_loop.png)

**Merging** a newly prefilled batch into the running one (left-pad, then stack), and **filtering** finished rows (drop, then trim padding):

![merge_batches](images/l3_merge.png)
![filter_batch](images/l3_filter.png)

**Experiment.** 32 requests with batch size 8. In each group of 8, one request wants 100 tokens and seven want 10, which is the worst case for static batching.

| | Static batching | Continuous batching |
|---|---|---|
| Reference run (CPU) | about 71 s | about 21 s |
| My run | _to fill in_ | _to fill in_ |

**Why it matters.** Continuous batching is what lets servers keep throughput high and per-token latency low, and it makes **token streaming** possible.

---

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

## Credits

These notebooks follow the DeepLearning.AI short course [Efficiently Serving LLMs](https://www.deeplearning.ai/short-courses/efficiently-serving-llms/), built with Predibase and taught by Travis Addair. The notes, diagrams and experiments here are our own versions for learning.
