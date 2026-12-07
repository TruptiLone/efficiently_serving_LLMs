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

**Production chapter:** [`vllm_production_benchmark.ipynb`](vllm_production_benchmark.ipynb), the same ideas on a real vLLM server on a GPU, measured under load.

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
| My run: total time | 100.65 s | **19.33 s (5.2x faster)** |
| My run: avg latency per request | 72.02 s | **6.66 s (10.8x lower)** |
| My run: requests/s | 0.32 | **1.66** |
| My run: useful tokens/s | 6.8 | **35.2** |

In static batching, each group waits for its one 100-token request, so the seven short requests sit idle. In continuous batching, they finish and leave, and new requests take their slots right away. That is why the average latency drops even more than the total time.

**Three of the 32 requests, step by step.** Every request uses the same 7-token prompt, *"The quick brown fox jumped over the"*. Only the number of tokens each request asks for changes:

| Request | Prompt | Asks for | Static batching | Continuous batching | Output |
|---|---|---|---|---|---|
| #1 | "The quick brown fox jumped over the" | 100 tokens | prefill with its group of 8, then 100 decode steps | prefill, then 100 decode steps; leaves at step 100 | "...fence and ran to the other side of the fence. He was about to run when he saw the fox. He ran to the other side of the fence..." (repeats) |
| #2 | "The quick brown fox jumped over the" | 10 tokens | done after 10 steps, but **stays in the batch until step 100**, because #1 is still running | **leaves after step 10**; request #9 from the queue takes its slot | "...fence and ran to the other side of the fence" |
| #3 | "The quick brown fox jumped over the" | 10 tokens | same as #2: waits 90 extra steps | same as #2: leaves after step 10; request #10 takes its slot | "...fence and ran to the other side of the fence" |

How each request is processed:

1. **Tokenize** the prompt into 7 tokens. Prompts are left-padded to the same length when batched (Lesson 2).
2. **Prefill:** one forward pass over the prompt fills the KV cache and gives the first new token (" fence").
3. **Decode:** each step feeds only the last token and reuses the KV cache (Lesson 1).
4. **Static batching** keeps all 8 rows until the longest one finishes.
5. **Continuous batching** runs `filter_batch` after every step to remove finished rows, and `merge_batches` to add waiting requests.

#2 and #3 get the same 10 tokens either way. Static batching keeps generating past them and throws that extra work away. What changes is **when they get their answer**: after 10 steps instead of 100.

**Why it matters.** Continuous batching is what lets servers keep throughput high and per-token latency low, and it makes **token streaming** possible.

---

## Production chapter: vLLM benchmark

Notebook: [`vllm_production_benchmark.ipynb`](vllm_production_benchmark.ipynb) ([open in Colab](https://colab.research.google.com/github/TruptiLone/efficiently_serving_LLMs/blob/main/vllm_production_benchmark.ipynb)). It runs on a Colab T4 GPU and keeps the outputs of a real run.

Lessons 1 to 3 build the ideas by hand on GPT-2. This chapter serves **Qwen2.5-1.5B-Instruct** with **vLLM 0.19.0** (fp16, Tesla T4) as an OpenAI-compatible server. It then measures the server with 1, 4, 8, 16 and 32 users at a time, using 512 tokens in and 128 out.

![What runs where](images/vllm_stack.png)

**Are we using the GPU and the KV cache?** Yes. The startup log shows how vLLM split the memory it was allowed to use (85% of the T4's 15 GiB):

| Item | Memory |
|---|---|
| model weights | 2.89 GiB |
| CUDA graphs | about 0.8 GiB |
| **KV cache** | **8.88 GiB = 332,592 tokens** |

- That is 28 KiB per token: 2 (K and V) × 28 layers × 2 KV heads × 128 × 2 bytes.
- The cache has room for about 162 full 2,048-token requests.
- Our test used only about 6% of it, even at 32 users.
- vLLM stores the KV cache in 16-token blocks (PagedAttention) instead of the padded tensors we built in Lessons 2 and 3:

![Hand-built cache vs PagedAttention](images/vllm_paged_attention.png)

**Results**

| Users | TTFT p50 | TPOT p50 | Output tok/s |
|---|---|---|---|
| 1 | 93 ms | 18.0 ms | 53 |
| 4 | 69 ms | 16.8 ms | 232 |
| 8 | 363 ms | 18.5 ms | 194 (one-off stall, p99 TTFT 10.8 s) |
| 16 | 229 ms | 19.9 ms | 657 |
| 32 | 546 ms | 30.8 ms | 860 |
| 32, `--max-num-seqs 8` | 8,798 ms | 20.5 ms | 356 |

![Results by concurrency](images/vllm_results.png)

**What the results show**

- **Batching is nearly free during decode.** Decode is memory-bound: every step reads all the weights. So 32 users gave 16× the throughput for only 1.7× slower tokens.
- **TTFT suffers first under load.** It went from 93 to 546 ms (p99 1.7 s), because new prompts compete for prefill.
- **TTFT is queueing.** We capped the engine at 8 sequences and sent 32 users:
  - TPOT stayed at about 20 ms;
  - TTFT jumped to 8.8 s;
  - this matches Little's law almost exactly.

![Queueing test](images/vllm_queueing.png)

- **KV memory sets the concurrency ceiling at scale.** It was not reached here. With longer contexts or bigger models it would be, and the server would then look like the capped run: healthy TPOT, long waits for the first token.

## How to run

1. Open a notebook in Google Colab.
2. Run the first cell to install packages (`torch`, `transformers`, `matplotlib`, `numpy`).
3. A CPU runtime is fine. No Hugging Face token is needed for `gpt2`.

## Credits

These notebooks follow the DeepLearning.AI short course [Efficiently Serving LLMs](https://www.deeplearning.ai/short-courses/efficiently-serving-llms/), built with Predibase and taught by Travis Addair. The notes, diagrams and experiments here are our own versions for learning.
