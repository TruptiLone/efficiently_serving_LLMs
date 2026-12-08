# Efficiently Serving LLMs

Calling a hosted LLM API is the easy way to start. Once a team wants to run an open-source or fine-tuned model itself, it has to **serve** that model. A model wrapped in a simple web server handles one request at a time, so most users just wait, even on a strong GPU.

This repo rebuilds, step by step, the ideas that real serving systems use to fix this:

- **Lessons 1 to 3** build the ideas by hand on GPT-2.
- **The production chapter** measures them on a real vLLM server on a GPU.

<p align="center"><img src="images/overview_journey.png" width="860" alt="What we built, chapter by chapter"></p>

## At a glance

| Chapter | Goal | What we did | Headline result | Open |
|---|---|---|---|---|
| **1. Text generation** | Make each new token cheap | Generated tokens one at a time, then added a KV cache | **1.11 s → 0.48 s** for 10 tokens (2.3x) | [Notebook](lesson1_text_generation.ipynb) · [Colab](https://colab.research.google.com/github/TruptiLone/efficiently_serving_LLMs/blob/main/lesson1_text_generation.ipynb) |
| **2. Batching** | Serve many prompts at once | Padded prompts into one tensor and measured batch sizes 1 to 128 | Throughput up, latency per user up | [Notebook](lesson2_batching.ipynb) · [Colab](https://colab.research.google.com/github/TruptiLone/efficiently_serving_LLMs/blob/main/lesson2_batching.ipynb) |
| **3. Continuous batching** | Stop short requests waiting on long ones | Let requests join and leave the batch at every step | **100.6 s → 19.3 s** (5.2x), average wait **10.8x lower** | [Notebook](lesson3_continuous_batching.ipynb) · [Colab](https://colab.research.google.com/github/TruptiLone/efficiently_serving_LLMs/blob/main/lesson3_continuous_batching.ipynb) |
| **Production: vLLM** | See it all on a real GPU server | Served Qwen2.5-1.5B on a T4 and tested it with 1 to 32 users at once | **53 → 860 tok/s** (16x), per-token time only 1.7x slower | [Notebook](vllm_production_benchmark.ipynb) · [Colab](https://colab.research.google.com/github/TruptiLone/efficiently_serving_LLMs/blob/main/vllm_production_benchmark.ipynb) |

**Two numbers decide everything:**

- **Latency** is how long one user waits. It has two parts:
  - **TTFT** (time to first token) is mostly prefill.
  - **TPOT** (time per output token) is mostly decode.
- **Throughput** is how many tokens per second the server produces for all users together.

Every technique here trades one against the other.

---

## Lesson 1 · Text generation and the KV cache

**Goal:** understand how an LLM writes text, and why the first token is slow and the rest can be fast.

**What we did in the notebook:**

1. Loaded GPT-2 and tokenized the prompt *"The quick brown fox jumped over the"*.
2. Ran one forward pass and got scores (logits) for all 50,257 tokens. We picked the top one, " fence" (greedy decoding).
3. Put that in a loop to generate 10 tokens and timed every step **without** a cache.
4. Kept each token's attention keys and values (the **KV cache**), passed them back every step, and timed it again.

<p align="center"><img src="images/l1_autoregressive.png" width="720" alt="One token at a time"></p>

**Prefill and decode.**

- **Prefill** reads the whole prompt once and fills the cache. It is compute-bound and sets **TTFT**.
- **Decode** feeds only the newest token and reuses the cache. It is memory-bound and sets **TPOT**.

<p align="center">
  <img src="images/l1_kv_prefill.png" width="49%" alt="Prefill">
  <img src="images/l1_kv_decode.png" width="49%" alt="Decode">
</p>

**Result** (Colab CPU, 10 tokens):

| | No cache | KV cache |
|---|---|---|
| Total time | 1.11 s | **0.48 s** |
| Speed-up | | **2.3x** |
| Output | " fence and ran to the other side of the fence" | same |

- The first token takes about 100 ms either way, because that step is prefill.
- After that, cached steps stay flat at about 40 ms each.
- Uncached steps keep getting slower as the text grows.

<p align="center"><img src="images/l1_result_cache_vs_no_cache.png" width="460" alt="Lesson 1 timing: no cache vs KV cache"></p>

**Takeaway:** the KV cache saves compute but costs memory, and that memory grows with every token and every user. Managing it is what serving systems are about.

---

## Lesson 2 · Batching

**Goal:** serve several prompts in one forward pass, and measure what that does to throughput and latency.

**What we did in the notebook:**

1. Put 3 prompts of different lengths into one tensor using **left padding**, so every row ends where new tokens are added.
2. Built the **attention mask** (ignore padding) and **position ids** (count only real tokens).
3. Generated tokens for the whole batch with the KV cache from Lesson 1.
4. Measured batch sizes from 1 to 128: throughput (tokens/s) against latency (time per step).

<p align="center"><img src="images/l2_left_padding.png" width="620" alt="Left padding"></p>

**The trade-off** (course example with 3 requests):

<p align="center"><img src="images/l2_throughput_vs_latency.png" width="640" alt="Throughput vs latency"></p>

| | One at a time | Wait, then batch |
|---|---|---|
| Average latency | **1.2 s** | 1.67 s (worse) |
| Throughput | 1 request/s | **1.25 requests/s** (better) |

Batching makes early users wait until the batch is full, so average latency goes up. All the requests then run together, so throughput goes up.

**My result:** _to be added after my Colab run._

| Batch size | 1 | 8 | 32 | 128 |
|---|---|---|---|---|
| Throughput (tok/s) | | | | |
| Latency (ms/step) | | | | |

**Takeaway:** in a static batch, everyone waits for the longest request, and new requests can't join until the batch ends. Lesson 3 fixes this.

---

## Lesson 3 · Continuous batching

**Goal:** keep the throughput of batching without making short requests wait for long ones.

### No batching vs synchronous batching vs continuous batching

<p align="center"><img src="images/l3_three_way_timeline.png" width="720" alt="Three ways to serve the same requests"></p>

| Approach | How it works | Avg latency | Throughput |
|---|---|---|---|
| **No batching** | one request at a time | 1.2 s | 1 request/s |
| **Synchronous batching** | wait for a full batch, run it to the end | 1.67 s (worse) | 1.25 requests/s |
| **Continuous batching** | requests join and leave at every step | **1.17 s (best)** | **1.25 requests/s** |

*(Course example with 3 requests. Our own measurement is below.)*

**What we did in the notebook:**

1. Built a queue of **32 requests** with batch size 8. In each group of 8, one request wants 100 tokens and seven want 10. This is the worst case for synchronous batching.
2. Ran it with **synchronous batching** (Lesson 2's code) as the baseline.
3. Wrote four helpers from scratch:
   - `init_batch` tokenizes and pads new requests;
   - `generate_next_token` runs one step;
   - `merge_batches` adds new requests to the running batch;
   - `filter_batch` removes finished requests.
4. Ran the same queue with **continuous batching** and compared the two.

<p align="center"><img src="images/l3_loop.png" width="720" alt="Continuous batching loop"></p>

**My result** (Colab CPU, 32 requests):

<p align="center"><img src="images/l3_result_my_run.png" width="760" alt="Synchronous vs continuous: my run"></p>

| | Synchronous batching | Continuous batching |
|---|---|---|
| Total time | 100.65 s | **19.33 s (5.2x faster)** |
| Average latency per request | 72.02 s | **6.66 s (10.8x lower)** |
| Requests/s | 0.32 | **1.66** |
| Useful tokens/s | 6.8 | **35.2** |

How to read the right-hand chart:

- With synchronous batching, requests finish in 4 big steps. Each group of 8 waits for its one long request.
- With continuous batching, short requests finish and leave within seconds, and queued requests take their slots right away.

### When is each style the right choice?

| | Best when | Why | Weak spot |
|---|---|---|---|
| **No batching** | Very low traffic, one user at a time | No waiting for anyone else, so a single request gets the lowest latency | Wastes the GPU, so throughput is poor |
| **Synchronous (static) batching** | Offline jobs where every input exists up front: scoring a dataset, nightly summaries, evals. Also fixed-size models such as classifiers. | Full batches use the GPU well, and the code is simple | Early arrivals wait for the batch to fill, and the batch waits for its longest output |
| **Continuous batching** | Live LLM serving with many users arriving at random times: chat, APIs, agents | Requests join and leave at every token step, so slots never sit idle. Best throughput *and* latency. | Needs a smarter scheduler and KV memory management (PagedAttention), plus short prefill pauses |

**Key insight:** LLM outputs differ in length (10 tokens vs 500). Static batching waits for the slowest request. Continuous batching frees that slot as soon as a request finishes. That is why vLLM, SGLang and TGI all use continuous batching.

**Why continuous batching pauses briefly:**

- A GPU step can only prefill the prompts that are **present at that moment**.
- Synchronous batching waits until every prompt has arrived, so all prompts prefill together in one step. The cost was paid earlier, as idle waiting.
- Continuous batching starts each prompt as soon as it arrives. So a newcomer's prefill takes a step, and the running requests wait for that one step.
- This gives continuous batching a much lower TTFT at the cost of a small bump in TPOT.
- Chunked prefill (used in vLLM) mixes the newcomer's prefill into the same step as everyone's decode, so the pause mostly disappears.

**Link to classic model serving:**

- Triton's dynamic batching is like a small synchronous batch with a time limit.
- It suits a classifier, because every request takes the same single step.
- In my Triton project it lost at 1 user and won at 8 users (+40% throughput). That is the same trade-off.

<details>
<summary><b>Three of the 32 requests, step by step</b></summary>

Every request uses the same 7-token prompt, *"The quick brown fox jumped over the"*. Only the number of tokens each one asks for changes.

| Request | Asks for | Synchronous batching | Continuous batching | Output |
|---|---|---|---|---|
| #1 | 100 tokens | prefill with its group of 8, then 100 decode steps | same; leaves at step 100 | "...fence and ran to the other side of the fence. He was about to run when he saw the fox..." |
| #2 | 10 tokens | done after 10 steps, but **stays in the batch until step 100** | **leaves after step 10**; request #9 takes its slot | "...fence and ran to the other side of the fence" |
| #3 | 10 tokens | same as #2: waits 90 extra steps | same as #2; request #10 takes its slot | "...fence and ran to the other side of the fence" |

How each request is processed:

1. **Tokenize** the prompt and left-pad it to match its batch (Lesson 2).
2. **Prefill** fills the KV cache and gives the first token, " fence".
3. **Decode** feeds only the last token each step (Lesson 1).
4. **Continuous batching** then runs `filter_batch` and `merge_batches` after every step.

Requests #2 and #3 get the same text either way. What changes is **when** they get it: after 10 steps instead of 100.
</details>

<details>
<summary><b>How merge and filter work on the KV cache</b></summary>

<p align="center">
  <img src="images/l3_merge.png" width="49%" alt="merge_batches">
  <img src="images/l3_filter.png" width="49%" alt="filter_batch">
</p>

- **Merge** left-pads the new batch's mask and KV cache to the same length, then stacks the two batches.
- **Filter** drops finished rows, then trims padding columns that no row uses any more.
</details>

**Takeaway:** continuous batching gives the throughput of batching *and* low waiting time. It is also what makes token streaming possible. Every modern serving engine is built around it.

---

## Production chapter · vLLM concurrency benchmark

**Goal:** see the same ideas in a real inference server on a real GPU, and measure what happens to each user and to the whole server as more users arrive.

**What we did, in a nutshell:**

1. Started **vLLM 0.19.0** as an OpenAI-compatible server with **Qwen2.5-1.5B-Instruct** in fp16 on a **Tesla T4** (Colab).
2. Read the startup log to see how GPU memory was split between the weights, CUDA graphs and the KV cache.
3. Sent one request by hand as a sanity check.
4. Used `vllm bench serve` to load the server with **1, 4, 8, 16 and 32 users at once**, each sending 512 tokens and getting 128 back. We recorded TTFT, TPOT and throughput.
5. Capped the server at 8 running requests and sent 32 users, to prove that a long TTFT means requests are waiting in a queue.

<p align="center"><img src="images/vllm_stack.png" width="760" alt="What runs where"></p>

**Are we using the GPU and the KV cache? Yes.** vLLM may use 85% of the T4's 15 GiB. It split that memory like this:

| Weights | CUDA graphs | **KV cache** |
|---|---|---|
| 2.89 GiB | about 0.8 GiB | **8.88 GiB = 332,592 tokens** |

- That is 28 KiB per token, enough for about 162 full 2,048-token requests.
- Our test used only about 6% of it at 32 users.
- vLLM stores the cache in 16-token blocks (**PagedAttention**) instead of the padded tensors we built in Lessons 2 and 3.

<details>
<summary><b>Our hand-built cache vs PagedAttention</b></summary>
<p align="center"><img src="images/vllm_paged_attention.png" width="760" alt="Hand-built cache vs PagedAttention"></p>
</details>

**Results:**

<p align="center"><img src="images/vllm_results.png" width="860" alt="Results by concurrency"></p>

| Users at once | TTFT p50 | TPOT p50 | Output tok/s |
|---|---|---|---|
| 1 | 93 ms | 18.0 ms | 53 |
| 4 | 69 ms | 16.8 ms | 232 |
| 8 | 363 ms | 18.5 ms | 194 *(one-off stall, rerun)* |
| 16 | 229 ms | 19.9 ms | 657 |
| 32 | 546 ms | 30.8 ms | **860** |
| 32, capped at 8 running | **8,798 ms** | 20.5 ms | 356 |

<p align="center"><img src="images/vllm_queueing.png" width="720" alt="Queueing test"></p>

**The takeaway:** per-token speed barely changed, but time to first token exploded. So the delay was time spent in line, not compute. That's why vLLM packs in as many requests as KV-cache memory allows. The memory sets the batch size, and the batch size sets the queue.

**What the results show:**

- **Batching is nearly free during decode.** Each step reads all the weights whether it serves 1 user or 32. So 32 users gave **16x the throughput** while each token got only **1.7x slower**.
- **TTFT suffers first.** It went from 93 to 546 ms, because new prompts compete with each other for prefill.
- **A long TTFT means queueing.** With only 8 requests allowed to run at once, TPOT stayed at about 20 ms but TTFT jumped to 8.8 s. Little's law predicts this almost exactly.
- **KV memory sets the ceiling at scale.** We did not reach it here. With long contexts or big models we would, and the server would then behave like the capped run.

---

## Coming later

Lesson 4 Quantization · Lesson 5 LoRA · Lesson 6 Multi-LoRA inference

## How to run

- **Lessons 1 to 3:** open the notebook in Colab with the links above. A CPU runtime is fine, and no Hugging Face token is needed for `gpt2`. The first cell installs the packages.
- **vLLM chapter:** pick **Runtime > Change runtime type > T4 GPU** *before* installing. Then follow the steps in the notebook. It takes about 20 to 30 minutes.

## Credits

These notebooks follow the DeepLearning.AI short course [Efficiently Serving LLMs](https://www.deeplearning.ai/short-courses/efficiently-serving-llms/), built with Predibase and taught by Travis Addair. The notes, diagrams and experiments here are our own versions for learning.

