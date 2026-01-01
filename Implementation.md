Large Language Models are insanely good today. Every other day, we have a new LLM from a different lab achieving State-Of-The-Art Models. Most of these models are really good, but at the heart of it, 80% of all LLMs are at its core Transformer Models. In this article, I wanted to go through how I was able to implement GPT-2 124M from research papers Like Language Models are Unsupervised Multitask Learners, Language Models are Few-Shot Learners and Attention is all you need.

### Before we start:

This article will mainly cover transformer architecture, tokenization, pretraining, since these were written purely in pytorch, without using the transformers module from huggingface. I’ll also talk about some evals that I did with HellaSwag.

I did use the Transformers module to perform SFT with LoRA using UltraChat 200k, to make it perform similar to ChatGPT, performed quantization on the models using Llama.cpp, but I’ll discuss these in another article since these are for another day.

I used an A100 and an 8xA100 GPU instance with a filesystem from Lambda.

This setup roughly cost me $80.

You can try running this model on Llama.cpp or on your phone using Pocketpal by importing the weights from hugging face.

The main purpose of this article is to go through the way transformers are built and how large language models are trained.

Check out the code here:

* [Github Repo](https://github.com/ShrithikShahapure/GPT)
    
* [Hugging Face Repo](https://huggingface.co/svshrithik12/GPT2)
    

## Data Preparation – BPE Tokenization with GPT‑2’s Vocab

When you train a GPT-style language model, you don’t feed it raw text. You feed it token IDs — integers produced by a tokenizer (like GPT-2 BPE). And because datasets like FineWeb-Edu are huge, you don’t want to keep everything in memory or store it in one massive file. You want to stream it, tokenize it, and write it out in manageable chunks.

Tokenizers need their own training and can be a whole seperate article, so I’ll try to keep this high level.

For my implementation, since I was trying to implement GPT-2, I chose to use tiktoken. This is a tokenization library that is developed and maintained by OpenAI, written in rust. It’s also one of the easier tokenizers to get started with.

We’ll define each shard to be a 100M tokens. The dataset will be loaded loaded into a variable, along with the encode and eot token, which indicates the end of a document.

`enc = tiktoken.get_encoding(”gpt2”)`

`eot = enc._special_tokens[’<|endoftext|>’]`

We’ll take advantage of multiprocessing on our CPU to build these shards. Ideally, we’ll use 50% of our existing processors to not max out the system. We’ll create an empty numpy array as a shard of size 100M. We’ll also add token\_count as a counter for the shard.

In each process, we now let’s begin the shard loop.

`pool.imap()` applies `tokenize()` to documents in parallel and gets token arrays back to the main process.

`chunksize=16` reduces overhead by batching work sent to each worker.

Note: The main process will be doing the packing and writing. The workers will only tokenize the data.

For each given loop, we will have 2 cases:

* If the doc fits the current shard.
    
* If the doc does not fit the current shard.
    

If the Doc fits the shard, we update the current shard with the tokens and increase the counter by the length of the tokens.

If it does not fit the shard, we’ll split the document across shard boundaries and then start the next shard with the leftover part. Using a function called write\_datafile , we save each shard to a .npy file (simple, fast to load) and save it to our folder.

The names would look something like this:

* `edufineweb_val_000000.npy`(first shard reserved for validation)
    
* `edufineweb_train_000001.npy`
    
* `edufineweb_train_000002.npy`
    

Note: The first shard is set for evaluation.

We also have a third case too. At the end, if we have an incomplete shard, we save it too.

## Building the GPT‑2 Model from Scratch

Let’s understand the model. GPT is at it’s core a transformer model, introduced by Google in the paper: Attention is all you need.

GPT-2 is a decoder-only Transformer: a stack of identical blocks, each block containing:

`LayerNorm → causal self-attention → residual add`

`LayerNorm → MLP feed-forward → residual add`

At the top: a final LayerNorm and a linear head to produce logits over the vocabulary.

Mental diagram (flowchart): token IDs → token embeddings + positional embeddings → (Block × N) → logits → softmax → next token

This repo uses pre-layernorm blocks (normalize before the sublayer), which is typically more stable for deeper stacks. Hugging Face

### Code Structure ([train-model.py](http://train-model.py))

Everything lives in one main file: model definition + optimizer config + training loop. Hugging Face

`GPTConfig`: holds hyperparameters such as block\_size, vocab\_size, n\_layer, n\_head, n\_embd. Training overrides vocab size to 50304 (a padding-friendly choice) and uses a context length of 1024 tokens. Hugging Face

![](https://cdn.hashnode.com/res/hashnode/image/upload/v1767302021000/38e03ac3-c62c-4fc9-bb8c-d983c7d2c75f.png align="center")

---

## Notation + shapes

* Batch size: (B)
    
* Sequence length (context): (T) (your `block_size = 1024`)
    
* Vocab size: (V) (you train with `vocab_size=50304`)
    
* Embedding width: (C) (your `n_embd=768`)
    
* Number of heads: (H) (your `n_head=12`)
    
* Per-head dim: (d = C/H = 64)
    

---

## 1) Embeddings: token + position

### Token embedding (wte)

You have an embedding matrix:

WE∈RV×C Lookup gives: E=WE\[idx\]∈RB×T×C

### Positional embedding (wpe)

You also have:

WP∈RTmax×C with positions: p=\[0,1,…,T−1\] so: P=WP\[p\]∈RT×C

### Combine

Your code does:

```python
x = tok_emb + pos_emb
```

Math:

**Intuition:** token embeddings carry “what word/piece is this,” positional embeddings carry “where is it in the sequence.”

---

## 2) LayerNorm (LN): what it actually computes

You’re using PyTorch `nn.LayerNorm(C)` inside each block and at the end.

Given a vector `u` , LN computes:

μ=1C∑i=1Cui,σ2=1C∑i=1C(ui−μ)2 LN(u)=γ⊙u−μσ2+ϵ+β

### Why LN matters here

* Keeps activations in a stable range.
    
* Makes optimization easier, especially with deep residual stacks.
    
* In your design, LN is applied *before* sublayers (pre-norm), which is typically more stable than post-norm.
    

---

## 3) The Transformer Block (pre-norm residual)

Your `Block.forward`:

```python
x = x + self.attn(self.ln_1(x))
x = x + self.mlp(self.ln_2(x))
```

Math:

x=x+Attn(LN1(x)) xout=x+MLP(LN2(x))

**Key idea:** residual connections mean each sublayer learns a *delta update* to the representation.

---

## 4) Multi-Head Causal Self-Attention (the core)

This is the heart of GPT.

### Step A — QKV projection (your fused `c_attn`)

Your code:

```python
qkv = self.c_attn(x)  # (B,T,3C)
q, k, v = qkv.split(C, dim=2)
```

Math: with one big matrix:

$$W_{qkv} \in \mathbb{R}^{C \times 3C},\quad b_{qkv}\in\mathbb{R}^{3C} $$ $$ [Q, K, V] = xW_{qkv} + b_{qkv} $$ where: $$ Q,K,V \in \mathbb{R}^{B\times T\times C}$$

### Step B — reshape into heads

You reshape into:

$$Q \rightarrow \mathbb{R}^{B\times H\times T\times d} $$ (and same for $(K, V)$).$$$$

### Step C — scaled dot-product attention

For each head :

$$A_h = \frac{Q_hK_h^\top}{\sqrt{d}} \quad\in\mathbb{R}^{B\times T\times T} $$$$$$

### Step D — causal mask (the “GPT can’t peek” rule)

Causal mask sets logits for future positions :

$$(A_h)_{t,j} = -\infty \quad \text{if } j>t $$$$$$

### Step E — softmax to get attention weights

$$P_h = \text{softmax}(A_h) $$ Each row sums to 1 and is a distribution over “which earlier tokens to attend to”.$$$$

### Step F — weighted sum of values

$$Y_h = P_hV_h \quad\in\mathbb{R}^{B\times T\times d}$$

### Step G — concat heads + output projection (`c_proj`)

Concat all heads:

$$Y = \text{Concat}(Y_1,\dots,Y_H)\in\mathbb{R}^{B\times T\times C} $$ Then output projection: $$$$

 $$ \text{AttnOut} = YW_o + b_o $$ where: $$ W_o \in \mathbb{R}^{C\times C} $$$$$$

This matches your code:

```python
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
y = self.c_proj(y)
```

**Intuition:** attention builds a *content-based* mixing of previous tokens (plus their positions), which is how the model creates context-aware representations.

---

## 5) The MLP (feed-forward network)

Your MLP is the classic GPT-2 FFN: expand → GELU → project back.

Code:

```python
x = self.c_fc(x)     # C -> 4C
x = self.gelu(x)
x = self.c_proj(x)   # 4C -> C
```

Math:

MLP(x)=W2;ϕ(W1x+b1)+b2 where: W1∈RC×4C W2∈R4C×C ϕ$isGELU

### GELU formula (common approximation)

Exact GELU:

GELU(z)=z⋅Φ(z) where Φ is the standard normal CDF.

Approx version (what your code uses: `approximate='tanh'`):

**What MLP does:** it’s the “compute” part of the Transformer — attention mixes information across time, MLP nonlinearly transforms it per token.

---

## 6) Final LayerNorm + LM head (and weight tying)

After all blocks:

Then logits:

logits=xLWU where WU∈RC×V

In your code:

```python
logits = self.lm_head(x)
```

### Weight tying

You do:

```python
self.transformer.wte.weight = self.lm_head.weight
```

So:

Meaning the same matrix used to embed tokens is reused to score tokens.

**Why it’s good:**

* fewer parameters
    
* often slightly better perplexity
    
* encourages “encoding space” and “decoding space” to align
    

---

## 7) Training objective (next-token prediction)

You compute cross-entropy over the flattened batch/time dimensions:

Where:

This matches:

```python
loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))
```

---

## 8) Initialization (your “NANOGPT\_SCALE\_INIT” detail)

You initialize linear/embedding weights with a normal distribution:

* Base std: 0.02
    
* For certain projection layers (`c_proj` in attn + mlp), you scale std by:
    
* (2L)−1/2 where L=n\_layer
    

So effectively:

$$\sigma = 0.02\cdot (2L)^{-1/2}$$

**Why this matters:** in deep residual networks, output projections sit on the residual path; scaling them helps keep variance from exploding across layers.

---

## Pretraining the Transformer

### Training Setup

Pretraining is launched directly on the pre-tokenized shards. The project is DDP-friendly and shows an 8-GPU torchrun command (A100-class training was used in the reference setup). Hugging Face

I designed the training loop around a global token budget per optimizer step, not “batch size” in the usual sense.

Token-budgeted batch

Let:

* micro-batch tokens per GPU = B\*T
    
* World Size = `R`
    
* grad accumulation steps = `M`
    

Then:

$$\text{tokens per optimizer step} = B \cdot T \cdot R \cdot M$$

In my script:

`total_batch_size = 524288 B = 64 T = 1024 grad_accum_steps = total_batch_size // (B T ddp_world_size)`

So:

On 8 GPUs: `M` = `1`

On 1 GPU: `M` = `8`

Same effective batch, different hardware.

Why divide loss by `grad_accum_steps`?

Your goal is the mean loss across all micro-steps:

$$L = \frac{1}{M} \sum_{m=1}^{M} \ell_m$$

`loss = loss / grad_accum_steps loss.backward()`

Avoiding DDP sync overhead during accumulation

DDP all-reduces gradients every backward by default. During accumulation, that’s wasted. You only need sync on the final micro-step.

Code ([train-model.py](http://train-model.py))

`if ddp: model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)`

Shard-based streaming across ranks

Each rank starts at a different offset:

$$\text{pos}(r) = r \cdot (B \cdot T)$$

and jumps forward by B . T . R , so GPUs read disjoint windows.

`self.current_position = self.B self.T self.process_rank self.current_position += B T self.num_processes`

### LR Schedule: Warmup + Cosine Decay (Math + Code)

You implement:

* linear warmup
    
* cosine decay down to 10% of max LR
    

Warmup:

$$
\text{lr}(t) = \text{max_lr} \cdot \frac{t+1}{\text{warmup_steps}}
$$

Cosine decay:

$$
\alpha = \frac{t -  \text{warmup_steps}}{\text{maxsteps} - \text{warmupsteps}}
$$

$$\text{lr}(t) = \text{min_lr} + \frac{1}{2}(1+\cos(\pi \alpha))(\text{max_lr}-\text{min\_lr})$$

```python
max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 715
max_steps = 19073

def get_lr(it):
    if it < warmup_steps:
        return max_lr * (it+1) / warmup_steps
    if it > max_steps:
        return min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)
```

### HellaSwag Evaluation

HellaSwag is a commonsense multiple-choice benchmark: each example has a context and 4 candidate endings; the model must pick the most likely completion.

Instead of sampling text, evaluation is done by loss comparison:

Concatenate context + each candidate ending

Compute the average NLL on the ending tokens

Pick the ending with the lowest loss (highest likelihood)

That’s exactly what [evals.py](http://evals.py) implements. Hugging Face

* Checkpoints + Results
    

HellaSwag gives a context + 4 candidate endings. Instead of generating, you score each ending by negative log-likelihood and pick the best.

Build 4 candidate sequences + a mask

We build:

$$s_i = \text{tok}(c \Vert e_i)$$

and a mask m where:

0 for context tokens

1 for ending tokens

Code ([evals.py](http://evals.py))

```python
ctx_tokens = enc.encode(ctx)
for end in endings:
    end_tokens = enc.encode(" " + end)
    tok_rows.append(ctx_tokens + end_tokens)
    mask_rows.append([0]*len(ctx_tokens) + [1]*len(end_tokens))
```

Compute masked next-token loss

For candidate `i`, token-level CE loss:

$$\ell_i[t] = -\log p_\theta(s_i[t+1] \mid s_i[\le t])$$

We only score ending tokens via mask:

$$S_i = \sum_t m_i[t] \cdot \ell_i[t]$$

Length-normalize (important because endings have different lengths):

$$\bar{S}_i = \frac{S_i}{\sum_t m_i[t]}$$

Prediction:

$$\hat{y} = \arg\min_i \bar{S}_i$$

```python
shift_logits = (logits[..., :-1, :]).contiguous()
shift_tokens = (tokens[..., 1:]).contiguous()

flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
flat_shift_tokens = shift_tokens.view(-1)

shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
shift_losses = shift_losses.view(tokens.size(0), -1)

shift_mask = (mask[..., 1:]).contiguous()
masked_shift_losses = shift_losses * shift_mask

sum_loss = masked_shift_losses.sum(dim=1)
avg_loss = sum_loss / shift_mask.sum(dim=1)

pred_norm = avg_loss.argmin().item()
```

Training saves checkpoints and logs, enabling later conversion into Hugging Face format and downstream steps like SFT + quantization. Model size is reported around 0.1B parameters (GPT-2 small scale), which is intentional: big enough to feel “real,” small enough to iterate quickly. Hugging Face.

Using the inference playbook and eval playbook, you can take a look at some of the outputs and loss curves.

![](https://cdn.hashnode.com/res/hashnode/image/upload/v1767301796217/dd4862c1-afd1-4cdc-920b-2484c686f8c0.png align="center")

```plaintext
Hello
- If you want a simple introduction to the basics of a language, you can get it here.
- Learn the basics of language with this step-by-step guide.
- This is a great course for all those who want a basic introduction to the basics of a language.
- You can get the entire lesson in the book.
- You will get a complete reference on all the parts of a language.
- It is an easy to read, easy to understand course.
- You will learn the basics of English from a very beginner level.
- It is an excellent course for all those who want to learn basic English.
- It is very comprehensive.
- This is a great course for those who want to learn to read and write English.
- It is very good for beginners, but beginners can also get it with a simple explanation.
- This course is very comprehensive, and it is a great course for all those who want to learn to
```

## Supervised Fine-Tuning with LoRA

After pretraining, the project demonstrates Supervised Fine-Tuning (SFT) using LoRA (Low-Rank Adaptation). LoRA freezes the base model and injects trainable low-rank matrices into targeted linear layers, learning an update of the form:

$$W = W_0 + BA$$

This is the core trick that makes “fine-tuning a big model” realistic on limited hardware: instead of updating every weight, you learn a small low-rank update and keep the base model frozen.

### LoRA benefits

* **Train a tiny fraction of parameters** (often &lt;1%)
    
* **Lower VRAM usage** (huge win for single-GPU setups)
    
* **Faster iterations** (smaller optimizer state + less compute)
    
* **Base weights stay intact** — adapters are portable and easy to swap between tasks
    

### SFT dataset + running training

In this repo, the fine-tuning step uses a standard Hugging Face SFT pipeline (**Transformers + PEFT**) and writes the resulting **adapter weights** into a dedicated output directory. That means the output is lightweight: you’re saving only the LoRA deltas, not an entire new full checkpoint.

---

## Merging and Exporting the Model

### Merging LoRA (adapter → full model)

Adapters are great for training, but for deployment you usually want a standalone model.

So the next step is **merging LoRA deltas back into the base weights**. The repo includes a merge script that loads the base model + adapter, runs PEFT’s merge utility, and saves a merged checkpoint that no longer requires LoRA logic at inference time.

### Hugging Face format conversion

To make the model usable across tooling, the pipeline exports checkpoints into the Hugging Face layout:

* `config.json`
    
* model weights (safetensors/bin)
    
* tokenizer artifacts
    

This unlocks:

* `AutoModelForCausalLM` loading
    
* easy sharing (Hub upload)
    
* compatibility with downstream conversion tools (including GGUF conversion scripts that expect HF format)
    

### Validation check

After merging, it’s a good idea to rerun [`evals.py`](http://evals.py) to confirm the merged model behaves as expected and didn’t regress in obvious ways.

![](https://cdn.hashnode.com/res/hashnode/image/upload/v1767302827930/4f0e87a0-3bff-4072-9d5f-9620ffb8133a.png align="center")

---

## Quantization to GGUF for llama.cpp

### Why quantize?

Even a ~0.1B model gets bulky in FP16 once you include runtime overhead. Quantization compresses weights (commonly to **4-bit**) so inference becomes practical on **CPUs and phones**. This is the “smartphone” part of the title.

### GGUF format

**GGUF** is the modern llama.cpp model container format (it replaces older GGML binaries). It packages weights + metadata in a way llama.cpp can load quickly and reliably.

### Conversion pipeline (HF → GGUF → quantized GGUF)

The workflow is:

1. Convert the Hugging Face model to an **FP16 GGUF** using llama.cpp’s converter
    
2. Quantize that GGUF using `llama-quantize`
    

### Quantization choice (F16 → Q4\_K\_M)

This repo uses **Q4\_K\_M**, which is a strong “sweet spot” between size and quality. The quantized model is reported around **~91 MB**, which is the point where mobile deployment becomes comfortable.

---

## Inference on CPU and Mobile

### Running with llama.cpp

Once you have a `.gguf`, inference is pure C++:

* load model
    
* pass a prompt
    
* sample tokens using decoding controls (temperature, top-p, top-k, etc.)
    

### Deploying to PocketPal

PocketPal is a mobile client that runs GGUF models locally. The flow is basically:

1. Host the GGUF (often via Hugging Face)
    
2. Download inside PocketPal
    
3. Run fully offline on-device
    

### On-device reality check

You won’t get “ChatGPT-level” quality or speed. But you *do* get the full educational payoff: the same model you trained from raw text is now generating responses **on your phone**, with **no server dependency**.

---

## Conclusion: Lessons from End-to-End LLM Implementation

The real deliverable here isn’t “a model.” It’s understanding.

You see how text becomes token IDs, how causal masking is enforced, why weight tying matters, how evaluation can be done *without generation*, and how deployment forces compression tricks (LoRA + quantization).

The meta-lesson: modern LLM workflows look complicated because they span **data engineering + systems + modeling + deployment** — but each piece becomes manageable when you build it end-to-end once.

### Next steps

If you want to go further:

* better instruction data + preference tuning
    
* scale dataset / training tokens
    
* explore RLHF or DPO after SFT
