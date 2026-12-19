# clj-pytorch

A Clojure wrapper around PyTorch via [libpython-clj](https://github.com/clj-python/libpython-clj). This is basically a collection of all the PyTorch patterns I kept rewriting over the past three years: tensor ops, training loops, dataloaders, inference utilities, bundled into something reusable. If you stumble across this and find it useful, awesome.

[![Clojars Project](https://img.shields.io/clojars/v/io.github.rthadani/clj-pytorch.svg)](https://clojars.org/io.github.rthadani/clj-pytorch)

## Python dependencies

You need Python 3.10 or later, with the environment active (or configured in `python.edn`) so libpython-clj can find it.

The core library needs:

```sh
pip install torch numpy torchinfo
```

`clj-pytorch.finetune` also needs:

```sh
pip install transformers peft accelerate
pip install bitsandbytes   # 4-bit loading, Linux with an NVIDIA GPU
```

Tested with Python 3.10 and these versions:

| Package | Version |
|---|---|
| torch | 2.9.1+cu130 |
| numpy | 2.1.2 |
| torchinfo | 1.8.0 |
| transformers | 5.13.0 |
| peft | 0.21.3 |
| accelerate | 1.15.0 |
| bitsandbytes | 0.50.2 |

## What's in here

- `clj-pytorch.tensor`: create tensors, convert to and from Clojure, device helpers, save and load
- `clj-pytorch.functional`: math ops, shape ops, activations, indexing, masking
- `clj-pytorch.nn`: layer constructors, loss functions and the `defmodule` macro for defining custom modules
- `clj-pytorch.optimizer`: Adam, AdamW, SGD, RMSprop, lr schedulers, gradient clipping
- `clj-pytorch.context`: `no-grad`, `inference-mode`, `enable-grad`, `autocast`, `no-autocast` macros
- `clj-pytorch.train`: `train-step`, `eval-step`, `train-epoch`, `eval-epoch`, `fit`, `eval-loss`, `fit-steps`
- `clj-pytorch.data`: `tensor-dataset`, `dataloader`, `->batches`, `clj->dataloader`
- `clj-pytorch.inference`: greedy and top-p sampling, KV cache, generation loop, tokenizer helpers
- `clj-pytorch.finetune`: LoRA and QLoRA fine-tuning of HuggingFace models

## Defining modules

The `defmodule` macro is the main thing here that's non-obvious. It wraps `py/create-class` to build a real `nn.Module` subclass from Clojure:

```clojure
(require '[clj-pytorch.nn :as nn]
         '[clj-pytorch.functional :as f])

(nn/defmodule MLP [in-features hidden out-features]
  :layers {:fc1  (nn/linear in-features hidden)
           :act  (nn/relu)
           :fc2  (nn/linear hidden out-features)}
  :forward (fn [self x]
             (-> x
                 ((nn/get-layer self :fc1))
                 ((nn/get-layer self :act))
                 ((nn/get-layer self :fc2)))))

;; MLP is now a regular constructor fn
(def model (MLP 128 256 10))
```

`defmodule` takes:

- `sym`: the name, becomes the constructor fn
- `params`: constructor args
- `:layers`: map of keyword to layer, registered on `self` so PyTorch tracks parameters
- `:forward`: fn of `[self & inputs]`, becomes the module's `forward` method
- `:init`: optional fn of `[self]` for extra setup (buffers, etc.)

Modules defined with `defmodule` implement `clojure.lang.IFn`, so you can call them directly like a function, no need for `nn/call` at the call site:

```clojure
(model x)           ;; equivalent to (nn/call model x)
(nn/train! model)   ;; all nn/ helpers still work transparently
(optim/adam model)  ;; passes through to the underlying Python module
```

To access a sublayer inside `forward`:

```clojure
(nn/get-layer self :fc1)   ;; :fc1 maps to self.fc1
```

## Training

```clojure
(require '[clj-pytorch.train :as train]
         '[clj-pytorch.optimizer :as optim]
         '[clj-pytorch.data :as data])

(def opt (optim/adam model :lr 1e-3))
(def loss-fn (nn/cross-entropy-loss))

(train/fit {:model         model
            :optimizer     opt
            :loss-fn       loss-fn
            :epochs        10
            :train-batches (fn [] (data/->batches train-loader))
            :val-batches   (fn [] (data/->batches val-loader))})
```

`fit` expects `[x y]` batches and a separate loss module. For map batches, or when you need gradient accumulation, clipping or a per-step schedule, use `fit-steps`. Its `:loss-fn` is `(fn [model batch])` and returns the loss tensor.

## Fine-tuning

```clojure
(require '[clj-pytorch.finetune :as ft]
         '[clj-pytorch.train :as train]
         '[clj-pytorch.optimizer :as optim])

(def model-name "Qwen/Qwen2.5-1.5B-Instruct")
(def tokenizer (ft/load-tokenizer model-name))
(def model (ft/lora (ft/load-model model-name :quantize? true) :rank 16))

(def examples
  (mapv #(ft/encode-example tokenizer %)
        [{:prompt     [{:role "user" :content "I was charged twice."}]
          :completion [{:role "assistant" :content "{\"category\": \"billing\"}"}]}]))

(train/fit-steps
 {:model         model
  :optimizer     (optim/adamw model :lr 2e-4 :wd 0.0)
  :loss-fn       ft/lm-loss
  :epochs        2
  :max-grad-norm 1.0
  :train-batches #(ft/batches examples 4 (ft/pad-token-id tokenizer) (ft/device-of model)
                              :shuffle? true)})

(ft/save-adapter! model tokenizer "out/lora")
```

To use the adapter later:

```clojure
(def tuned (ft/load-adapter (ft/load-model model-name :quantize? true) "out/lora"))
(ft/generate tuned tokenizer [[{:role "user" :content "My router is dead."}]])
```

The loss covers only the completion. The model loads in bfloat16 and there is no gradient scaler, so training assumes hardware with bf16 support.

[examples/tickets.clj](examples/tickets.clj) fine-tunes a model to turn support tickets into JSON, and scores it before and after. It reads `train.jsonl`, `val.jsonl` and `test.jsonl` from a data directory, where each line looks like this:

```json
{"text": "...", "prompt": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], "completion": [{"role": "assistant", "content": "{...}"}], "label": {"category": "billing", "urgency": "low", "product": "...", "order_id": null, "requested_action": "refund"}}
```

```sh
clojure -M:examples -m tickets eval  data            # baseline
clojure -M:examples -m tickets train data out/lora
clojure -M:examples -m tickets eval  data out/lora
```

## clj-kondo

The library ships clj-kondo config so `defmodule` and the context macros (`no-grad`, `inference-mode`, etc.) are understood by your linter. Run this once after adding the dependency:

```sh
clj-kondo --copy-configs --dependencies --lint "$(clj -Spath)"
```

That copies the hook and config into your project's `.clj-kondo/` directory. After that, `defmodule` definitions show up as real vars and the context macros don't flag unresolved body forms.

## Running tests

```sh
clj -M:test -m cognitect.test-runner
```

## Projects using clj-pytorch

[vlm-from-scratch](https://github.com/rthadani/vlm-from-scratch)
[andrej](https://github.com/rthadani/andrej/blob/master/src/gpt/gpt.clj)
