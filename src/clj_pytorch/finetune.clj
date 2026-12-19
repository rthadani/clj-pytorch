(ns clj-pytorch.finetune
  "LoRA and QLoRA fine-tuning of HuggingFace causal language models.

  Needs transformers, peft and accelerate, plus bitsandbytes for 4-bit.
  The training loop itself is clj-pytorch.train/fit-steps.

  Examples are maps of {:prompt messages :completion messages}, where messages
  is a vector of {:role \"user\" :content \"...\"}."
  (:require [clojure.walk           :as walk]
            [libpython-clj2.python  :refer [py. py.-] :as py]
            [clj-pytorch.context    :as ctx]
            [clj-pytorch.functional :as f]
            [clj-pytorch.nn         :as nn]
            [clj-pytorch.tensor     :as tensor]))

;; Imported on first use, and not through require-python, which would walk
;; every lazy attribute of transformers.
(def ^:private transformers (delay (py/import-module "transformers")))
(def ^:private peft (delay (py/import-module "peft")))
(def ^:private torch (delay (py/import-module "torch")))

(defn- py-class [module class-name]
  (py/get-attr @module class-name))

(defn load-tokenizer [model-name]
  (py. (py-class transformers "AutoTokenizer") from_pretrained model-name))

(defn load-model
  "AutoModelForCausalLM.from_pretrained. With :quantize? the weights are loaded
  in 4-bit NF4, which needs an NVIDIA GPU and bitsandbytes."
  [model-name & {:keys [quantize? device-map] :or {quantize? false device-map "auto"}}]
  (let [bfloat16 (py/get-attr @torch "bfloat16")
        opts     (cond-> {:dtype bfloat16 :device_map device-map}
                   quantize? (assoc :quantization_config
                                    (py/call-attr-kw @transformers "BitsAndBytesConfig" []
                                                     {:load_in_4bit              true
                                                      :bnb_4bit_quant_type       "nf4"
                                                      :bnb_4bit_use_double_quant true
                                                      :bnb_4bit_compute_dtype    bfloat16})))]
    (py/call-attr-kw (py-class transformers "AutoModelForCausalLM")
                     "from_pretrained" [model-name] opts)))

(defn lora
  "Wrap model with trainable LoRA adapters. Everything else is frozen.
  Gradient checkpointing trades speed for memory."
  [model & {:keys [rank alpha dropout target-modules gradient-checkpointing?]
            :or   {rank 16 dropout 0.05 target-modules "all-linear" gradient-checkpointing? true}}]
  (let [model  (if (py/->jvm (py/call-attr-kw (py/import-module "builtins") "getattr"
                                              [model "is_loaded_in_4bit" false] {}))
                 (py/call-attr-kw @peft "prepare_model_for_kbit_training" [model]
                                  {:use_gradient_checkpointing gradient-checkpointing?})
                 model)
        _      (when gradient-checkpointing?
                 (py. model gradient_checkpointing_enable)
                 (py. model enable_input_require_grads)
                 (py/set-attr! (py.- model config) "use_cache" false))
        config (py/call-attr-kw @peft "LoraConfig" []
                                {:r              rank
                                 :lora_alpha     (or alpha (* 2 rank))
                                 :lora_dropout   dropout
                                 :target_modules target-modules
                                 :task_type      "CAUSAL_LM"})]
    (py. @peft get_peft_model model config)))

(defn save-adapter! [model tokenizer path]
  (py. model save_pretrained path)
  (py. tokenizer save_pretrained path))

(defn load-adapter [model path]
  (py. (py-class peft "PeftModel") from_pretrained model path))

;; Data

(defn- render [tokenizer messages generation-prompt?]
  ;; keyword keys would reach the template unreadable
  (py/->jvm (py/call-attr-kw tokenizer "apply_chat_template"
                             [(py/->python (walk/stringify-keys (vec messages)))]
                             {:tokenize false :add_generation_prompt generation-prompt?})))

(defn- token-ids [tokenizer text]
  ;; the chat template has already added the special tokens
  (vec (py/->jvm (py/get-item (py/call-attr-kw tokenizer "__call__" [text]
                                               {:add_special_tokens false})
                              "input_ids"))))

(defn encode-example
  "Tokenize one example into {:input-ids [...] :labels [...]}. Prompt positions
  are labelled -100 so the loss only covers the completion."
  [tokenizer {:keys [prompt completion]} & {:keys [max-length] :or {max-length 512}}]
  (let [prompt-ids (token-ids tokenizer (render tokenizer prompt true))
        ids        (token-ids tokenizer (render tokenizer (into (vec prompt) completion) false))
        n          (count prompt-ids)]
    (when-not (= prompt-ids (vec (take n ids)))
      (throw (ex-info "Chat template output for the prompt is not a prefix of the full conversation"
                      {:prompt prompt})))
    {:input-ids (vec (take max-length ids))
     :labels    (vec (take max-length (concat (repeat n -100) (drop n ids))))}))

(defn collate
  "Right-pad encoded examples into a map of model keyword arguments."
  [examples pad-id device]
  (let [width (apply max (map (comp count :input-ids) examples))
        pad   (fn [xs value] (into (vec xs) (repeat (- width (count xs)) value)))
        ->t   (fn [rows] (tensor/->tensor rows :device device))]
    {:input_ids      (->t (mapv #(pad (:input-ids %) pad-id) examples))
     :attention_mask (->t (mapv #(pad (repeat (count (:input-ids %)) 1) 0) examples))
     :labels         (->t (mapv #(pad (:labels %) -100) examples))}))

(defn pad-token-id [tokenizer]
  (or (py/->jvm (py.- tokenizer pad_token_id))
      (py/->jvm (py.- tokenizer eos_token_id))))

(defn device-of [model]
  (str (py.- model device)))

(defn batches
  "Lazy seq of collated batches over encoded examples."
  [examples batch-size pad-id device & {:keys [shuffle?]}]
  (->> (if shuffle? (shuffle examples) examples)
       (partition-all batch-size)
       (map #(collate % pad-id device))))

(defn lm-loss
  "Loss function for train/fit-steps. The model computes it from :labels."
  [model batch]
  (py.- (nn/call-kw model batch) loss))

;; Generation

(defn generate
  "Greedy completion for a batch of prompts. Returns a vector of strings."
  [model tokenizer prompts & {:keys [max-new-tokens] :or {max-new-tokens 100}}]
  (nn/eval! model)
  (py/set-attr! tokenizer "padding_side" "left")
  (when-not (py/->jvm (py.- tokenizer pad_token))
    (py/set-attr! tokenizer "pad_token" (py.- tokenizer eos_token)))
  (let [texts (mapv #(render tokenizer % true) prompts)
        enc   (py/call-attr-kw tokenizer "__call__" [(py/->python texts)]
                               {:return_tensors "pt" :padding true :add_special_tokens false})
        ids   (f/to-device (py/get-item enc "input_ids") (device-of model))
        mask  (f/to-device (py/get-item enc "attention_mask") (device-of model))
        width (second (f/shape ids))
        out   (ctx/no-grad
               (py/call-attr-kw model "generate" []
                                {:input_ids      ids
                                 :attention_mask mask
                                 :max_new_tokens max-new-tokens
                                 :do_sample      false
                                 :use_cache      true
                                 :pad_token_id   (pad-token-id tokenizer)}))
        new-ids (f/narrow out 1 width (- (second (f/shape out)) width))]
    (vec (py/->jvm (py/call-attr-kw tokenizer "batch_decode" [new-ids]
                                    {:skip_special_tokens true})))))
