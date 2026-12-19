(ns clj-pytorch.finetune-test
  (:require [clojure.test :refer :all]
            [libpython-clj2.python :as py :refer [py.]]
            [clj-pytorch.finetune  :as ft]
            [clj-pytorch.nn        :as nn]
            [clj-pytorch.optimizer :as optim]
            [clj-pytorch.train     :as train]))

;; A word level tokenizer and a two layer model built in memory, so nothing is downloaded.
(def ^:private fixtures-src "
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

words = ['<pad>', '<s>', '</s>', '<unk>', 'user', 'assistant', 'a', 'b', 'c', 'd']
raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token='<unk>'))
raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token='<pad>', bos_token='<s>', eos_token='</s>')
tokenizer.chat_template = (
    \"{% for m in messages %}<s> {{ m['role'] }} {{ m['content'] }} </s> {% endfor %}\"
    \"{% if add_generation_prompt %}<s> assistant {% endif %}\")

def model():
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(words), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2))
")

(def ^:private fixtures (delay (py/run-simple-string fixtures-src)))

(defn- tokenizer [] (get-in @fixtures [:globals "tokenizer"]))
(defn- tiny-model [] ((get-in @fixtures [:globals "model"])))

(def ^:private example
  {:prompt     [{:role "user" :content "a b"}]
   :completion [{:role "assistant" :content "c d"}]})

(deftest encode-example-test
  (let [{:keys [input-ids labels]} (ft/encode-example (tokenizer) example)]
    (testing "prompt positions are masked, completion positions are not"
      (is (= (count input-ids) (count labels)))
      (is (= [-100 -100 -100 -100 -100 -100 -100 8 9 2] labels)))
    (testing "max-length truncates both"
      (let [short (ft/encode-example (tokenizer) example :max-length 8)]
        (is (= 8 (count (:input-ids short)) (count (:labels short))))))))

(deftest collate-test
  (let [batch (ft/collate [{:input-ids [4 5 6] :labels [-100 5 6]}
                           {:input-ids [4] :labels [4]}]
                          0 "cpu")]
    (is (= [[4 5 6] [4 0 0]] (py/->jvm (py. (:input_ids batch) tolist))))
    (is (= [[1 1 1] [1 0 0]] (py/->jvm (py. (:attention_mask batch) tolist))))
    (is (= [[-100 5 6] [4 -100 -100]] (py/->jvm (py. (:labels batch) tolist))))))

(deftest warmup-cosine-lr-test
  (let [opt   (optim/adamw (nn/linear 2 1) :lr 1.0)
        sched (optim/warmup-cosine-lr opt 2 4)
        lrs   (vec (for [_ (range 5)]
                     (let [lr (optim/current-lr opt)]
                       (optim/step! opt)
                       (optim/step-scheduler! sched)
                       lr)))]
    (is (every? #(< (Math/abs (double %)) 1e-9) (map - lrs [0.0 0.5 1.0 0.5 0.0])))))

(deftest train-save-load-generate-test
  (let [tok      (tokenizer)
        model    (ft/lora (tiny-model) :rank 2)
        examples (vec (repeat 4 (ft/encode-example tok example)))
        batches  #(ft/batches examples 2 (ft/pad-token-id tok) "cpu")
        history  (train/fit-steps {:model              model
                                   :optimizer          (optim/adamw model :lr 0.05)
                                   :loss-fn            ft/lm-loss
                                   :epochs             10
                                   :accumulation-steps 2
                                   :max-grad-norm      1.0
                                   :train-batches      batches
                                   :val-batches        batches
                                   :eval-steps         5})
        dir      (str (java.nio.file.Files/createTempDirectory
                       "adapter" (make-array java.nio.file.attribute.FileAttribute 0)))]
    (testing "one optimizer step per accumulation group"
      (is (= 10 (count history)))
      (is (= [5 10] (map :step (filter :val-loss history)))))
    (testing "loss goes down"
      (is (< (:train-loss (last history)) (:train-loss (first history)))))
    (testing "adapter round trip and generation"
      (ft/save-adapter! model tok dir)
      (let [loaded  (ft/load-adapter (tiny-model) dir)
            outputs (ft/generate loaded tok [(:prompt example) (:prompt example)] :max-new-tokens 3)]
        (is (= 2 (count outputs)))
        (is (every? string? outputs))))))
