(ns tickets
  "Fine-tune a model to turn support tickets into JSON.

  clojure -M:examples -m tickets eval  DATA-DIR [ADAPTER-DIR]
  clojure -M:examples -m tickets train DATA-DIR ADAPTER-DIR

  DATA-DIR holds train.jsonl, val.jsonl and test.jsonl. Each line has
  \"prompt\" and \"completion\" message lists and a \"label\" object."
  (:require [clojure.data.json     :as json]
            [clojure.java.io       :as io]
            [clojure.string        :as str]
            [clj-pytorch.finetune  :as ft]
            [clj-pytorch.functional :as f]
            [clj-pytorch.optimizer :as optim]
            [clj-pytorch.tensor    :as tensor]
            [clj-pytorch.train     :as train]))

(def model-name "Qwen/Qwen2.5-1.5B-Instruct")
(def fields [:category :urgency :product :order_id :requested_action])

(defn- load-jsonl [dir split]
  (with-open [r (io/reader (io/file dir (str split ".jsonl")))]
    (mapv #(json/read-str % :key-fn keyword) (line-seq r))))

(defn- load-model []
  (ft/load-model model-name :quantize? (tensor/cuda-available?)))

(defn- parse [s]
  (try
    (let [v (json/read-str s :key-fn keyword)]
      (when (map? v) v))
    (catch Exception _ nil)))

(defn- strip-fences [s]
  (if-let [[_ body] (re-find #"(?s)```(?:json)?\s*(.*?)\s*```" s)]
    body
    s))

(defn- score [{:keys [label]} text]
  (let [strict (parse text)
        pred   (or strict (parse (strip-fences text)))
        oks    (into {} (for [k fields]
                          [k (boolean (and pred (= (get pred k) (get label k))))]))
        exact? (every? true? (vals oks))]
    {:valid-raw (some? strict)
     :valid     (some? pred)
     :exact-raw (and exact? (some? strict))
     :exact     exact?
     :fields    oks}))

(defn- report [rows outputs]
  (let [scores (map score rows outputs)
        pct    (fn [pred] (format "%.1f%%" (* 100.0 (/ (count (filter pred scores)) (count rows)))))]
    (println "valid JSON, raw            :" (pct :valid-raw))
    (println "valid JSON, fences removed :" (pct :valid))
    (println "exact match, raw           :" (pct :exact-raw))
    (println "exact match, fences removed:" (pct :exact))
    (println "\nper-field accuracy (fences removed):")
    (doseq [k fields]
      (println (format "  %-18s %s" (name k) (pct #(get-in % [:fields k])))))
    (println "\nFirst few failures:")
    (doseq [[row text _] (take 3 (remove #(:exact-raw (nth % 2)) (map vector rows outputs scores)))]
      (println " INPUT :" (:text row))
      (println " OUTPUT:" (subs text 0 (min 200 (count text))) "\n"))))

(defn evaluate [data-dir adapter-dir]
  (let [tokenizer (ft/load-tokenizer model-name)
        model     (cond-> (load-model)
                    adapter-dir (ft/load-adapter adapter-dir))
        rows      (load-jsonl data-dir "test")
        outputs   (into []
                        (comp (partition-all 16)
                              (mapcat #(ft/generate model tokenizer (mapv :prompt %))))
                        rows)]
    (report rows (mapv str/trim outputs))))

(defn train [data-dir adapter-dir]
  (f/manual-seed 42)
  (let [tokenizer  (ft/load-tokenizer model-name)
        model      (ft/lora (load-model))
        device     (ft/device-of model)
        pad-id     (ft/pad-token-id tokenizer)
        encode     (fn [split] (mapv #(ft/encode-example tokenizer %) (load-jsonl data-dir split)))
        examples   (encode "train")
        val-set    (encode "val")
        epochs     2
        batch-size 4
        accumulate 4
        total      (* epochs (long (Math/ceil (/ (count examples) (* batch-size accumulate)))))
        optimizer  (optim/adamw model :lr 2e-4 :wd 0.0)]
    (train/fit-steps
     {:model              model
      :optimizer          optimizer
      :loss-fn            ft/lm-loss
      :epochs             epochs
      :accumulation-steps accumulate
      :max-grad-norm      1.0
      :scheduler          (optim/warmup-cosine-lr optimizer (long (Math/ceil (* 0.03 total))) total)
      :train-batches      #(ft/batches examples batch-size pad-id device :shuffle? true)
      :val-batches        #(ft/batches val-set batch-size pad-id device)
      :eval-steps         25
      :on-step            (fn [{:keys [step train-loss val-loss]}]
                            (when (or val-loss (zero? (mod step 5)))
                              (println (format "step %d/%d  train %.4f%s  lr %.2e"
                                               step total train-loss
                                               (if val-loss (format "  val %.4f" val-loss) "")
                                               (optim/current-lr optimizer)))
                              (flush)))})
    (ft/save-adapter! model tokenizer adapter-dir)
    (println "saved adapter to" adapter-dir)))

(defn -main [command data-dir & [adapter-dir]]
  (case command
    "eval"  (evaluate data-dir adapter-dir)
    "train" (train data-dir adapter-dir))
  (shutdown-agents))
