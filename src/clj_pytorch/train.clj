(ns clj-pytorch.train
  "Training loop primitives.

  train-step  — single forward + backward + step
  eval-step   — single forward without grad
  train-epoch — one full pass over batches
  fit         — full training loop returning per-epoch metrics
  fit-steps   — step based loop with gradient accumulation and clipping"
  (:require [libpython-clj2.python :as py]
            [clj-pytorch.nn      :as nn]
            [clj-pytorch.optimizer :as optim]
            [clj-pytorch.tensor    :as tensor]
            [clj-pytorch.context   :as ctx]
            [clj-pytorch.functional :as f]))

;; Single step
(defn train-step
  "One forward + backward + optimizer step.
   Returns the loss as a Clojure number.

   (train-step model optimizer loss-fn x y)"
  [model optimizer loss-fn x y]
  (optim/zero-grad! optimizer)
  (let [pred (nn/call model x)
        loss (nn/call loss-fn pred y)]
    (optim/backward! loss)
    (optim/step! optimizer)
    (tensor/item loss)))

(defn eval-step
  "One forward pass without gradient tracking.
   Returns [pred loss-scalar] as Clojure values.

   (eval-step model loss-fn x y)"
  [model loss-fn x y]
  (ctx/no-grad
   (let [pred (nn/call model x)
         loss (nn/call loss-fn pred y)]
     {:pred  pred
      :loss  (tensor/item loss)})))

;; Epoch loop
(defn train-epoch
  "Run one training epoch over a seq of [x y] batches.
   Returns a vector of per-batch loss scalars."
  [model optimizer loss-fn batches]
  (nn/train! model)
  (mapv (fn [[x y]]
          (train-step model optimizer loss-fn x y))
        batches))

(defn eval-epoch
  "Run one eval epoch over a seq of [x y] batches.
   Returns a vector of per-batch loss scalars."
  [model loss-fn batches]
  (nn/eval! model)
  (mapv (fn [[x y]]
          (:loss (eval-step model loss-fn x y)))
        batches))

;; Full training loop
(defn mean [xs]
  (/ (reduce + xs) (count xs)))

(defn fit
  "Full training loop.

   Config map keys:
     :model         — nn.Module instance
     :optimizer     — TorchOptimizer (from clj-pytorch.optim)
     :loss-fn       — loss module
     :epochs        — number of epochs
     :train-batches — 0-arity fn returning seq of [x y] pairs each epoch
     :val-batches   — (optional) 0-arity fn returning seq of [x y] pairs
     :on-epoch      — (optional) callback (fn [epoch metrics]) for logging
     :scheduler     — (optional) lr scheduler — stepped after each epoch

   Returns a vector of per-epoch metric maps:
     {:epoch N :train-loss F :val-loss F}"
  [{:keys [model optimizer loss-fn epochs
           train-batches val-batches
           on-epoch scheduler]}]
  (vec
   (for [epoch (range epochs)]
     (let [train-losses (train-epoch model optimizer loss-fn (train-batches))
           val-losses   (when val-batches
                          (eval-epoch model loss-fn (val-batches)))
           metrics      (cond-> {:epoch      epoch
                                 :train-loss (mean train-losses)}
                          val-losses (assoc :val-loss (mean val-losses)))]
       (when scheduler
         (optim/step-scheduler! scheduler))
       (when on-epoch
         (on-epoch epoch metrics))
       metrics))))

;; Step loop, for models that take a map batch and compute their own loss

(defn- accumulated-step
  "One optimizer step over a group of micro-batches. Returns the mean loss."
  [model optimizer loss-fn group max-grad-norm]
  (optim/zero-grad! optimizer)
  (let [n     (count group)
        total (reduce (fn [total batch]
                        ;; frees the graph now instead of at the next JVM GC
                        (+ total (py/with-gil-stack-rc-context
                                   (let [loss (loss-fn model batch)]
                                     (optim/backward! (f/div loss n))
                                     (tensor/item loss)))))
                      0.0
                      group)]
    (when max-grad-norm
      (optim/clip-grad-norm! model max-grad-norm))
    (optim/step! optimizer)
    (/ total n)))

(defn eval-loss
  "Mean of (loss-fn model batch) over batches, in eval mode without grad."
  [model loss-fn batches]
  (nn/eval! model)
  (mean (mapv (fn [batch]
                (py/with-gil-stack-rc-context
                  (ctx/no-grad (tensor/item (loss-fn model batch)))))
              batches)))

(defn fit-steps
  "Training loop counted in optimizer steps.

   Config map keys:
     :model              — nn.Module instance
     :optimizer          — TorchOptimizer
     :loss-fn            — (fn [model batch]) returning a scalar loss tensor
     :epochs             — number of epochs
     :train-batches      — 0-arity fn returning a seq of batches each epoch
     :accumulation-steps — (optional) batches per optimizer step, default 1
     :max-grad-norm      — (optional) clip gradients to this norm
     :scheduler          — (optional) lr scheduler, stepped after each optimizer step
     :val-batches        — (optional) 0-arity fn returning a seq of batches
     :eval-steps         — (optional) evaluate every this many steps
     :on-step            — (optional) callback (fn [metrics])

   Returns a vector of per-step metric maps:
     {:step N :epoch N :train-loss F :val-loss F}
   :val-loss is present only on evaluation steps."
  [{:keys [model optimizer loss-fn epochs train-batches accumulation-steps
           max-grad-norm scheduler val-batches eval-steps on-step]
    :or   {accumulation-steps 1}}]
  (let [history (volatile! [])]
    (doseq [epoch (range epochs)
            group (partition-all accumulation-steps (train-batches))]
      (nn/train! model)
      (let [loss    (accumulated-step model optimizer loss-fn group max-grad-norm)
            _       (when scheduler
                      (optim/step-scheduler! scheduler))
            step    (inc (count @history))
            metrics (cond-> {:step step :epoch epoch :train-loss loss}
                      (and val-batches eval-steps (zero? (mod step eval-steps)))
                      (assoc :val-loss (eval-loss model loss-fn (val-batches))))]
        (vswap! history conj metrics)
        (when on-step
          (on-step metrics))))
    @history))
