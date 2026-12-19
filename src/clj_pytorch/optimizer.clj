(ns clj-pytorch.optimizer
  "Optimizer constructors and a simple Optimizer protocol.

  Usage:
    (def opt (adam model :lr 1e-3))
    (zero-grad! opt)
    (backward! loss)
    (step! opt)"
  (:require [libpython-clj2.python :refer [py. py.-] :as py]
            [libpython-clj2.require :refer [require-python]]
            [clj-pytorch.nn :as nn]))

(require-python '[torch.optim :as optim]
                '[torch.nn.utils :as nn-utils]
                '[torch.optim.lr_scheduler :as lr-scheduler])

(defprotocol Optimizer
  (step!      [this] "Run one optimiser step.")
  (zero-grad! [this] "Zero all parameter gradients."))

(defrecord TorchOptimizer [opt]
  Optimizer
  (step!      [_] (py. opt step))
  (zero-grad! [_] (py. opt zero_grad)))

(defn backward!
  "Call loss.backward(). Optionally pass retain-graph=true."
  [loss & {:keys [retain-graph] :or {retain-graph false}}]
  (py. loss backward :retain_graph retain-graph))

(defn clip-grad-norm!
  "Scale the gradients of model in place so their total norm is at most max-norm."
  [model max-norm]
  (nn-utils/clip_grad_norm_ (nn/parameters model) max-norm))

;; Optimiser constructors
(defn adam
  "Usage (adam model :lr 1e-3 :betas [0.9 0.999] :eps 1e-8 :wd 0)"
  [model & {:keys [lr betas eps wd]
            :or   {lr 1e-3 betas [0.9 0.999] eps 1e-8 wd 0}}]
  (->TorchOptimizer
   (optim/Adam (nn/parameters model)
               :lr lr :betas betas :eps eps :weight_decay wd)))

(defn adamw
  [model & {:keys [lr betas eps wd]
            :or   {lr 1e-3 betas [0.9 0.999] eps 1e-8 wd 1e-2}}]
  (->TorchOptimizer
   (optim/AdamW (nn/parameters model)
                :lr lr :betas betas :eps eps :weight_decay wd)))

(defn sgd
  [model & {:keys [lr momentum wd nesterov]
            :or   {lr 0.01 momentum 0.9 wd 0 nesterov false}}]
  (->TorchOptimizer
   (optim/SGD (nn/parameters model)
              :lr lr :momentum momentum
              :weight_decay wd :nesterov nesterov)))

(defn rmsprop
  [model & {:keys [lr alpha eps wd momentum]
            :or   {lr 1e-2 alpha 0.99 eps 1e-8 wd 0 momentum 0}}]
  (->TorchOptimizer
   (optim/RMSprop (nn/parameters model)
                  :lr lr :alpha alpha :eps eps
                  :weight_decay wd :momentum momentum)))

;; LR Schedulers - Call (step-scheduler! s) after each epoch, or after each
;; optimizer step for warmup-cosine-lr
(defn step-lr
  "StepLR — decay lr by gamma every step-size epochs."
  [optimizer & {:keys [step-size gamma] :or {step-size 10 gamma 0.1}}]
  (lr-scheduler/StepLR (:opt optimizer) :step_size step-size :gamma gamma))

(defn cosine-annealing-lr
  [optimizer t-max & {:keys [eta-min] :or {eta-min 0}}]
  (lr-scheduler/CosineAnnealingLR (:opt optimizer) :T_max t-max :eta_min eta-min))

(defn warmup-cosine-lr
  "Linear warmup over warmup-steps, then cosine decay to zero at total-steps."
  [optimizer warmup-steps total-steps]
  (lr-scheduler/LambdaLR
   (:opt optimizer)
   (fn [step]
     (if (< step warmup-steps)
       (/ (double step) warmup-steps)
       (let [progress (/ (double (- step warmup-steps))
                         (max 1 (- total-steps warmup-steps)))]
         (* 0.5 (+ 1.0 (Math/cos (* Math/PI (min 1.0 progress))))))))))

(defn current-lr [optimizer]
  (py/->jvm (py/get-item (py/get-item (py.- (:opt optimizer) param_groups) 0) "lr")))

(defn step-scheduler!
  "Step a lr scheduler forward one epoch."
  [scheduler]
  (py. scheduler step))
