(ns clj-pytorch.nn
  "Module definition DSL and layer constructors.

  Primary entry points:
    defmodule  — define an nn.Module subclass in idiomatic Clojure
    call       — invoke a module (goes through __call__, fires hooks)
    get-layer  — retrieve a registered submodule from self by keyword
    module?    — check if an object is an nn.Module instance

  Layer constructors:
    linear, conv2d, conv1d, embedding, layer-norm, batch-norm,
    transformer-encoder-layer, transformer-encoder,
    transformer-decoder-layer, transformer-decoder,
    dropout, relu, gelu, sigmoid, tanh, sequential, module-list

  Container helpers:
    module-list-seq     — iterate a registered ModuleList as a Clojure seq
    expand-sequential-output — grow a Sequential's final Linear layer

  Loss functions:
    cross-entropy-loss, mse-loss, bce-loss, bce-with-logits, focal-loss"

  (:require [libpython-clj2.python :refer [py. py.- py..] :as py]
            [libpython-clj2.require :refer [require-python]]
            [clj-pytorch.tensor :as t]
            [clj-pytorch.functional :as f]
            [clj-pytorch.context :as ctx]))

(require-python '[torch.nn :as nn]
                '[torch.nn.functional :as F]
                '[builtins :as builtins]
                '[torchinfo :as torchinfo])

;; require-python :as creates a namespace alias, not a Clojure var, so `nn`
;; can't be resolved in syntax-quote. Cache torch.nn.Module as a real var.
(def -nn-Module nn/Module)

(defn kw->str [k]
  (-> (name k) (clojure.string/replace "-" "_")))

;; Module wrapper — makes any nn.Module callable as a Clojure fn
(deftype Module [py-module]
  clojure.lang.IFn
  (invoke [_] (py/call-attr py-module "__call__"))
  (invoke [_ a] (py/call-attr py-module "__call__" a))
  (invoke [_ a b] (py/call-attr py-module "__call__" a b))
  (invoke [_ a b c] (py/call-attr py-module "__call__" a b c))
  (invoke [_ a b c d] (py/call-attr py-module "__call__" a b c d))
  (invoke [_ a b c d e] (py/call-attr py-module "__call__" a b c d e))
  (invoke [_ a b c d e f] (py/call-attr py-module "__call__" a b c d e f))
  (invoke [_ a b c d e f g] (py/call-attr py-module "__call__" a b c d e f g))
  (invoke [_ a b c d e f g h] (py/call-attr py-module "__call__" a b c d e f g h))
  (invoke [_ a b c d e f g h i] (py/call-attr py-module "__call__" a b c d e f g h i))
  (invoke [_ a b c d e f g h i j]  (py/call-attr py-module "__call__" a b c d e f g h i j))
  (invoke [_ a b c d e f g h i j k] (py/call-attr py-module "__call__" a b c d e f g h i j k))
  (invoke [_ a b c d e f g h i j k l]
    (py/call-attr py-module "__call__" a b c d e f g h i j k l))
  (invoke [_ a b c d e f g h i j k l m]
    (py/call-attr py-module "__call__" a b c d e f g h i j k l m))
  (invoke [_ a b c d e f g h i j k l m n]
    (py/call-attr py-module "__call__" a b c d e f g h i j k l m n))
  (invoke [_ a b c d e f g h i j k l m n o]
    (py/call-attr py-module "__call__" a b c d e f g h i j k l m n o))
  (invoke [_ a b c d e f g h i j k l m n o p]
    (py/call-attr py-module "__call__" a b c d e f g h i j k l m n o p))
  (applyTo [_ args] (apply py/call-attr py-module "__call__" args)))

(defn- ->py [m]
  (if (instance? Module m) (.py-module m) m))

(defn module? [obj]
  (try
    (when (and obj (not (map? obj)))
      (builtins/isinstance (->py obj) nn/Module))
    (catch Exception _ false)))

(defn call
  "Call a module or any Python callable — equivalent to module(args) in Python.
   Always goes through __call__ so forward hooks fire."
  [module & args]
  (apply py/call-attr (->py module) "__call__" args))

(defn call-kw
  "Call a module with keyword arguments, given as a map."
  [module kwargs]
  (py/call-attr-kw (->py module) "__call__" [] kwargs))

(defn get-layer
  "Get a registered submodule / attribute from self by keyword."
  [self kw]
  (->Module (py/get-attr (->py self) (kw->str kw))))

(defn set-layer!
  "Register a submodule on self by keyword."
  [self kw layer]
  (py/set-attr! (->py self) (kw->str kw) layer))

(defn register-buffer!
  "Register a non-parameter tensor buffer on self."
  [self attr-name tensor & {:keys [persistent] :or {persistent true}}]
  (py. (->py self) register_buffer (kw->str attr-name) tensor :persistent persistent))

(defn parameters
  "Returns an iterator over module parameters — pass to an optimizer."
  [module]
  (py. (->py module) parameters))

(defn parameter
  "Wrap a tensor as a learnable nn.Parameter."
  [tensor & {:keys [requires-grad] :or {requires-grad true}}]
  (nn/Parameter tensor :requires_grad requires-grad))

(defn register-parameter!
  "Register a learnable parameter on self."
  [self attr-name tensor & {:keys [requires-grad] :or {requires-grad true}}]
  (py. (->py self) register_parameter (kw->str attr-name)
       (nn/Parameter tensor :requires_grad requires-grad)))

(defn train! [module]
  (py. (->py module) train)
  module)

(defn eval! [module]
  (py. (->py module) eval)
  module)

(defn state-dict [module] (py. (->py module) state_dict))
(defn load-state-dict! [module sd] (py. (->py module) load_state_dict sd))

(defn training? [module]
  (py.- (->py module) training))

;; defmodule macro
;;
;;   (defmodule MyNet [in-features hidden out-features]
;;     :layers {:fc1  (linear in-features hidden)
;;              :relu (relu)
;;              :fc2  (linear hidden out-features)}
;;     :forward (fn [self x]
;;                (-> x
;;                    ((get-layer self :fc1))
;;                    ((get-layer self :relu))
;;                    ((get-layer self :fc2)))))

(defmacro defmodule
  [sym params & {:keys [layers init forward]}]
  {:pre [(symbol? sym) (vector? params) (some? forward)]}
  `(defn ~sym ~params
     (let [layer-map# ~layers
           extra-init# ~init
           cls# (py/create-class
                 ~(name sym)
                 [clj-pytorch.nn/-nn-Module]
                 {"__init__"
                  (py/make-instance-fn
                   (fn [self#]
                     (py/call-attr clj-pytorch.nn/-nn-Module "__init__" self#)
                     (doseq [[k# v#] layer-map#]
                       (py/set-attr! self# (kw->str k#) (if (instance? Module v#) (.py-module v#) v#)))
                     (when extra-init# (extra-init# self#))
                     nil))
                  "forward"
                  (py/make-instance-fn ~forward)})]
       (->Module (cls#)))))

;; Layer constructors

(defn- parse-bias-args
  "Split args into opts map with :bias resolved from an optional leading boolean."
  [args]
  (if (and (seq args) (not (keyword? (first args))))
    (apply hash-map :bias (first args) (rest args))
    (apply hash-map args)))

(defn linear
  "nn.Linear(in-features, out-features, bias=true)"
  [in out & args]
  (let [{:keys [bias device] :or {bias true}} (parse-bias-args args)
        m (nn/Linear in out :bias bias)]
    (if device (f/to-device m device) m)))

(defn conv2d
  "nn.Conv2d"
  [in-ch out-ch kernel & args]
  (let [{:keys [stride padding dilation groups bias device]
         :or {stride 1 padding 0 dilation 1 groups 1 bias true}} (parse-bias-args args)
        m (nn/Conv2d in-ch out-ch kernel
                     :stride stride :padding padding
                     :dilation dilation :groups groups :bias bias)]
    (if device (f/to-device m device) m)))

(defn conv1d
  "nn.Conv1d"
  [in-ch out-ch kernel & args]
  (let [{:keys [stride padding bias device]
         :or {stride 1 padding 0 bias true}} (parse-bias-args args)
        m (nn/Conv1d in-ch out-ch kernel :stride stride :padding padding :bias bias)]
    (if device (f/to-device m device) m)))

(defn embedding
  "nn.Embedding(num-embeddings, embedding-dim, padding-idx=nil)"
  [num-embeddings embed-dim & {:keys [padding-idx device]}]
  (let [m (if padding-idx
            (nn/Embedding num-embeddings embed-dim :padding_idx padding-idx)
            (nn/Embedding num-embeddings embed-dim))]
    (if device (f/to-device m device) m)))

(defn layer-norm
  "nn.LayerNorm(normalized-shape, eps=1e-6)"
  [normalized-shape & {:keys [eps device] :or {eps 1e-6}}]
  (let [m (nn/LayerNorm normalized-shape :eps eps)]
    (if device (f/to-device m device) m)))

(defn batch-norm1d
  "nn.BatchNorm1d"
  [num-features & {:keys [eps momentum device] :or {eps 1e-5 momentum 0.1}}]
  (let [m (nn/BatchNorm1d num-features :eps eps :momentum momentum)]
    (if device (f/to-device m device) m)))

(defn batch-norm2d
  "nn.BatchNorm2d"
  [num-features & {:keys [eps momentum device] :or {eps 1e-5 momentum 0.1}}]
  (let [m (nn/BatchNorm2d num-features :eps eps :momentum momentum)]
    (if device (f/to-device m device) m)))

(defn transformer-encoder-layer
  "nn.TransformerEncoderLayer(d-model, nhead, ...)"
  [d-model nhead & {:keys [dim-feedforward dropout activation layer-norm-eps batch-first norm-first bias device]
                    :or {dim-feedforward 2048 dropout 0.1 activation "relu"
                         layer-norm-eps 1e-5 batch-first false norm-first false bias true}}]
  (let [m (nn/TransformerEncoderLayer d-model nhead
                                      :dim_feedforward dim-feedforward
                                      :dropout dropout
                                      :activation activation
                                      :layer_norm_eps layer-norm-eps
                                      :batch_first batch-first
                                      :norm_first norm-first
                                      :bias bias)]
    (if device (f/to-device m device) m)))

(defn transformer-decoder-layer
  "nn.TransformerDecoderLayer(d-model, nhead, ...)"
  [d-model nhead & {:keys [dim-feedforward dropout activation layer-norm-eps batch-first norm-first bias device]
                    :or {dim-feedforward 2048 dropout 0.1 activation "relu"
                         layer-norm-eps 1e-5 batch-first false norm-first false bias true}}]
  (let [m (nn/TransformerDecoderLayer d-model nhead
                                      :dim_feedforward dim-feedforward
                                      :dropout dropout
                                      :activation activation
                                      :layer_norm_eps layer-norm-eps
                                      :batch_first batch-first
                                      :norm_first norm-first
                                      :bias bias)]
    (if device (f/to-device m device) m)))

(defn transformer-encoder
  "nn.TransformerEncoder(encoder-layer, num-layers, norm=nil)"
  [encoder-layer num-layers & {:keys [norm device]}]
  (let [m (if norm
            (nn/TransformerEncoder (->py encoder-layer) num-layers :norm (->py norm))
            (nn/TransformerEncoder (->py encoder-layer) num-layers))]
    (if device (f/to-device m device) m)))

(defn transformer-decoder
  "nn.TransformerDecoder(decoder-layer, num-layers, norm=nil)"
  [decoder-layer num-layers & {:keys [norm device]}]
  (let [m (if norm
            (nn/TransformerDecoder (->py decoder-layer) num-layers :norm (->py norm))
            (nn/TransformerDecoder (->py decoder-layer) num-layers))]
    (if device (f/to-device m device) m)))

(defn relu [] (nn/ReLU))
(defn gelu [] (nn/GELU))
(defn sigmoid [] (nn/Sigmoid))
(defn tanh-m  [] (nn/Tanh))
(defn silu [] (nn/SiLU))

(defn dropout [p] (nn/Dropout p))
(defn dropout2d [p] (nn/Dropout2d p))

(defn sequential
  "nn.Sequential(*layers)"
  [& layers]
  (apply nn/Sequential (map ->py layers)))

(defn module-list
  "nn.ModuleList(modules)"
  [modules]
  (let [ml (nn/ModuleList)
        unwrapped (mapv #(if (instance? Module %) (.py-module %) %) modules)]
    (doseq [[i m] (map-indexed vector unwrapped)]
      (py/set-attr! ml (str i) m))
    ml))

(defn module-list-seq
  "Convert a registered ModuleList attribute into a Clojure seq."
  [self kw]
  (let [ml (py/get-attr (->py self) (kw->str kw))
        n  (builtins/len ml)]
    (mapv #(py/get-item ml %) (range n))))

(defn module-dict
  "nn.ModuleDict(mapping)"
  [m]
  (nn/ModuleDict m))

(defn summary
  "Print a torchinfo-style summary of a module.
   input-size is a vector of ints for one sample, e.g. [3 224 224].
   Pass :dtypes as a vector of torch dtype objects when the model expects
   non-float input, e.g. :dtypes [torch/long] for token indices.
   Requires torchinfo: pip install torchinfo."
  [module input-size & {:keys [batch-size device dtypes] :or {batch-size 1}}]
  (let [m (->py module)
        m (if device (f/to-device m device) m)
        sz (vec (cons batch-size input-size))]
    (if dtypes
      (torchinfo/summary m :input_size sz :dtypes (builtins/list dtypes))
      (torchinfo/summary m :input_size sz))))

;; Loss functions

(defn cross-entropy-loss [] (nn/CrossEntropyLoss))
(defn mse-loss [] (nn/MSELoss))
(defn bce-loss [] (nn/BCELoss))
(defn bce-with-logits [] (nn/BCEWithLogitsLoss))

(defmodule FocalLoss [gamma ignore-index]
  :layers {}
  :forward (fn [self logits targets]
             (let [ce-loss (F/cross_entropy logits targets :reduction "none" :ignore_index ignore-index)
                   probs (F/softmax logits :dim 1)
                   safe-targets (py. targets masked_fill (py. targets eq ignore-index) 0)
                   targets-exp (py. safe-targets unsqueeze 1)
                   p-t (py.. probs (gather 1 targets-exp) (squeeze 1))
                   focal-weight (py.. (py. p-t neg) (add 1) (pow gamma))
                   weighted (py. ce-loss mul focal-weight)
                   mask (py. targets ne ignore-index)
                   num-valid (py.. mask sum (clamp :min 1))]
               (py.. weighted sum (div num-valid)))))

(defn focal-loss
  "Create a FocalLoss module."
  [& {:keys [gamma ignore-index] :or {gamma 2.0 ignore-index -100}}]
  (FocalLoss gamma ignore-index))

(defn expand-sequential-output
  "Expand the output size of a Sequential's final Linear layer, copying
   existing weights into the new layer. New neurons initialise randomly."
  [seq-module new-out-features]
  (let [device (t/best-device)
        modules (vec (py/as-jvm (py. (->py seq-module) children) :iterable? true))
        last-mod (last modules)]
    (if-not (builtins/isinstance last-mod nn/Linear)
      (throw (ex-info "Last layer of Sequential is not Linear"
                      {:last-layer-type (str (type last-mod))}))
      (let [in-features (py.- last-mod in_features)
            old-out (py.- last-mod out_features)
            new-linear (f/to-device (nn/Linear in-features new-out-features) device)
            new-modules (conj (vec (butlast modules)) new-linear)
            _ (ctx/no-grad
               (let [old-w (py.- last-mod weight)
                     old-b (py.- last-mod bias)
                     new-w (py.- new-linear weight)
                     new-b (py.- new-linear bias)]
                 (py. (py/get-item new-w (builtins/slice 0 old-out)) copy_ old-w)
                 (py. (py/get-item new-b (builtins/slice 0 old-out)) copy_ old-b)))]
        (f/to-device (apply sequential new-modules) device)))))
