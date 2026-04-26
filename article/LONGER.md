## **LONGER: Scaling Up Long Sequence Modeling in** **Industrial Recommenders**



Zheng Chai*
chaizheng.cz@bytedance.com
ByteDance
Hangzhou, China


Huizhi Yang*
yanghuizhi@bytedance.com
ByteDance
Beijing, China


Di Chen
chendi.666@bytedance.com
ByteDance
Beijing, China


Lele Yu
yulele@bytedance.com
ByteDance
San Jose, USA


Xiang Sun
sunxiang.0@bytedance.com
ByteDance
Beijing, China



Qin Ren*
renqin.97@bytedance.com
ByteDance
Beijing, China


Bo Han*
hanbo.1990@bytedance.com
ByteDance
Shanghai, China


Hui Lu
luhui.xx@bytedance.com
ByteDance
Hangzhou, China


Xionghang Xie
xiexionghang@bytedance.com
ByteDance
Beijing, China


Yaocheng Tan
tanyaocheng@bytedance.com
ByteDance
Beijing, China



Xijun Xiao*
xiaoxijun@bytedance.com
ByteDance
Beijing, China


Sijun Zhang
zhangsijun.randyz@bytedance.com
ByteDance
Beijing, China


Wenlin Zhao
zhaowenlin@bytedance.com
ByteDance
Beijing, China


Shiru Ren
renshiru2000@gmail.com
ByteDance
Beijing, China


Peng Xu
xupeng@bytedance.com
ByteDance
San Jose, USA



Yuchao Zheng [†]

zhengyuchao.yc@bytedance.com
ByteDance
Beijing, China


**Abstract**


Modeling ultra-long user behavior sequences is critical for capturing both long- and short-term preferences in industrial recommender systems. Existing solutions typically rely on two-stage retrieval or indirect modeling paradigms, incurring upstream-downstream
inconsistency and computational inefficiency. In this paper, we
present **LONGER**, a Long-sequence Optimized traNsformer for
GPU-Efficient Recommenders. LONGER incorporates (i) a global
token mechanism for stabilizing attention over long contexts, (ii)


*These authors contributed equally.
†Corresponding Author.


Permission to make digital or hard copies of all or part of this work for personal or
classroom use is granted without fee provided that copies are not made or distributed
for profit or commercial advantage and that copies bear this notice and the full citation
on the first page. Copyrights for components of this work owned by others than the
author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or
republish, to post on servers or to redistribute to lists, requires prior specific permission
and/or a fee. Request permissions from permissions@acm.org.
_RecSys ’25, Prague, Czech Republic_
© 2025 Copyright held by the owner/author(s). Publication rights licensed to ACM.
ACM ISBN 979-8-4007-1364-4/2025/09
[https://doi.org/10.1145/3705328.3748065](https://doi.org/10.1145/3705328.3748065)



Di Wu
di.wu@bytedance.com
ByteDance
Beijing, China


a token merge module with lightweight InnerTransformers and
hybrid attention strategy to reduce quadratic complexity, and (iii) a
series of engineering optimizations, including training with mixedprecision and activation recomputation, KV cache serving, and
the fully synchronous model training and serving framework for
unified GPU-based dense and sparse parameter updates. LONGER
consistently outperforms strong baselines in both offline metrics
and online A/B testing in both advertising and e-commerce services
at ByteDance, validating its consistent effectiveness and industriallevel scaling laws. Currently, LONGER has been validated and
fully deployed across dozens of real-world influential scenarios
at ByteDance, serving billions of users.


**CCS Concepts**


- **Information systems** → **Recommender systems** .


**Keywords**


Ultra-Long Sequence Modeling, Industrial Recommenders, Scaling
Law


RecSys ’25, September 22–26, 2025, Prague, Czech Republic Chai et al.



**ACM Reference Format:**
Zheng Chai*, Qin Ren*, Xijun Xiao*, Huizhi Yang*, Bo Han*, Sijun Zhang, Di
Chen, Hui Lu, Wenlin Zhao, Lele Yu, Xionghang Xie, Shiru Ren, Xiang Sun,
Yaocheng Tan, Peng Xu, Yuchao Zheng [†], and Di Wu. 2025. LONGER: Scaling
Up Long Sequence Modeling in Industrial Recommenders. In _Proceedings_
_of the Nineteenth ACM Conference on Recommender Systems (RecSys ’25),_
_September 22–26, 2025, Prague, Czech Republic._ ACM, New York, NY, USA,
[10 pages. https://doi.org/10.1145/3705328.3748065](https://doi.org/10.1145/3705328.3748065)


**1** **Introduction**


In recommendation systems, ultra-long user historical behavior
sequences comprehensively encapsulate both long-term and shortterm user preferences[7, 8]. While early sequential modeling architectures have been extensively studied and widely adopted in
both academia and industry, their applications remain largely confined to short-sequence scenarios (sequence lengths of 10 [2] - 10 [3] ).
Fully modeling long sequences (length - 10 [3] ) offers significant
benefits for recommendation accuracy and diversity, and helps mitigate the information cocoon phenomenon. However, due to the
computational constraints, current industry _𝑑𝑒𝑓𝑎𝑐𝑡𝑜_ practices for
long-sequence modeling primarily adopt the following strategies:

  - Two-stage retrieval. Select top- _𝑘_ items (typically _𝑘_ at 10 [2] )
from the original ultra-long sequence that are most relevant
to the current candidate item, followed by end-to-end short
sequence modeling. The most representative works include
SIM[18] and TWIN[3, 21].

  - Pre-trained User Embeddings[9, 13, 31]. In industry, it is a
common practice to pre-train the entire ultra-long sequence
in a source model and derive a condensed user embedding
(UE), which can then be transferred to downstream recommendation models. Leveraging high-performance advanced
GPUs, this method supports pre-training with sequence of
up to 10 [3] length and multiple-layered transformers.

  - Memory-augmented Models. The multi-channel user interest
memory network (MIMN) [17] offers a neural Turing machine and memory induction unit-based structure for user sequence memorizing, and large memory network (LMN)[14]
presents a lightweight structure with product quantizationbased decomposition. The memory augmented recommendation model (MARM) [15] proposes a memory-for-computation
trade-off paradigm, which caches the intermediate results
from computationally intensive modules.

While these strategies significantly improve computational efficiency, they inevitably sacrifice raw full-sequence information due
to the upstream-downstream inconsistency or the indirect perception of the original ultra-long sequence, and thus these approaches
essentially provide an intermediate stage in the evolution toward
end-to-end long-sequence modeling.
Recently, the rapid advancement of large language models, exemplified by GPT [19], has established scaling laws - empirical
principles predicting performance improvements with increased
model size, data volume, and computility. These scaling laws have
recently guided innovations in recommendation systems. For example, HSTU [25] consists of a stack of identical self-attention layers
connected by residual connections for modeling long sequences,
which shows better performance than vanilla Transformer architectures. Wukong[26] develops a stacked factorization machine and



linear compression block based architecture for interaction, and
validates the scaling laws in recommendation.
At the same time, with the rapid advancements in computing
infrastructure (e.g., GPU FLOPs/Memory, engineering large-scale
computing platforms and frameworks), it has excitingly enabled us
to pioneer an end-to-end ultra-long sequence modeling paradigm in
industrial-scaled recommendation systems. Therefore, advancing
end-to-end modeling of ultra-long sequences, along with continuously scaling sequence length and refining the architecture for
long-sequence modeling, represents a critical imperative for next
generation sequence modeling frameworks.
To this end, we propose the Long-sequence Optimized traNsformer for GPU-Efficient Recommenders, i.e., **LONGER** . In the
framework, we organize the sequence input as the global tokens
and raw sequences, based on which an inner-transformer based
token merge methodology is developed for effectively reducing computing budget. Besides, as there is generally a lot of noise present in
users’ ultra long sequences, we utilize an efficient hybrid attention
strategy for improving computational efficiency while maintaining
model performance. Besides, to fully deploy LONGER at an industrial level with billion-user scale, we present a series of engineering
optimizations, including a fully synchronous training and serving
framework with mixed-precision and activation recomputation,
and a KV cache serving strategy. Overall, the contributions are
mainly summarized as follows:


  - We present LONGER, a long-sequence optimized transformer
structure for GPU-efficient recommenders. It presents an industrial GPU-efficient viewpoint by optimizing transformer
structures and scales up user sequence modeling length to
10,000 in an end-to-end manner in industry.

  - LONGER sufficiently improves computational efficiency through
token merge and hybrid attention strategies, which reduce
~50% FLOPs and are validated to be almost lossless in performance. Besides, a fully-optimized industrial training and
serving framework is devised for further improved GPU
computational efficiency and online deployments.

  - Thorough experiments are conducted to validate the efficacy.
Offline experiments on a billion-scale industrial dataset, and
online A/B tests on two influential business scenarios at
Douyin [1] are conducted to validate its performance. Currently, LONGER has been extensively developed in dozens
of scenarios at ByteDance, affecting billions of users.


**2** **Related Work**

**2.1** **Traditional Short-Sequence Modeling**


To date, industrial recommendation systems predominantly adhere
to the combined modeling paradigm of both sequence modeling
and feature interaction[22, 24]. Within the framework, sequence
modeling has long played a pivotal role in depicting user preferences. Among the extensive research, a pivotal milestone emerged
with DIN [30]. The subsequent approaches including DIEN[29],
CAN[28], etc. Besides, multi-domain[2, 4], multi-interest[1, 11],
and sequence denoising methods[5, 20] are extensively approached
for different aspects in modeling user preferences. Noted that most


1An influential short-video platform with billion user-scale: https://www.douyin.com/


LONGER: Scaling Up Long Sequence Modeling in
Industrial Recommenders RecSys ’25, September 22–26, 2025, Prague, Czech Republic







































User Profiles, Context

& Cross Features



Candidate Item Features



Item Group 1 Item Group 2 Item Group 3 Item Group L // _K_


User Long Sequence (From Latest to Earliest)



Global Tokens



**Figure 1: LONGER Model Architecture.**


of such sophisticatedly designed structures are developed for short
sequence modeling, while the long sequence modeling methods
have later attracted increasing research attention.



_𝑃_ ( _𝑦_ = 1 | _𝑆𝑢,𝑢𝑑, 𝑣_ ) ∈[0 _,_ 1] (1)



**2.2** **Long-Sequence Modeling**


As has been discussed in the Introduction, the long-sequence modeling methods can be generally categorized into two-stage retrieval,
pre-trained user embedding, and memory-augmented models. Overall, the retrieval-based and pre-trained methods belong to a twostage strategy, and the memory-enhanced models generally require
long-term training periods to accumulate hit rates within the memory slots. Recently, some efforts have been made to directly model
long sequence [25, 27, 32]. However, a GPU-efficient long sequence
modeling remains underexplored in large-scale industrial recommender systems.


**3** **Methodology**

**3.1** **Problem Statement**


Let U and I denote the user and item sets, respectively. Given a
user _𝑢_ ∈U with raw behavior sequence _𝑆𝑢_ = [ _𝑖_ 1 [(] _[𝑢]_ [)] _, ...,𝑖𝐿_ [(] _[𝑢]_ [)] ] where

_𝑖𝑡_ [(] _[𝑢]_ [)] ∈I, user basic features _𝑢𝑑_ including user profiles, context
features, and cross features, and a target item _𝑣_ ∈I, the recommendation task aims to predict the click or convert probability:



where _𝑦_ ∈{0 _,_ 1} indicates whether _𝑢_ will interact with _𝑣_ . The
model learns this mapping through historical interaction data D =
{( _𝑆𝑢,𝑢𝑑, 𝑣,𝑦_ )} by optimizing the binary cross-entropy loss:



with _𝑦_ ˆ = _𝑓𝜃_ ( _𝑆𝑢, 𝑣_ ) being the predicted probability by the recommendation model.


**3.2** **Overall Framework**


Our proposed framework is designed to address the challenges of
modeling long and complex user behavior sequences in recommendation systems, while maintaining training and inference efficiency
at industrial scale. Figure 1 illustrates the overall architecture of our
proposed model, _LONGER_ . The framework integrates input generation, token merge, hybrid attention mechanisms, and trainingserving optimizations to enable efficient and scalable long-sequence
modeling.
First, we enhance the model input structure by introducing
_Global_ _Tokens_, which act as aggregated anchor representations



L = − [1]

|D|



∑︁

[ _𝑦_ log ˆ _𝑦_ + (1 − _𝑦_ ) log(1 − _𝑦_ ˆ)] (2)

( _𝑆𝑢,𝑢𝑑_ _,𝑣,𝑦_ )∈D


RecSys ’25, September 22–26, 2025, Prague, Czech Republic Chai et al.



(e.g., target item representation, user ID (UID) embedding) to facilitate global information fusion and stabilize attention distributions.
Next, we apply _Token Merge_ to compress long behavior sequences,
reducing computational complexity while retaining essential local
patterns. To further preserve intra-group dependencies, we introduce _InnerTrans_, a lightweight inner transformer applied within
merged token segments. The core model architecture, described
in the _LONGER Model Structure_, adopts a hybrid attention design
that combines cross causal-attention (to highlight salient parts of
the sequence) and stacked self causal-attention layers (to capture
higher-order dependencies across the sequence).
To ensure scalability and deployment feasibility, we incorporate
several engineering system-level optimizations. The framework
provides fully synchronous training and serving with unified dense
and sparse parameter storage on ultra-large-scale GPU clusters. We
further improve memory and compute efficiency with _Mixed Preci-_
_sion Training and Recompute_, enabling activation memory reduction
and customized numerical precision. Finally, during inference, we
deploy a _KV Cache Serving_ strategy that caches user sequence representations and reuses them across candidate scoring, significantly
reducing redundant computation.
Together, these components form a cohesive system that supports long-sequence modeling with high expressiveness and efficiency, and can be readily deployed in large-scale real-world recommendation scenarios.


**3.3** **Global Tokens**


We introduce _Global Tokens_ as auxiliary representations appended
to the input sequence to facilitate global information extraction
and anchoring. These tokens can include target item representation
tokens, learnable CLS tokens, UID embeddings, and high-order
compressed user–item interaction features. By design, global tokens
possess a full attention receptive field, allowing them to aggregate
contextual signals from the entire sequence while also influencing
all other sequence tokens.
This architectural augmentation serves two primary purposes.
First, global tokens function as centralized information anchors, enabling enhanced feature interactions between user history, contextual attributes, and candidate items. Second, they stabilize attention
dynamics in long sequences, particularly under sparse attention
configurations. As demonstrated in StreamLLM [23], incorporating
a small number of global tokens alleviates the “attention sink” effect,
where deeper attention layers disproportionately focus on early
tokens. These tokens act as anchor points that maintain attention
diversity and preserve long-range dependency modeling.


**3.4** **Token Merge**


Let _𝐿_ be the sequence length and _𝑑_ be the embedding dimension. Processing long behavior sequences (typically _𝐿_ ≥ 2000) with vanilla
Transformers imposes prohibitive computational costs due to the
quadratic attention complexity _𝑂_ ( _𝐿_ [2] _𝑑_ ), especially when _𝐿_ ≫ _𝑑_
(typically, _𝐿_ = 2000, _𝑑_ = 32 in industrial recommenders). Conventional solutions such as sequence truncation lead to the loss
of long-range dependencies. To address this, we propose a _Token_
_Merge_ strategy that groups adjacent tokens and compresses them



into shorter sequences, achieving a trade-off between model efficiency and representational fidelity. This strategy reduces the
sequence length by a factor of _𝐾_, effectively performing spatial
compression. The grouped token representations can be formed
via simple concatenation or further enhanced by incorporating
intra-group interactions through lightweight InnerTrans blocks.
This design provides a flexible trade-off between efficiency and
expressiveness, preserving local semantics while enabling global
modeling over a shorter sequence.
Given a standard-structured transformer encoder layer, the FLOPs
and parameters can be expressed as [16]:


FLOPsvanilla trans = 24 _𝐿𝑑_ [2] + 4 _𝐿_ [2] _𝑑_ (3)

Paramsvanilla trans = 12 _𝑑_ [2] + 13 _𝑑_ (4)


**Computational Complexity.** The attention complexity ratio before and after token merge is:



Merge Token = 24 _𝐿𝑑_ [2] _𝐾_ + [4] _[𝐿]_ _𝐾_ [2] _[𝑑]_

FLOPsvanilla 24 _𝐿𝑑_ [2] + 4 _𝐿_ [2] _𝑑_



FLOPsMerge Token



_𝐿𝑑_ _𝐾_ + _[𝐿]_ _𝐾_ _[𝑑]_ = 6 _𝑑𝐾_ + _𝐾_ _[𝐿]_

24 _𝐿𝑑_ [2] + 4 _𝐿_ [2] _𝑑_ 6 _𝑑_ + _𝐿_



_𝐾_
6 _𝑑_ + _𝐿_



For typical _𝐿_ = 2048, _𝑑_ = 32:


  - Vanilla Transformer: FLOPs ≈ 587M

  - Merging ( _𝐾_ = 4): FLOPs ≈ 336M (42.8% reduction)

**Parameter** **Expansion** Token merging reduces computational
complexity by shortening the sequence length, and simultaneously
increasing the number of parameters Θmerge, thereby improving
both efficiency and the model’s expressiveness, benefiting the overall model performance.

Θmerge = 12 _𝐾_ [2] _𝑑_ [2] + 13 _𝐾𝑑_ (5)


**InnerTrans.** To merge multiple adjacent tokens into one, simple
concatenation of tokens within a group may result in insufficient
interaction between tokens, potentially leading to the loss of finegrained details. To address this, we introduce InnerTrans, which
applies a transformer within each token group to enable local interactions. This approach ensures that the interactions within each
group are effectively captured without the loss of information that
typically occurs with direct concatenation. Due to the very small
dimension and sequence length, the computation budget of InnerTrans is quite limited in practice.


                       -                       M _𝑖_ = TransformerBlock [e _𝑖_ [1] _[, ...,]_ [ e] _𝑖_ _[𝐾]_ []] (6)


where M _𝑖_ denotes the representation of the _𝑖_ th group and e _[𝑘]_ _𝑖_ [denotes]
the _𝑘_ th item embedding in the _𝑖_ th group.


**3.5** **LONGER Model Structure**


In our model architecture, we use a hybrid attention mechanism
that combines both cross-attention and self-attention layers to
efficiently process the input sequences.


_3.5.1_ _Input Generation._ The input to the model consists of two
main components: global tokens and sequence tokens. The global
tokens, which represent contextual information (such as target
item features and user identifiers, as discussed in Section 3.3), are
concatenated with the sequence tokens to form the input.


LONGER: Scaling Up Long Sequence Modeling in
Industrial Recommenders RecSys ’25, September 22–26, 2025, Prague, Czech Republic



To better capture temporal dynamics in user behavior sequences,
we augment the sequence tokens with additional positional side
information. Specifically, two forms of positional encoding are
incorporated: (1) an absolute time-difference feature that quantifies
the temporal distance between each user interaction and the target
item is used as side information and concatenated to each item
embedding; and (2) a learnable absolute positional embedding that
encodes the position of each token within the sequence which is
added to the item embedding.
After the position encoding, the resultant tokens are passed
through a multi-layer perceptron (MLP) to generate their input
representations R ∈ R [(] _[𝑚]_ [+] _[𝐿]_ [)×] _[𝑑]_ = [G ∈ R _[𝑚]_ [×] _[𝑑]_ ; H ∈ R _[𝐿]_ [×] _[𝑑]_ ] where
G and H denote the global token and sequence token representations, respectively. The query matrix O is then constructed by
concatenating _𝑚_ global tokens G ∈ R _[𝑚]_ [×] _[𝑑]_ with the _𝑘_ sampled
sequence tokens HS ∈ R _[𝑘]_ [×] _[𝑑]_, which are selected from the full sequence tokens H based on a predefined sampling strategy. Similar
query compression ideas have also been explored in other research
fields, for example, Perceiver[10] and Q-Former[12], which adopt
a learnable token strategy for compression. In experiments, we
comprehensively compare different strategies, including taking the
most _recent 𝑘_ or _uniformly sampled tokens_, or initialize _𝑘_ _learnable_
_tokens_, and find that _recent 𝑘_ provides the best results. This hybrid
attention design is also motivated by the observation that model
performance exhibits strong marginal effects with respect to the
number of sequence tokens: sampling just 40% of the full sequence
retains over 95% of the performance improvement, while reducing
around 50% FLOPs (see Section 4). The composite query is then
constructed as:


O = [G; HS] (7)

This hybrid design focuses attention on both critical local behaviors
and global contextual signals, enabling the model to efficiently capture both specific sequence dependencies and broader contextual
information.


_3.5.2_ _Cross-Causal_ _Attention_ _(First_ _Layer)._ In the first attention
layer, we apply cross-causal attention using the query matrix O
generated in the previous step, and the input tokens R ∈ R [(] _[𝑚]_ [+] _[𝐿]_ [)×] _[𝑑]_ .
The cross-attention mechanism is computed as:


Q = OWQ _,_ K = RWK _,_ V = RWV (8)


                       - QK _𝑇_                       Attention(Q _,_ K _,_ V) = Softmax ~~√~~ + M V (9)


_𝑑_

where WQ, WK and WV represent the query, key, and value projections with shape R _[𝑑]_ [×] _[𝑑]_, and the mask matrix M is defined as:



_3.5.3_ _Self-Causal Attention (Subsequent Layers)._ After the crosscausal attention layer, the subsequent layers consist of several selfcausal attention blocks. These layers focus on learning the internal
relationships within the sampled tokens sequence, allowing the
model to capture dependencies and patterns within the tokens of
the behavior sequence itself. Each self-causal attention layer is
followed by an FFN, which helps in further processing the information learned by the attention mechanism. The self-causal attention
mechanism is computed using a similar formulation:


                        - QK _𝑇_                        SelfAttention(Q _,_ K _,_ V) = softmax ~~√~~ + M V (11)


_𝑑_


Here, the query, key, and value are obtained by applying separate
linear projections WQ, WK, WV to the output of the previous layer.


_3.5.4_ _Stacking and Compression._ The self-causal attention layers
are stacked _𝑁_ times to iteratively refine the representations of the
input sequence. After passing through these layers, the model produces a compressed output, which represents the final output of the
attention mechanism. This output is then used for the downstream
prediction task.



CrossAttn(O _,_ R) −→ SelfAttn(·) × _𝑁_
**���������������** **���������������** **��������������** **��������������**

 - �� - - �� compress long sequence high-order interactions



(12)



By using a combination of cross-attention in the first layer and
self-attention in subsequent layers, our model is able to efficiently
handle long sequences while leveraging both global context and
internal dependencies.


**3.6** **Training and Deployment Optimization**













**Figure 2: Training Framework**


_3.6.1_ _Training Framework._ Our training framework is a fully synchronous system designed for large-scale sparse models, tailored
to leverage the capabilities of modern high-performance GPUs.
Built upon a hardware–software co-design philosophy, it aims to
maximize computational throughput and memory efficiency in distributed training. The training pipeline begins with data ingestion
in batch or streaming form, followed by preprocessing through the
_Fountain_ module. The processed training data are then dispatched
to multiple GPU runners, where both dense and sparse parameters
are updated synchronously. This unified design facilitates effective
scaling across devices and nodes, providing a robust foundation for
training large-parameter models in production environments.



M _𝑖,𝑗_ =




0 _,_ if _𝑗_ ≥ _𝑖,_ where{ _𝑖, 𝑗_ } ∈[1 _,𝑚_ + _𝐿_ ]
(10)
−∞ _,_ otherwise



The causal mask design, on one hand, maintains temporal relevance between sequence items. On the other hand, it ensures the
invisibility from the sequence to the candidate item, enabling the
KV Cache Serving mechanism (see Section 3.6.3). After computing
the attention, the result is passed through a feed-forward network
(FFN) for further processing.


RecSys ’25, September 22–26, 2025, Prague, Czech Republic Chai et al.







A defining characteristic of the framework is its unified parameter storage and training architecture. Both dense and sparse parameters are stored and updated synchronously on GPU machines,
eliminating the need for external Parameter Server components.
To better accommodate the feature distribution patterns in recommendation systems, the framework adopts a hierarchical memory
system for sparse embedding, enabling efficient support for large
embedding tables. In this design, high-frequency features are stored
in high-bandwidth GPU memory (HBM), mid-frequency features
reside in CPU main memory (MEM), and low-frequency features
are offloaded to local solid-state drives (SSD). This stratified storage
layout is optimized to match the access characteristics of recommendation data, providing a practical trade-off between latency,
throughput, and capacity. The core innovation lies in fully colocating both computation and parameter storage on the GPU machines,
thereby reducing communication overhead and memory transfer
latency. This results in improved training throughput, reduced staleness, and enhanced convergence stability.


_3.6.2_ _Mixed Precision Training and Recompute._ To alleviate GPU
memory pressure during training, we adopt a recompute strategy
alongside mixed precision training. For gradient computation, we
use reverse-mode automatic differentiation, which is more efficient
than forward-mode but requires storing all intermediate activations from the forward pass. These activations can become a major
memory bottleneck. To address this, we support recomputing declarations at the model definition level, allowing selected activations
to be discarded during the forward pass and recomputed during the
backward pass. This trades computation for memory savings. As
native TensorFlow does not provide official support for recomputation, we implement it using the custom_gradient mechanism,
enabling fine-grained control through code-level annotations.
In addition, to reduce compute overhead caused by dense model
scaling, we adopt BF16/FP16-based mixed precision training. Users
can configure precision at the model level, applying higher precision to critical components and lower precision elsewhere. This
approach has shown substantial benefits in production workloads,
including +18% throughput, -16% training time, and -18% memory
usage on average, with up to -28% memory reduction in dense
layers.


_3.6.3_ _KV_ _Cache_ _Serving._ To improve inference efficiency when
scoring multiple candidates, motivated by M-FALCON [25], we introduce a KV caching mechanism that decouples the attention computation between user behavior tokens and the candidate-specific
global token. Since the user sequence remains the same across
candidates, its internal representation can be computed once and
reused.
Specifically, we split the attention input into two parts: (1) the
user sequence tokens, and (2) the global token associated with the
candidate item. The key and value projections of the user sequence
are precomputed and cached. For each candidate, only the attention
involving its global token and the cached user sequence is computed.
This leads to a two-stage inference process:


(1) Precompute and cache the key-value tensors of the user
sequence.



**Figure 3: KV Cache Serving**


(2) Compute attention between each candidate’s global token
and the cached user sequence.


As shown in Figure 3, this optimization avoids redundant computation and significantly reduces serving latency. In practice, it
improves online serving efficiency, reducing throughput degradation from as high as −40% to only −6 _._ 8%.


**4** **Experiments**

**4.1** **Experimental Setting**


We evaluate our model on the Conversion Rate (CVR) prediction
task in the Douyin Ads system, a real-world, large-scale industrial
advertising recommendation scenario. The dataset is constructed
from a subset of online user interaction logs collected between
October 16th, 2024 and February 23rd, 2025, comprising 5.2 billion samples over 130 consecutive days. Each sample includes user
demographic features like user ID (UID), gender, ultra-long user
behavior sequence, and a candidate ad item. The user behavior
sequences contain various interaction types, including page views,
clicks, and conversions, while item-side features cover ad content,
display context, and associated metadata. We adopt a temporally
consistent data split strategy: the first 123 days are used for training,
and the remaining 7 days are reserved for offline evaluation. This
setup aligns with real-world deployment practices and effectively
prevents future data leakage during model development.
For comparison, we evaluate our model against several strong
baselines, categorized by their ability to model short- or long-range
user behavior. Short-sequence methods include TWIN [3] and DIN
(Recent50) which rely on 50 interactions. Long-sequence methods,
including SumPooling, DIN[30], HSTU [25], and Transformer[6],
process extended behavior histories that often suffer from scalability
and efficiency issues in industrial environments. All models are
trained with the same preprocessing pipeline and hyperparameter
tuning, and experiments are conducted on a 48×A100s GPU cluster.


**4.2** **Overall Performance**


_4.2.1_ _Comparison_ _of_ _existing_ _methods._ We report model performance on the offline evaluation set using two standard metrics for
binary classification in recommendation systems: AUC (Area Under
the ROC Curve) and LogLoss. Table 1 summarizes the results across
multiple baselines and our proposed model. According to the table,
our model outperforms all baselines, achieving an AUC of 0.85290
and a LogLoss of 0.47103, which represents a relative improvement
of 1.57% in AUC compared to the base model, and improves the






LONGER: Scaling Up Long Sequence Modeling in
Industrial Recommenders RecSys ’25, September 22–26, 2025, Prague, Czech Republic


**Table 1: Evaluation of methods on industrial datasets**


Base SumPooling TWIN DIN (Recent50) DIN HSTU Transformer **LONGER**


**AUC** ↑ 0.83968 0.84201 0.84472 0.84698 0.84982 0.84994 0.85111 **0.85290**
**LogLoss** ↓ 0.48758 0.48538 0.48168 0.47830 0.47452 0.47490 0.47293 **0.47103**
Δ **AUC(%)**    - +0.28 +0.60 +0.87 +1.21 +1.22 +1.36 **+1.57**
Δ **LogLoss(%)**    - -0.45 -1.21 -1.90 -2.68 -2.60 -3.00 **-3.39**



**Table 2: Ablation Study on Query Quantity and Key Compo-**
**nents of LONGER.**


**FLOPs**
**Configuration** **AUC** ↑ **LogLoss** ↓ Δ **AUC** Δ **LogLoss**
**(** ×10 [9] **)**


LONGER (w/o Merge, 2000) 3.73 0.85111 0.47293 +1.36% -3.00%

+TokenMerge4(Concat, 500) 2.13 0.85232 0.47145 +1.51% -3.31%

+TokenMerge8(Concat, 250) 3.03 0.85291 0.47062 +1.58% -3.48%


_Based on LONGER with TokenMerge8_

+ InnerTrans 3.52 0.85332 0.47052 +1.63% -3.50%


_Varying Query Number (Sampling Recent 𝑘_ _items)_

Query number = 50 1.27 0.85235 0.47162 +1.51% -3.27%

Query number = 80 1.59 0.85248 0.47157 +1.52% -3.28%

**Query number = 100** **1.91** **0.85290** **0.47103** **+1.57%** **-3.39%**

Query number = 150 2.36 0.85290 0.47101 +1.57% -3.40%

Query number = 200 2.93 0.85331 0.47077 +1.62% -3.45%

Query number = 250 3.52 0.85332 0.47052 +1.63% -3.50%


_Query Selection Strategies_

Learnable 100 1.91 0.84946 0.47523 +1.17% -2.53%

Recent 100 1.91 0.85290 0.47103 +1.57% -3.39%

Uniform 100 1.91 0.85183 0.47215 +1.45% -3.16%

Recent50 + Rest Unif50 1.91 0.85255 0.47129 +1.53% -3.34%


AUC by 0.21% compared to the most competitive model, i.e., Transformer. It is noted that a 0.1% improvement is considered to be a
significant improvement that can affect the performance in online
A/B test in the industrial case. Besides, the proposed model also
demonstrates significantly higher efficiency compared to vanilla
Transformer (see Section 4.2.2). This improvement demonstrates
the effectiveness of our approach in capturing long-range behavior
dependencies while maintaining computational efficiency.


_4.2.2_ _Ablation study._ Table 2 presents an ablation study on the key
components and query-related configurations in _LONGER_ . We first
examine the impact of the TokenMerge module and the InnerTrans
component. Compared to the base model without merging, integrating TokenMerge (Concat, 250) reduces FLOPs from 3 _._ 73 × 10 [9] to
3 _._ 03 × 10 [9], while improving AUC by 1.58% and decreasing LogLoss
by 3.48%. Further incorporating InnerTrans brings additional gains,
achieving the best overall LogLoss of 0.47052 and a 1.63% AUC
improvement.
Next, we vary the number of queries ( _𝑘_ ) used to summarize recent user behaviors. The results show that increasing _𝑘_ generally
improves performance but also increases computation. Notably, using 100 queries achieves a strong trade-off, with an AUC of 0.85290
and a LogLoss of 0.47103—very close to the performance obtained
when using all queries ( _𝑘_ = 250), but with only 54% of the FLOPs.



This setting is highlighted in bold in Table 2, showing its practicality for real-world deployment where computational budgets are
critical.
Finally, we compare different query selection strategies. These
strategies can be viewed as different initialization methods for
the query set. Among them, using learnable queries (initialized
randomly) performs the worst (AUC = 0.84946). In contrast, directly
selecting the most recent 100 user behaviors (Recent 100) achieves
the best overall performance. Other strategies, such as uniform
sampling or combining recent and uniformly sampled items, yield
slightly lower AUC and higher LogLoss. These findings suggest
that initializing queries with informative behaviors—particularly
recent ones—is crucial for effectively capturing user intent in longsequence modeling.
Overall, the ablation study confirms that both architectural enhancements (e.g., TokenMerge, InnerTrans) and query-related strategies (e.g., query number and selection method) play critical roles
in balancing accuracy and efficiency. The findings validate that
_LONGER_ can achieve strong performance with reduced computational cost by carefully designing its key components and behavior
modeling pipeline. Such a configuration makes our method highly
suitable for large-scale industrial deployment, where low-latency
inference and system throughput are essential.


**4.3** **Scaling Analysis**


In this section, we present the scaling analysis of model performance with respect to sequence length, FLOPs, and the number
of parameters. The scaling behavior of these factors follows the
general form:


_𝑦_ = _𝛼𝑥_ _[𝛽]_ + _𝛾_ (13)


where _𝑦_ represents the performance metric (AUC and LogLoss), _𝑥_
represents the scaling factor (sequence length, FLOPs, or parameters), _𝛼_ and _𝛽_ are constants, and _𝛾_ represents a constant offset.


_4.3.1_ _Sequence Length._ We analyze how performance scales with
input sequence length across different model depths. As shown in
Figure 4, increasing the number of tokens consistently improves
AUC and reduces LogLoss, following a power-law trend. Deeper
models benefit more from longer sequences, but AUC improvement
slows with depth, indicating diminishing returns. The optimal depth
should balance model capacity and computational constraints.
Overall, longer sequences enhance performance, especially when
paired with an appropriately chosen depth. Beyond a certain depth,
further gains are marginal.


RecSys ’25, September 22–26, 2025, Prague, Czech Republic Chai et al.



0.854


0.853


0.852


0.851


0.855


0.854


0.853


0.852


0.851







0.474


0.473


0.472


0.471


0.470


|Col1|Col2|Col3|Col4|Col5|Col6|Col7|Col8|Col9|Col10|Col11|Col12|
|---|---|---|---|---|---|---|---|---|---|---|---|
|||||||||||||
|||||||||||||
|||||||||||||
|||||||||||||
|||||||||||||
||||||||Layer 1:y=<br>~~Layer 2:y=~~<br>|.84614x0.00<br>~~.84603x~~0.00<br>|1 (R 2 =0<br>1~~ (R ~~2 ~~=0~~<br>|.960)<br>~~.978)~~<br>||
||||||||<br>Layer 4:y=<br>|0.84555x0.00<br>0.|<br>1 (R 2 =0<br>01  2|.976)<br>||
||||||||~~Layer 10:y~~|~~0.84654x~~|~~ (R ~~ ~~=~~|~~0.98~~|~~)~~|
|||||||||||||


|Col1|Col2|Col3|Col4|Col5|Col6|Col7|Col8|Col9|Col10|Col11|Col12|Col13|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
||||||||||||||
||||||||||||||
||||||||||||||
|||||||||02 (R 2 =0.964)<br>03 (R 2 =0.982)<br>|||||
||<br> <br>|Layer<br>Layer<br>|1:y<br> 2:y<br>|=0.4<br>=0.4<br>|806<br>807<br>|6x <br>4x <br>|0.0<br> 0.0<br>|0.0<br> 0.0<br>|0.0<br> 0.0<br>|0.0<br> 0.0<br>|0.0<br> 0.0<br>|0.0<br> 0.0<br>|
||<br> <br>|<br>Layer<br>Layer|<br> 4:y<br> 10:|=0.4<br>y=0.|805<br>480|<br>6x <br>38x|<br> 0.0<br> 0.|<br>03 (R 2 =0.953)<br>003 (R 2 =0.988)|||||
||||||||||||||



300 1k 5k
Sequence Length (Tokens)



300 1k 5k
Sequence Length (Tokens)



**Figure 4: Scaling up sequence length in LONGER.**


**4.4** **Online A/B Tests**



|Col1|Col2|Col3|Col4|Col5|Col6|Col7|Col8|
|---|---|---|---|---|---|---|---|
|||||||||
|||||||||
|||||||||
|||||||||
|||||||||
|||||||||
|||||||||
||||y=0|.82983|x0.00|1 (R 2|=0.967)|
|||||||||


109 1010

FLOPs


**(b) FLOPs vs. AUC**





0.855


0.854


0.853


0.852


0.851


|Col1|Col2|Col3|Col4|Col5|Col6|Col7|
|---|---|---|---|---|---|---|
||||||||
||||||||
||||||||
||||||||
||||||||
||||||||
||||||||
||||||||
|||~~y=0.8371~~|~~x~~0.001|~~ (R ~~2|~~=0.~~|~~87)~~|
||||||||



106 107

Params


**(a) Params vs. AUC**



**Figure** **5:** **Scaling** **performance** **with** **respect** **to** **FLOPs** **and**
**model parameters.**


_4.3.2_ _Parameters._ We evaluate model capacity by scaling the hidden dimension size while fixing the number of layers to 2 and
the input sequence length to 2000. As shown in Figure 5(a), AUC
increases steadily with parameter count, following a strong powerlaw trend ( _𝑅_ [2] = 0 _._ 987). These results demonstrate that increasing
model width effectively enhances performance under fixed architecture, with no sign of saturation in the current parameter range.


_4.3.3_ _FLOPs._ We analyze model performance by varying the number of layers and sequence length while keeping the model dimensionality fixed at 32. As shown in Figure 5(b), AUC increases steadily
with FLOPs, following a strong power-law trend ( _𝑅_ [2] = 0 _._ 967). This
indicates that increasing computational resources enables the model
to process longer or more complex user behavior sequences, capturing higher-order dependencies and improving prediction accuracy,
even under a fixed model width.
These results suggest that increasing computational resources is
an effective way to improve performance, but the efficiency gain
should be balanced against the computational and memory constraints typically encountered in real-world systems.



In this section, we present the results of the online A/B tests, which
were conducted to evaluate the effectiveness of the proposed model
in real-world scenarios within both Douyin Ads and Douyin ECommerce Platforms, both of which are very influential commercial
platforms and attract billions of users. The baseline models in these
scenarios are already quite strong, making the observed improvements even more significant. The dual-domain testing allowed us
to evaluate the model’s generalization ability in both advertising
and e-commerce environments, which are critical components of
the platform’s ecosystem.


_4.4.1_ _Douyin Ads Platform._ This section presents the results of
the A/B test for Douyin Ads, where we evaluate the performance
of our model using two key metrics: ADSS (Advertiser Score) and
ADVV (Advertiser Value), which are the most important indicators
in industrial advertising systems. The test was conducted across
three advertisement formats: Live Streaming, Short Video, and Mall.
For Live Streaming, the model achieved a 1.063% improvement in
ADSS and a 1.168% improvement in ADVV. In the Short Video
format, ADSS is increased by 2.097%, while ADVV showed a 2.151%
improvement. In the Mall format, ADSS is improved by 1.816%, and
ADVV was increased by 1.407% . These results confirm that the
model effectively enhances performance across all advertisement
formats with consistent improvements.


**Table 3: Douyin Ads A/B Test Results**


**Advertise Type** **ADSS** **ADVV**


Live Streaming +1.063% +1.168%
Short Video +2.097% +2.151%
Mall +1.816% +1.407%


_4.4.2_ _Douyin_ _E-Commerce_ _Service._ For the A/B test on Douyin
E-Commerce, we evaluate the effectiveness of different content
formats using two key metrics: Order/U (the number of orders per


LONGER: Scaling Up Long Sequence Modeling in
Industrial Recommenders RecSys ’25, September 22–26, 2025, Prague, Czech Republic



user) and GMV/U (the gross merchandise volume per user). These
metrics help us understand the impact of the model not only on
total sales volume but also on user-level engagement and value generation. The results show significant improvements in both metrics.
For Live Streaming, Order/U is increased by 7.9222%, and GMV/U
is lifted by 6.5404%, indicating that live streaming contents have a
strong positive effect on both the number of orders and the value
generated per user. In the Short Video content, Order/U is improved
by 4.6125%, and GMV/U is increased by 5.2771%, demonstrating
the effectiveness of short video content in boosting overall sales
per user. These results highlight the substantial impact of both ad
formats, with Live Streaming showing notably larger improvements
in both Order/U and GMV/U.


**Table 4: Douyin E-commerce A/B Test Results**


**E-commerce Type** **Order / U** **GMV / U**


Live Streaming +7.9222% +6.5404%
Short Video +4.6125% +5.2771%


**5** **Conclusions**


In this paper, we presented **LONGER**, a Transformer-based framework designed for efficient and scalable modeling of ultra-long user
behavior sequences in industrial recommender systems. By introducing a series of architectural designs including global tokens,
token merge with InnerTrans, hybrid causal attention, and systemlevel optimizations including the GPU-synchronous framework,
mixed-precision and recomputation training, and KV cache serving, LONGER enables end-to-end ultra-long sequence modeling
under real-world industrial constraints. Extensive experiments on
industrial billion-scale datasets and online A/B tests across both
advertising and e-commerce domains validate its robustness and
generalizability at billion-user industrial scale. Notably, LONGER
achieves competitive accuracy while significantly reducing computational overhead, making it well-suited for deployment in latencysensitive production environments. Future work includes investigating more efficient sequence modeling techniques and improving
cross-domain behavior modeling in industry.


**References**


[1] Zheng Chai, Zhihong Chen, Chenliang Li, Rong Xiao, Houyi Li, Jiawei Wu, Jingxu
Chen, and Haihong Tang. 2022. User-aware multi-interest learning for candidate
matching in recommenders. In _Proceedings of the 45th international ACM SIGIR_
_conference on research and development in information retrieval_ . 1326–1335.

[2] Zheng Chai, Hui Lu, Di Chen, Qin Ren, Yuchao Zheng, and Xun Zhou. 2025.
Adaptive Domain Scaling for Personalized Sequential Modeling in Recommenders.
In _Proceedings of the 48th International ACM SIGIR Conference on Research and_
_Development in Information Retrieval_ . 4234–4238.

[3] Jianxin Chang, Chenbin Zhang, Zhiyi Fu, Xiaoxue Zang, Lin Guan, Jing Lu, Yiqun
Hui, Dewei Leng, Yanan Niu, Yang Song, et al. 2023. TWIN: TWo-stage interest
network for lifelong user behavior modeling in CTR prediction at kuaishou. In
_Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and_
_Data Mining_ . 3785–3794.

[4] Jianxin Chang, Chenbin Zhang, Yiqun Hui, Dewei Leng, Yanan Niu, Yang Song,
and Kun Gai. 2023. Pepnet: Parameter and embedding personalized network for
infusing with personalized prior information. In _Proceedings of the 29th ACM_
_SIGKDD Conference on Knowledge Discovery and Data Mining_ . 3795–3804.

[5] Huiyuan Chen, Yusan Lin, Menghai Pan, Lan Wang, Chin-Chia Michael Yeh,
Xiaoting Li, Yan Zheng, Fei Wang, and Hao Yang. 2022. Denoising self-attentive
sequential recommendation. In _Proceedings of the 16th ACM conference on recom-_
_mender systems_ . 92–101.




[6] Qiwei Chen, Huan Zhao, Wei Li, Pipei Huang, and Wenwu Ou. 2019. Behavior
sequence transformer for e-commerce recommendation in alibaba. In _Proceedings_
_of the 1st international workshop on deep learning practice for high-dimensional_
_sparse data_ . 1–4.

[7] Gabriel de Souza Pereira Moreira, Sara Rabhi, Jeong Min Lee, Ronay Ak, and
Even Oldridge. 2021. Transformers4rec: Bridging the gap between nlp and
sequential/session-based recommendation. In _Proceedings of the 15th ACM con-_
_ference on recommender systems_ . 143–153.

[8] Zhicheng He, Weiwen Liu, Wei Guo, Jiarui Qin, Yingxue Zhang, Yaochen Hu,
and Ruiming Tang. 2023. A Survey on User Behavior Modeling in Recommender
Systems. In _Proceedings of the Thirty-Second International Joint Conference on_
_Artificial Intelligence_ . 6656–6664.

[9] Yupeng Hou, Shanlei Mu, Wayne Xin Zhao, Yaliang Li, Bolin Ding, and Ji-Rong
Wen. 2022. Towards universal sequence representation learning for recommender
systems. In _Proceedings of the 28th ACM SIGKDD Conference on Knowledge Dis-_
_covery and Data Mining_ . 585–593.

[10] Andrew Jaegle, Felix Gimeno, Andy Brock, Oriol Vinyals, Andrew Zisserman,
and Joao Carreira. 2021. Perceiver: General perception with iterative attention.
In _International conference on machine learning_ . PMLR, 4651–4664.

[11] Chao Li, Zhiyuan Liu, Mengmeng Wu, Yuchi Xu, Huan Zhao, Pipei Huang,
Guoliang Kang, Qiwei Chen, Wei Li, and Dik Lun Lee. 2019. Multi-interest
network with dynamic routing for recommendation at Tmall. In _Proceedings of_
_the 28th ACM international conference on information and knowledge management_ .
2615–2623.

[12] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. 2023. Blip-2: Bootstrapping
language-image pre-training with frozen image encoders and large language
models. In _International conference on machine learning_ . PMLR, 19730–19742.

[13] Zhiwei Liu, Ziwei Fan, Yu Wang, and Philip S Yu. 2021. Augmenting sequential
recommendation with pseudo-prior items via reversely pre-training transformer.
In _Proceedings of the 44th international ACM SIGIR conference on Research and_
_development in information retrieval_ . 1608–1612.

[14] Hui Lu, Zheng Chai, Yuchao Zheng, Zhe Chen, Deping Xie, Peng Xu, Xun Zhou,
and Di Wu. 2025. Large Memory Network for Recommendation. In _Proceedings_
_of the ACM Web Conference_ . [doi:10.1145/3701716.3715514](https://doi.org/10.1145/3701716.3715514)

[15] Xiao Lv, Jiangxia Cao, Shijie Guan, Xiaoyou Zhou, Zhiguang Qi, Yaqiang Zang,
Ming Li, Ben Wang, Kun Gai, and Guorui Zhou. 2024. MARM: Unlocking the
Future of Recommendation Systems through Memory Augmentation and Scalable
Complexity. _arXiv preprint arXiv:2411.09425_ (2024).

[16] Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley,
Mostofa Patwary, Vijay Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti,
Julie Bernauer, Bryan Catanzaro, et al. 2021. Efficient large-scale language model
training on gpu clusters using megatron-lm. In _Proceedings of the international_
_conference for high performance computing, networking, storage and analysis_ . 1–15.

[17] Qi Pi, Weijie Bian, Guorui Zhou, Xiaoqiang Zhu, and Kun Gai. 2019. Practice
on long sequential user behavior modeling for click-through rate prediction.
In _Proceedings of the 25th ACM SIGKDD international conference on knowledge_
_discovery & data mining_ . 2671–2679.

[18] Qi Pi, Guorui Zhou, Yujing Zhang, Zhe Wang, Lejian Ren, Ying Fan, Xiaoqiang
Zhu, and Kun Gai. 2020. Search-based user interest modeling with lifelong
sequential behavior data for click-through rate prediction. In _Proceedings of the_
_29th ACM International Conference on Information & Knowledge Management_ .
2685–2692.

[19] Alec Radford, Karthik Narasimhan, Tim Salimans, and Ilya Sutskever.
2018. Improving Language Understanding by Generative Pre-Training.
(2018). [https://cdn.openai.com/research-covers/language-unsupervised/](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
[language_understanding_paper.pdf](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) OpenAI technical report.

[20] Yehjin Shin, Jeongwhan Choi, Hyowon Wi, and Noseong Park. 2024. An attentive inductive bias for sequential recommendation beyond the self-attention. In
_Proceedings of the AAAI Conference on Artificial Intelligence_, Vol. 38. 8984–8992.

[21] Zihua Si, Lin Guan, ZhongXiang Sun, Xiaoxue Zang, Jing Lu, Yiqun Hui, Xingchao
Cao, Zeyu Yang, Yichen Zheng, Dewei Leng, et al. 2024. Twin v2: Scaling ultralong user behavior sequence modeling for enhanced ctr prediction at kuaishou.
In _Proceedings_ _of_ _the_ _33rd_ _ACM_ _International_ _Conference_ _on_ _Information_ _and_
_Knowledge Management_ . 4890–4897.

[22] Ruoxi Wang, Bin Fu, Gang Fu, and Mingliang Wang. 2017. Deep & cross network
for ad click predictions. In _Proceedings of the ADKDD’17_ . 1–7.

[23] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike
Lewis. 2024. Efficient Streaming Language Models with Attention Sinks.
[arXiv:2309.17453 [cs.CL]](https://arxiv.org/abs/2309.17453) [https://arxiv.org/abs/2309.17453](https://arxiv.org/abs/2309.17453)

[24] Zhichen Zeng, Xiaolong Liu, Mengyue Hang, Xiaoyi Liu, Qinghai Zhou, Chaofei
Yang, Yiqun Liu, Yichen Ruan, Laming Chen, Yuxin Chen, et al. 2024. InterFormer:
Towards Effective Heterogeneous Interaction Learning for Click-Through Rate
Prediction. _arXiv preprint arXiv:2411.09852_ (2024).

[25] Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, et al. 2024. Actions speak louder than words:
Trillion-parameter sequential transducers for generative recommendations. _arXiv_
_preprint arXiv:2402.17152_ (2024).


RecSys ’25, September 22–26, 2025, Prague, Czech Republic Chai et al.




[26] Buyun Zhang, Liang Luo, Yuxin Chen, Jade Nie, Xi Liu, Daifeng Guo, Yanli Zhao,
Shen Li, Yuchen Hao, Yantao Yao, et al. 2024. Wukong: Towards a scaling law for
large-scale recommendation. _arXiv preprint arXiv:2403.02545_ (2024).

[27] Gaowei Zhang, Yupeng Hou, Hongyu Lu, Yu Chen, Wayne Xin Zhao, and JiRong Wen. 2024. Scaling law of large sequential recommendation models. In
_Proceedings of the 18th ACM Conference on Recommender Systems_ . 444–453.

[28] Guorui Zhou, Weijie Bian, Kailun Wu, Lejian Ren, Qi Pi, Yujing Zhang, Can Xiao,
Xiang-Rong Sheng, Na Mou, Xinchen Luo, et al. 2020. CAN: revisiting feature coaction for click-through rate prediction. _arXiv preprint arXiv:2011.05625_ (2020).

[29] Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang
Zhu, and Kun Gai. 2019. Deep interest evolution network for click-through rate
prediction. In _Proceedings of the AAAI conference on artificial intelligence_, Vol. 33.
5941–5948.




[30] Guorui Zhou, Xiaoqiang Zhu, Chenru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui
Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep interest network for click-through
rate prediction. In _Proceedings of the 24th ACM SIGKDD international conference_
_on knowledge discovery & data mining_ . 1059–1068.

[31] Kun Zhou, Hui Wang, Wayne Xin Zhao, Yutao Zhu, Sirui Wang, Fuzheng Zhang,
Zhongyuan Wang, and Ji-Rong Wen. 2020. S3-rec: Self-supervised learning for sequential recommendation with mutual information maximization. In _Proceedings_
_of the 29th ACM international conference on information & knowledge management_ .
1893–1902.

[32] Pablo Zivic, Hernan Vazquez, and Jorge Sánchez. 2024. Scaling Sequential Recommendation Models with Transformers. In _Proceedings of the 47th International_
_ACM_ _SIGIR_ _Conference_ _on_ _Research_ _and_ _Development_ _in_ _Information_ _Retrieval_ .
1567–1577.


