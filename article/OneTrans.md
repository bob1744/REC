## **OneTrans: Unified Feature Interaction and Sequence Modeling** **with One Transformer in Industrial Recommender**



Zhaoqi Zhang [∗]

Nanyang Technological University
ByteDance
Singapore, Singapore
zhaoqi.zhang@bytedance.com


Tianyu Wang
ByteDance
Singapore, Singapore
tianyu.wang01@bytedance.com



Haolei Pei [∗]

ByteDance
Singapore, Singapore
haolei.pei@bytedance.com


Yufei Feng
ByteDance
Hangzhou, China
fengyihui@bytedance.com



Jun Guo [∗]

ByteDance
Singapore, Singapore
jun.guo@bytedance.com


Hui Sun
ByteDance
Hangzhou, China
sunhui.sunh@bytedance.com



Shaowei Liu [†]

ByteDance
Singapore, Singapore
liushaowei.nphard@bytedance.com


**Abstract**


In recommendation systems, scaling up feature-interaction modules (e.g., Wukong, RankMixer) or user-behavior sequence modules
(e.g., LONGER) has achieved notable success. However, these efforts typically proceed on separate tracks, which not only hinders
bidirectional information exchange but also prevents unified optimization and scaling. In this paper, we propose OneTrans, a
unified Transformer backbone that simultaneously performs userbehavior sequence modeling and feature interaction. OneTrans
employs a unified tokenizer to convert both sequential and nonsequential attributes into a single token sequence. The stacked
OneTrans blocks share parameters across similar sequential tokens while assigning token-specific parameters to non-sequential
tokens. Through causal attention and cross-request KV caching,
OneTrans enables precomputation and caching of intermediate
representations, significantly reducing computational costs during
both training and inference. Experimental results on industrialscale datasets demonstrate that OneTrans scales efficiently with
increasing parameters, consistently outperforms strong baselines,
and yields a 5.68% lift in per-user GMV in online A/B tests.


**CCS Concepts**


- **Information systems** → **Information retrieval** ; **Recommender**
**systems** ;


**Keywords**


Recommender System, Ranking Model, Scaling Laws


∗These authors contributed equally.
†Corresponding author.


[This work is licensed under a Creative Commons Attribution 4.0 International License.](https://creativecommons.org/licenses/by/4.0)

_Conference acronym ’XX, Woodstock, NY_

© 2025 Copyright held by the owner/author(s).
ACM ISBN 978-1-4503-XXXX-X/18/06



Aixin Sun [†]

Nanyang Technological University
Singapore, Singapore
axsun@ntu.edu.sg


**ACM Reference Format:**

Zhaoqi Zhang, Haolei Pei, Jun Guo, Tianyu Wang, Yufei Feng, Hui Sun,
Shaowei Liu, and Aixin Sun. 2025. OneTrans: Unified Feature Interaction
and Sequence Modeling with One Transformer in Industrial Recommender.
In _Proceedings of Make sure to enter the correct conference title from your_
_rights confirmation email (Conference acronym ’XX)._ ACM, New York, NY,
USA, 9 pages.


**1** **Introduction**


Recommendation systems (RecSys) play a fundamental role in various information services, such as e-commerce [9, 35], streaming
media [2, 20, 28] and social networks [31, 32]. Industrial RecSys
generally adopt a cascaded ranking architecture [6, 16, 22]. First, a
recall stage selects hundreds of candidates from billion-scale corpora [13, 36]. Then, a ranking stage scores each candidate and
returns the top- _𝑘_ items [11, 27, 28, 32, 37]. Deep Learning Recommendation Models (DLRMs) [19] are widely adopted in the ranking
stage of industrial recommenders.
We focus on the ranking stage in this paper, following the DLRMstyle ranking paradigm. For ranking, mainstream approaches iterate
on two separate modules: (a) _sequence_ _modeling_, which encodes
user multi-behavior sequences into candidate-aware representations using local attention or Transformer encoders [1, 14, 25, 35],
and (b) _feature interaction_, which learns high-order crosses among
non-sequential features (e.g., user profile, item profile, and context)
via factorization, explicit cross networks, or attention over feature
groups [11, 12, 27, 37]. As shown in Fig. 1(a), these approaches
typically encode user behaviors into a _compressed_ sequence representation, then concatenate it with non-sequential features and
apply a feature-interaction module to learn higher-order interaction; we refer to this design as the _encode-then-interaction_ pipeline.
The success of large language models (LLMs) demonstrates that
scaling model size (e.g., parameter size, training data) yields predictable gains in performance [15], inspiring similar investigations


Accepted at The Web Conference 2026 (WWW 2026). Camera-ready version
forthcoming.




--- end of page=0 ---

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY Zhang et al.












|Multi-task Tower<br>Feature Interaction Block<br>Compressed Seq<br>Sequence Modeling Block|Col2|
|---|---|
|||
|**Sequential Features**|**Non-Seq Features**|


|Multi-task Tower<br>OneTrans Stack|Col2|Col3|Col4|
|---|---|---|---|
|**Tokenizer**|**Tokenizer**|**Tokenizer**|**Tokenizer**|
|||||
|**Sequential Features**|**Sequential Features**|**Non-Seq Features**|**Non-Seq Features**|



(a) Conventional Approach (b) OneTrans


**Figure 1: Architectural comparison. (a) Conventional** _**encode-**_

_**then-interaction**_ **pipeline** **encodes** **sequential** **features** **and**

**merges** **non-sequential** **features** **before** **a** **post-hoc** **feature**

**interaction block. (b) OneTrans performs joint modeling of**

**both sequential and non-sequential features within a single**

**OneTrans (Transformer-style) stack.**


within RecSys [1, 32, 37]. For feature interaction, Wukong [32]
stacks Factorization Machine blocks with linear compression to
capture high-order feature interactions and establishes scaling laws,
while RankMixer [37] achieves favorable scaling through hardwarefriendly token-mixing with token-specific feed-forward networks
(FFNs). For sequence modeling, LONGER[1] applies causal Transformers to long user histories and shows that scaling depth and
width yields monotonic improvements. Although effective in practice, separating sequence modeling and feature interaction as independent modules introduces two major limitations. First, the
encode-then-interaction pipeline restricts bidirectional information
flow, limiting how static/context features shape sequence representations [30]. Second, module separation fragments execution and
increases latency, whereas a single Transformer-style backbone
can reuse LLM optimizations e.g., KV caching, memory-efficient
attention, and mixed precision, for more effective scaling [11].
In this paper, we propose **OneTrans**, an innovative architectural paradigm with a unified Transformer backbone that jointly
performs user-behavior sequence modeling and feature interaction.
As shown in Fig. 1(b), OneTrans enables bidirectional information exchange within the unified backbone. It employs a unified
tokenizer that converts both _sequential_ features (diverse behavior sequences) and _non-sequential_ features (static user/item and
contextual features) into a single token sequence, which is then
processed by a pyramid of stacked OneTrans blocks, a Transformer
variant tailored for industrial RecSys. To accommodate the diverse
token sources in RecSys, unlike the text-only tokens in LLMs, each
OneTrans block adopts a _mixed_ parameterization similar to HiFormer [11]. Specifically, all _sequential_ tokens (from sequential
features) share a single set of Q/K/V and FFN weights, while each
_non-sequential_ token (from non-sequential features) receives _token-_
_specific_ parameters to preserve its distinct semantics.
Unlike conventional encode-then-interaction frameworks, OneTrans eliminates the architectural barrier between _sequential_ and
_non-sequential_ features through a unified causal Transformer backbone. This formulation brings RecSys scaling in line with LLM
practices: the _entire_ model can be scaled by adjusting backbone
depth and width, while seamlessly inheriting mature LLM optimizations, such as FlashAttention [7], and mixed precision training [17].



Particularly, cross-candidate and cross-request KV caching [1] reduces the time complexity from _𝑂_ ( _𝐶_ ) to _𝑂_ (1) for sessions with _𝐶_
candidates, making large-scale OneTrans deployment feasible.
In summary, our main contributions are fourfold: **(1) Unified**
**framework.** We present OneTrans, a single Transformer backbone for ranking, equipped with a _unified tokenizer_ that encodes
sequential and non-sequential features into one token sequence, and
a _unified Transformer block_ that jointly performs sequence modeling
and feature interaction. **(2) Customization for recommenders.**
To bridge the gap between LLMs and RecSys tasks, OneTrans
introduces a _mixed parameterization_ that allocates token-specific
parameters to diverse non-sequential tokens while sharing parameters for all sequential tokens. **(3) Efficient training and serving.**
We improve efficiency with a _pyramid strategy_ that progressively
prunes sequential tokens and a _cross-request KV Caching_ that reuses
user-side computations across candidates. In addition, we adopt
LLM optimizations such as FlashAttention, mixed-precision training, and half-precision inference to further reduce memory and
compute. **(4) Scaling and deployment.** OneTrans demonstrates
near log-linear performance gains with increased model size, providing evidence of a scaling law in real production data. When
deployed online, it achieves statistically significant lifts on business
KPIs while maintaining production-grade latency.


**2** **Related Work**


Early RecSys like DIN [35] and its session-aware variants (DSIN) [9]
use local attention to learn candidate-conditioned summaries of
user histories, but compress behaviors into fixed-length vectors
per candidate, limiting long-range dependency modeling [34]. Selfattentive methods like SASRec [14], BERT4Rec [25], and BST [4]
eliminate this bottleneck by letting each position attend over the
full history and improve sample efficiency with bidirectional masking. Recently, as scaling laws [15] in RecSys are increasingly explored, LONGER [1] pushes sequence modeling toward industrial
scales by targeting ultra-long behavioral histories with efficient
attention and serving-friendly designs. However, in mainstream
pipelines these sequence encoders typically remain _separate_ from
the feature-interaction stack, leading to late fusion rather than joint
optimization with static contextual features [30].
On the feature-interaction side, early RecSys rely on manually engineered cross-features or automatic multiplicative interaction layers. Classical models such as Wide&Deep [5], FM/DeepFM [3, 12],
and DCN/DCNv2 [26, 27] provide efficient low-order or boundeddegree interactions. However, as recent scaling studies observe [32],
once the model stacks enough cross layers, adding more stops helping: model quality plateaus instead of continuing to improve. To
overcome the rigidity of preset cross forms, attention-based approaches automatically learn high-order interactions. AutoInt [24]
learns arbitrary-order relations, and HiFormer [11] introduces groupspecific projections to better capture heterogeneous, asymmetric interactions. With scaling up increasingly applied to _feature-_
_interaction_ modules, large-scale systems such as Wukong [32] demonstrate predictable gains by stacking FM-style interaction blocks with
linear compression, while RankMixer [37] achieves favorable scaling via parallel token mixing and sparse MoE under strict latency
budgets. However, these interaction modules typically adhere to the




--- end of page=1 ---

OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer in Industrial Recommender Conference acronym ’XX, June 03–05, 2018, Woodstock, NY














|Task Tower<br>OneTrans Pyramid Stack OneTrans Block x N<br>OneTrans Block x N<br>OneTrans Block x N<br>SEP SEP<br>S tokens NS tokens<br>Sequential Tokenizer Non-Seq Tokenizer|Col2|Col3|Output<br>+<br>Mix FFN<br>RMSNorm<br>+<br>Pos Emb CausalM Aix ttention<br>RMSNorm<br>xN<br>NS/S tokens|Col5|Mix FFN<br>FFN FFN FFN|
|---|---|---|---|---|---|
|Sequential Tokenizer<br>Non-Seq Tokenizer<br>SEP<br>SEP<br>_NS tokens_<br>_S tokens_<br>OneTrans Block x N<br>OneTrans Block x N<br>OneTrans Block x N<br>Task Tower<br>_OneTrans Pyramid Stack_|Sequential Tokenizer<br>Non-Seq Tokenizer<br>SEP<br>SEP<br>_NS tokens_<br>_S tokens_<br>OneTrans Block x N<br>OneTrans Block x N<br>OneTrans Block x N<br>Task Tower<br>_OneTrans Pyramid Stack_|Sequential Tokenizer<br>Non-Seq Tokenizer<br>SEP<br>SEP<br>_NS tokens_<br>_S tokens_<br>OneTrans Block x N<br>OneTrans Block x N<br>OneTrans Block x N<br>Task Tower<br>_OneTrans Pyramid Stack_|NS/S tokens<br>RMSNorm<br>RMSNorm<br>Mix FFN<br>Mix<br>Causal Attention<br>Output<br>**xN**<br>**+**<br>**+**<br>Pos Emb||_Mix Causal Attention_<br>QKV<br>QKV<br>QKV<br>Multi Head Attention|
|||||||



(a) OneTrans Framework (b) OneTrans Block (c) Mix Parameterization


**Figure** **2:** **System** **Architecture.** **(a)** **OneTrans** **overview.** **Sequential** **(S,** **blue)** **and** **non-sequential** **(NS,** **orange)** **features** **are**

**tokenized separately. After inserting [SEP] between user behavior sequences, the unified token sequence is fed into stacked**

_**OneTrans Pyramid Blocks**_ **that progressively shrink the token length until it matches the number of NS tokens. (b) OneTrans**

**Block: a causal pre-norm Transformer Block with RMSNorm,** _**Mixed Causal Attention**_ **and** _**Mixed FFN**_ **. (c) “Mixed” = mixed**

**parameterization: S tokens share one set of QKV/FFN weights, while each NS token receives its own token-specific QKV/FFN.**



_interaction_ paradigm, which pushes interactions to a separate stage
and blocks unified optimization with user sequence modeling [30].
To date, progress in RecSys has largely advanced along two
independent tracks: sequence modeling and feature interaction.
InterFormer [30] attempts to bridge this gap through a summarybased bidirectional cross architecture that enables mutual signal
exchange between the two components. However, it still maintains
them as separate modules, and the cross architecture introduces
both architectural complexity and fragmented execution. Without
a unified backbone for joint modeling and optimization, scaling the
system as an integrated whole remains challenging.
Recent work on Generative Recommenders (GRs) frames recommendation as sequential transduction and proposes efficient
long-context backbones such as HSTU [31]. This line is complementary to DLRMs that rely on rich non-sequential (NS) features.


**3** **Methodology**


Before detailing our method, we briefly describe the task setting.
In a cascaded industrial RecSys, each time the recall stage returns a
candidate set (typically hundreds of candidate items) for a user _𝑢_ .
The ranking model then predicts a score to each candidate item _𝑖_ :

_𝑦_ ˆ _𝑢,𝑖_ = _𝑓_ [�] _𝑖_ �� NS _,_ S; Θ� (1)


where NS is a set of non-sequential features derived from the
user, the candidate item, and the context; S is a set of historical
behavior sequences from the user; and Θ are trainable parameters.
Common task predictions include the click-through rate (CTR) and
the post-click conversion rate (CVR).

CTR _𝑢,𝑖_ = _𝑃_ [�] click = 1 �� NS _,_ S; Θ� _,_

(2)
CVR _𝑢,𝑖_ = _𝑃_ [�] conv = 1 �� click = 1 _,_ NS _,_ S; Θ� _._



**3.1** **OneTrans Framework Overview**


As illustrated in Fig. 2(a), OneTrans employs a _unified tokenizer_ that
maps sequential features S to S-tokens, and non-sequential features
NS to NS-tokens. A _pyramid-stacked Transformer_ then consumes
the unified token sequence jointly within a single computation
graph. We denote the initial token sequence as


X [(][0][)] = �S-tokens ; NS-tokens� ∈ R [(] _[𝐿]_ [S][+] _[𝐿]_ [NS] [)×] _[𝑑]_ _._ (3)


This token sequence is constructed by concatenating _𝐿_ S number
of S-tokens and _𝐿_ NS number of NS-tokens, with all tokens having
dimensionality _𝑑_ . Note that, the S-tokens contain learnable [SEP]
tokens inserted to delimit boundaries between different kind of
user-behavior sequences. As shown in Fig. 2(b), each OneTrans
block progressively refines the token states through:


                 Z [(] _[𝑛]_ [)] = MixedMHA Norm [�] X [(] _[𝑛]_ [−][1][)] [��] + X [(] _[𝑛]_ [−][1][)] _,_ (4)


                X [(] _[𝑛]_ [)] = MixedFFN Norm [�] Z [(] _[𝑛]_ [)] [��] + Z [(] _[𝑛]_ [)] _._ (5)


Here, MixedMHA (Mixed Multi-Head Attention) and MixedFFN
(Mixed Feed-Forward Network) adopt a mixed parameterization
strategy (see Fig. 2(c)) sharing weights across sequential tokens,
while assigning separate parameters to non-sequential tokens in
both the attention and feed-forward layers.
A unified causal mask enforces autoregressive constraints, restricting each position to attend only to preceding tokens. Specifically, NS-tokens are permitted to attend over the entire history of
S-tokens, thereby enabling comprehensive cross-token interaction.
By stacking such blocks with pyramid-style tail truncation applied
to S-tokens, the model progressively distills compact high-order




--- end of page=2 ---

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY Zhang et al.



information into the NS-tokens. The final token states are then
passed to task-specific heads for prediction.
By unifying non-sequential and sequential features into a unified token sequence and modeling them with a causal Transformer,
OneTrans departs from the conventional _encode-then-interaction_
pipeline. This unified design naturally enables (i) _intra-sequence_
interactions within each behavior sequence, (ii) _cross-sequence_ interactions across multiple sequences, (iii) _multi-source feature_ interactions among item, user, and contextual features, and (iv) _sequence-_
_feature_ interactions, _all within a single Transformer stack_ .
The unified formulation enables us to seamlessly inherit mature
LLM engineering optimizations, including KV caching and memoryefficient attention, thereby substantially reducing inference latency.
We argue this unified formulation is well suited to tackling multisequence and cross-domain recommendation challenges in a single,
and scalable architecture. Next, we detail the design.


**3.2** **Features and Tokenization**


To construct the initial token sequence X [(][0][)], OneTrans first applies
a feature preprocessing pipeline that maps all raw feature inputs
into embedding vectors. These embeddings are then partitioned into
(i) a multi-behavior _sequential_ subset and (ii) a _non-sequential_ subset
representing user, item, or context features. Separate tokenizers are
applied to each subset.


_3.2.1_ _Non-Sequential Tokenization._ Non-sequential features NS
include both numerical inputs (e.g., price, CTR) and categorical inputs (e.g., user ID, item category). All features are either bucketized
or one-hot encoded and then embedded. Since industrial systems
typically involve hundreds of features with varying importance,
there are two options for controlling the number of non-sequential
tokens, denoted by _𝐿𝑁𝑆_ :


**Group-wise Tokenizer** (aligned with RankMixer [37]). Features
are manually partitioned into semantic groups {g1 _, . . .,_ g _𝐿𝑁𝑆_ }. Each
group is concatenated and passed through a group-specific MLP:


NS-tokens = - MLP1 (concat(g1)) _, . . .,_ MLP _𝐿𝑁𝑆_ (concat(g _𝐿𝑁𝑆_ )) - _._
(6)


**Auto-Split Tokenizer** . Alternatively, all features are concatenated
and projected once by a single MLP, then split:


                -                 NS-tokens = split MLP(concat(NS)) _,_ _𝐿𝑁𝑆_ _._ (7)


Auto-Split Tokenizer reduces kernel launch overhead compared
with Group-wise approach, by using a single dense projection. We
will evaluate both choices through experiments.
Ultimately, non-sequential tokenization yields _𝐿𝑁𝑆_ number of
non-sequential tokens, each of dimensionality _𝑑_ .


_3.2.2_ _Sequential Tokenization._ OneTrans accepts multi-behavior
sequences as


S = {S1 _, . . .,_ S _𝑛_ } _,_ S _𝑖_ = �e _𝑖_ 1 _, . . .,_ e _𝑖𝐿𝑖_     - _._ (8)


Each sequence S _𝑖_ consists of _𝐿𝑖_ number of event embeddings e,
which is constructed by concatenating the item ID with its corresponding side information like item category and price.
Multi-behavior sequences can vary in their raw dimensionality.
Hence, for each sequence S _𝑖_, we use one shared projection MLP _𝑖_ to



convert its all event e _𝑖𝑗_ as a common dimensionality _𝑑_ :


S˜ _𝑖_ =           - MLP _𝑖_ (e _𝑖_ 1) _, . . .,_ MLP _𝑖_ (e _𝑖𝐿𝑖_ )           - ∈ R _[𝐿][𝑖]_ [×] _[𝑑]_ _._ (9)


Aligned sequences S [˜] _𝑖_ are merged into a single token sequence by
one of two rules: 1) _Timestamp-aware_ : interleave all events by time,
with sequence-type indicators; 2) _Timestamp-agnostic_ : concatenate
sequences by event impact, e.g., purchase → add-to-cart → click,
inserting learnable [SEP] tokens between sequences. In the latter,
behaviors with higher user intent are placed earlier in the sequence.
Ablation results indicate that, when timestamps are available, the
timestamp-aware rule outperforms the impact-ordered alternative.
Formally, we have:



Attention uses a standard _causal_ mask, with NS-tokens placed
_after_ S-tokens. This induces: (1) **S-side.** Each S-token attends only
to earlier _𝑆_ positions. For _timestamp-aware_ sequences, every event
conditions on its history; for _timestamp-agnostic_ sequences (ordered by intent, e.g., purchase → add-to-cart → click/impression),
causal masking lets high-intent signals inform and filter later lowintent behaviors. (2) **NS-side.** Every NS-token attends to the _entire_
_𝑆_ history, effectively a target-attention aggregation of sequence
evidence, and to _preceding_ NS-tokens, increasing token-level interaction diversity. (3) **Pyramid support.** On both S and NS sides,
causal masking progressively concentrates information toward later
positions, naturally supporting the pyramid schedule that prunes
tokens layer by layer, to be detailed shortly.



S-Tokens = Merge [�] S [˜] 1 _, . . .,_ S [˜] _𝑛_ - ∈ R _𝐿𝑆_ × _𝑑,_ _𝐿𝑆_ =


**3.3** **OneTrans Block**



_𝑛_
∑︁

_𝐿𝑖_ + _𝐿_ SEP _._ (10)
_𝑖_ =1



As shown in Fig. 2(b), each OneTrans block is a pre-norm causal
Transformer applied to a _normalized_ token sequence: _𝐿𝑆_ _sequential_
S-tokens, followed by _𝐿𝑁𝑆_ _non-sequential_ NS-tokens. Inspired by
the findings on heterogeneous feature groups [11], we make a lightweight modification to Transformer to allow a mixed parameter
scheme, see Fig. 2(c). Specifically, homogeneous S-tokens share
one set of parameters. The NS-tokens, being heterogeneous across
sources/semantics, receive token-specific parameters.
Unlike LLM inputs, the token sequence in RecSys combines sequential S-tokens with diverse NS-tokens whose value ranges and
statistics differ substantially. Post-norm setups can cause attention collapse and training instability due to these discrepancies. To
prevent this, we apply RMSNorm [33] as pre-norm to _all_ tokens,
aligning scales across token types and stabilizing optimization.


_3.3.1_ _Mixed (shared/token-specific) Causal Attention._ OneTrans
adopts a standard multi-head attention (MHA) with a causal attention mask; the only change is how Q/K/V are parameterized.
Let x _𝑖_ ∈ R _[𝑑]_ be the _𝑖_ -th token. To compute Q/K/V, we use a _shared_
projection for S-tokens ( _𝑖_ ≤ _𝐿𝑆_ ) and _𝐿𝑁𝑆_ _token-specific_ projections
for NS-tokens ( _𝑖_ _> 𝐿𝑆_ ):

�q _𝑖,_ k _𝑖,_ v _𝑖_        - = �W _𝑄𝑖_ [x] _[𝑖][,]_ [W] _𝑖_ _[𝐾]_ [x] _[𝑖][,]_ [W] _[𝑉]_ _𝑖_ [x] _[𝑖]_        - _,_ (11)

where W _𝑖_ [Ψ] [(][Ψ] [∈{] _[𝑄, 𝐾,𝑉]_ [}][) follows a mixed parameterization scheme:]




W _𝑖_ [Ψ] =




WS [Ψ] _[,]_ _𝑖_ ≤ _𝐿𝑆_ (shared for S-tokens) _,_

(12)
WNS [Ψ] _,𝑖_ _[,]_ _𝑖_ _> 𝐿𝑆_ (token-specific for NS-tokens) _._




--- end of page=3 ---

OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer in Industrial Recommender Conference acronym ’XX, June 03–05, 2018, Woodstock, NY



_3.3.2_ _Mixed (shared/token-specific) FFN._ Similarly, the feed-forward
network follows the same parameterization strategy: token-specific
FFNs for NS-tokens, and a shared FFN for S-tokens,


MixedFFN(x _𝑖_ ) = W _𝑖_ [2] _[𝜙]_ [(][W] _𝑖_ [1][x] _[𝑖]_ [)] _[.]_ (13)


Here W _𝑖_ [1] [and][ W] _𝑖_ [2] [follow the mixed parameterization of Eqn. (12),]
i.e., shared for _𝑖_ ≤ _𝐿𝑆_ and token-specific for _𝑖_ _> 𝐿𝑆_ .
In summary, relative to a standard causal Transformer, OneTrans changes only the _parameterization_ : NS-tokens use _token-_
_specific_ QKV and FFN; S-tokens _share_ a single set of parameters. A
single causal mask ties the sequence together, allowing NS-tokens
to aggregate the entire behavior history while preserving efficient,
Transformer-style computation.


**3.4** **Pyramid Stack**


As noted in Section 3.3, causal masking concentrates information
toward later positions. Exploiting this recency structure, we adopt
a _pyramid_ schedule: at each OneTrans block layer, only a subset of
the most recent S-tokens issue queries, while keys/values are still
computed over the full sequence; the query set shrinks with depth.
Let X = {x _𝑖_ } _𝑖_ _[𝐿]_ =1 [be the input token list and][ Q] [=][ {] _[𝐿]_ [−] _[𝐿]_ [′][+][1] _[, . . ., 𝐿]_ [}]
denote a tail index set with _𝐿_ [′] ≤ _𝐿_ . Following Eqn. 12, we modify
_queries_ as _𝑖_ ∈Q:


q _𝑖_ = W _[𝑄]_ _𝑖_ [x] _[𝑖][,]_ _𝑖_ ∈Q _,_ (14)


while keys and values are computed as usual over the full sequence
{1 _, . . ., 𝐿_ }. After attention, only outputs for _𝑖_ ∈Q are retained,
reducing the token length to _𝐿_ [′] and forming a pyramidal hierarchy
across layers.
This design yields two benefits: (i) _Progressive distillation_ : long behavioral histories are funneled into a small tail of queries, focusing
capacity on the most informative events and consolidating information into the NS-tokens; and (ii) _Compute efficiency_ : attention
cost becomes _𝑂_ [�] _𝐿𝐿_ [′] _𝑑_ [�] and FFN scales linearly with _𝐿_ [′] . Shrinking
the query set directly reduces FLOPs and activation memory.


**3.5** **Training and Deployment Optimization**


_3.5.1_ _Cross_ _Request_ _KV_ _Caching._ In industrial RecSys, samples
from the same request are processed contiguously both during
training and serving: their S-tokens remain identical across candidates, while NS-tokens vary per candidate item. Leveraging this
structure, we integrate the widely adopted KV Caching [1] into
OneTrans, yielding a unified two-stage paradigm.


**Stage I (S-side, once per request).** Process all S-tokens with causal
masking and cache their key/value pairs and attention outputs. This
stage executes _once_ per request.


**Stage II (NS-side, per candidate).** For each candidate, compute
its NS-tokens and perform cross-attention against the cached Sside keys/values, followed by token-specific FFN layers. Specially,
candidate-specific sequences (e.g., SIM [21]) are pre-aggregated
into NS-tokens via pooling, as they cannot reuse the shared S-side
cache.
The KV Caching amortizes S-side computation across candidates,
keeping per-candidate work lightweight and eliminating redundant
computations for substantial throughput gains.



**Table 1: Dataset overview for OneTrans experiments.**


Metric Value


# Impressions (samples) 29.1B
# Users (unique) 27.9M
# Items (unique) 10.2M
Daily impressions (mean ± std) 118.2M ± 14.3M
Daily active users (mean ± std) 2.3M ± 0.3M


Since user behavioral sequences are append-only, we extend KV
Caching _across requests_ : each new request reuses the previous cache
and computes only the incremental keys/values for newly added
behaviors. This reduces per-request sequence computation from
_𝑂_ ( _𝐿_ ) to _𝑂_ (Δ _𝐿_ ), where Δ _𝐿_ is the number of new behaviors since
the last request.


_3.5.2_ _Unified LLM Optimizations._ We employ FlashAttention-2 [8]
to reduce attention I/O and the quadratic activation footprint of
vanilla attention via tiling and kernel fusion, yielding lower memory usage and higher throughput in both training and inference.
To further ease memory pressure, we use mixed-precision training (BF16/FP16) [18] together with activation recomputation [10],
which discards selected forward activations and recomputes them
during backpropagation. This combination trades modest extra
compute for substantial memory savings, enabling larger batches
and deeper models without architectural changes.


**4** **Experiments**


Through both offline evaluations and online tests, we aim to answer the following Research Questions (RQs): **RQ1: Unified stack**
**vs. encode–then–interaction.** Does the _single Transformer stack_
yield consistent performance gains under the comparable compute?
**RQ2: Which design choices matter?** We conduct ablations on
the _input layer_ (e.g., tokenizer, sequence fusion) and the _OneTrans_
_block_ (e.g., parameter sharing, attention type, pyramid stacking) to
evaluate the importance of different design choices for performance
and efficiency. **RQ3:** **Systems** **efficiency.** Do pyramid stacking,
cross-request KV Caching, FlashAttention-2, and mixed precision
with recomputation reduce FLOPs/memory and latency under the
same OneTrans graph? **RQ4:** **Scaling** **law.** As we scale length
(token sequence length), width ( _𝑑_ model), depth (number of layers),
do loss/performance exhibit the expected _log-linear_ trend? **RQ5:**
**Online A/B Tests.** Does deploying OneTrans online yield statistically significant lifts in key business metrics (e.g., order/u, GMV/u)
under production latency constraints?


**4.1** **Experimental Setup**


_4.1.1_ _Dataset._ For offline evaluation, we evaluate OneTrans in a
large-scale industrial ranking scenario using production logs under
strict privacy compliance (all personally identifiable information
is anonymized and hashed). Data are split chronologically, with
all features snapshotted at impression time to prevent temporal
leakage and ensure online-offline consistency. Labels (e.g., clicks
and orders) are aggregated within fixed windows aligned with
production settings. Table 1 summarizes the dataset statistics.




--- end of page=4 ---

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY Zhang et al.


**Table** **2:** **Offline** **effectiveness** **(CTR/CVR)** **and** **efficiency;** **higher** **AUC/UAUC** **is** **better.** ***** **indicates** **models** **deployed** **in** **our**

**production in chronological order:** _**DCNv2+DIN**_ → _**RankMixer+DIN**_ → _**RankMixer+Transformer**_ → _**OneTransS**_ → _**OneTransL**_


|CTR CVR (order) Efficiency<br>Type Model<br>AUC↑ UAUC↑ AUC↑ UAUC↑ Params (M) TFLOPs|Col2|Col3|Col4|
|---|---|---|---|
|**(1) Base model**<br>DCNv2 + DIN (base)*|0.79623<br>0.71927|0.90361<br>0.71955|10<br>0.06|
|**(2) Feature-interaction**<br>Wukong + DIN<br>HiFormer + DIN<br>RankMixer + DIN*|+0.08%<br>+0.11%<br>+0.11%<br>+0.18%<br>+0.27%<br>+0.36%|+0.14%<br>+0.11%<br>+0.23%<br>-0.20%<br>+0.43%<br>+0.19%|28<br>0.54<br>108<br>1.35<br>107<br>1.31|
|**(3) Sequence-modeling**<br>RankMixer + StackDIN<br>RankMixer + LONGER<br>RankMixer + Transformer*|+0.40%<br>+0.37%<br>+0.49%<br>+0.59%<br>+0.57%<br>+0.90%|+0.63%<br>-1.28%<br>+0.47%<br>+0.44%<br>+0.52%<br>+0.75%|108<br>1.43<br>109<br>1.87<br>109<br>2.51|
|**(4) Unifed framework**<br>OneTransS*<br>OneTransL (default)*|+1.13%<br>+1.77%<br>+1.53%<br>+2.79%|+0.90%<br>+1.66%<br>+1.14%<br>+3.23%|91<br>2.64<br>330<br>8.62|



_4.1.2_ _Tasks_ _and_ _Metrics._ We evaluate two binary ranking tasks
as defined in Eqn. (2): CTR and CVR. Performance is measured by
AUC and UAUC (impression-weighted user-level AUC).
**Next-batch** **evaluation.** Data are processed chronologically.
For each mini-batch, we (i) log predictions in eval mode, then (ii)
train on the same batch. AUC and UAUC are computed daily from
each day’s predictions and finally macro-averaged across days.
**Efficiency metrics.** We report _Params_ (model parameters excluding sparse embeddings) and _TFLOPs_ (training compute in TFLOPs
at batch size 2048).


_4.1.3_ _Baselines._ We construct industry-standard model combinations as baselines using the same features and matched compute budgets. Under the _encode-then-interaction_ paradigm, we start
from the widely-used production baseline **DCNv2+DIN** [27, 35]
and progressively strengthen the **feature-interaction** module:
DCNv2 → Wukong [32] → HiFormer [11] → RankMixer [37]. With
RankMixer fixed, we then vary the **sequence-modeling** module:
StackDIN → Transformer [4] → LONGER [1].


_4.1.4_ _Hyperparameter Settings._ We report two settings: **OneTransS**
uses _6_ stacked OneTrans blocks width _𝑑_ =256, and _𝐻_ =4 heads, targeting ≈ 100M parameters. **OneTransL** scales to _8_ layers with
width _𝑑_ =384.
Inputs are processed through a unified tokenizer (timestampaware fusion for multi-behavior sequences; _Auto-Split_ for nonsequential features) and a heuristic pyramid schedule that, at each
layer, linearly shrinks the number of sequential _query_ tokens from
1190 to 12 (OneTransS) / from 1500 to 16 (OneTransL). Concretely,
we linearly reduce the number of sequential _query_ tokens across layers, rounding the token count at each layer to the nearest multiple
of 32, and set the top layer to match the number of non-sequential
tokens.
**Optimization and infrastructure.** We use a dual-optimizer
strategy without weight decay: sparse embeddings are optimized
with Adagrad ( _𝛽_ 1=0 _._ 1, _𝛽_ 2=1 _._ 0), and dense parameters with RMSProp (lr=0 _._ 005, alpha=0 _._ 99999,momentum=0). We apply stabilization techniques commonly used in large-scale Transformer training,
including Pre-Norm [29], and global grad-norm clipping [23]. The
per-GPU batch size is set to 2048 during training, with gradient



clipping thresholds of 90 for dense layers and 120 for sparse layers. For online inference, we adopt a smaller batch size of 100 per
GPU to balance throughput and latency. Training uses data-parallel
all-reduce on 16 H100 GPUs.


**4.2** **RQ1: Performance Evaluation**


We anchor our comparison on DCNv2+DIN, the pre-scaling production baseline in our scenario (Table 2). Under the _encode-then-_
_interaction_ paradigm, scaling either component independently is
beneficial: upgrading the _feature_ _interaction_ module (DCNv2 →
Wukong → HiFormer → RankMixer) or the _sequence_ _modeling_
module (StackDIN → Transformer → LONGER) yields consistent
gains in CTR AUC/UAUC and CVR AUC. In our system, improvements above +0 _._ 1% in these metrics are considered meaningful,
while gains above +0 _._ 3% typically correspond to statistically significant effects in online A/B tests. However, CVR UAUC is treated
cautiously due to smaller per-user sample sizes and higher volatility.
Moving to a unified design, OneTransS surpasses the baseline
by +1 _._ 13%/+1 _._ 77% (CTR AUC/UAUC) and +0 _._ 90%/+1 _._ 66% (CVR
AUC/UAUC). At a comparable parameter scale, it also outperforms
RankMixer+Transformer with similar training FLOPs (2.64T vs.
2.51T), demonstrating the benefits of unified modeling. Scaling further, OneTransL delivers the best overall improvement of +1 _._ 53%
/+2 _._ 79% (CTR AUC/UAUC) and +1 _._ 14%/+3 _._ 23% (CVR AUC/UAUC),
showing a predictable quality performance as model capacity grows.
In summary, unifying sequence modeling and feature interaction
in a single Transformer yields more reliable and compute-efficient
improvements than scaling either component independently.


**4.3** **RQ2: Design Choices via Ablation Study**


We perform an ablation study of the proposed OneTrans model
to quantify the contribution of key design choices. The complete
results are summarized in Table 3. We evaluate the following variants: **Input variants:** i) Replacing the _Auto-Split Tokenizer_ with a
_Group-wise Tokenizer_ (Row 1); ii) Using a timestamp- _agnostic_ fusion
strategy instead of the timestamp- _aware_ sequence fusion (Row 2);
iii) Removing [SEP] tokens in the timestamp- _aware_ sequence fusion (Row 3); **OneTrans block variants:** i) Sharing a single set of




--- end of page=5 ---

OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer in Industrial Recommender Conference acronym ’XX, June 03–05, 2018, Woodstock, NY


**Table 3: Impact of the choices of input design and OneTrans block design, using the OneTransS** **model as the reference.**


|CTR CVR (order) Efficiency<br>Type Variant<br>AUC↑ UAUC↑ AUC↑ UAUC↑ Params (M) TFLOPs|Col2|Col3|Col4|
|---|---|---|---|
|**Input**<br>Group-wise Tokenzier<br>Timestamp-agnostic Fusion<br>Timestamp-agnostic Fusion w/o Sep Tokens|-0.10%<br>-0.30%<br>-0.09%<br>-0.22%<br>-0.13%<br>-0.32%|-0.12%<br>-0.10%<br>-0.20%<br>-0.21%<br>-0.29%<br>-0.33%|78<br>2.35<br>91<br>2.64<br>91<br>2.62|
|**OneTrans Block**<br>Shared parameters<br>Full attention<br>w/o pyramid stack|-0.15%<br>-0.29%<br>+0.00%<br>+0.01%<br>-0.05%<br>+0.06%|-0.14%<br>-0.29%<br>-0.03%<br>+0.06%<br>-0.04%<br>-0.42%|24<br>2.64<br>91<br>2.64<br>92<br>8.08|



0.65


0.60


0.55


0.50


0.45


0.40


1.60


1.20


0.80


0.40


0.00


















|Col1|T=2048|L=10|Depth<br>Width|(#Layers)<br>(#Dim)|
|---|---|---|---|---|
||L=8||||
|T=1|024<br>|||D=512|
|||D=38|4||
|T=768<br>|~~=6~~<br>D=256||||
||||||



2 4 6 8 10
TFLOPs (T)


**(a) Trade-off: FLOPs vs.** Δ **UAUC**


|Col1|OneTra|ns|Col4|Col5|Col6|
|---|---|---|---|---|---|
|RankM|RankM|ixer|ixer|||
|||||||
|||||||
|||||||
|||||||



2 [1] 2 [2] 2 [3]

TFLOPs (T, log scale)


**(b) Scaling law:** Δ **UAUC vs. FLOPs (log)**


**Figure 3: Comparison of trade-off and scaling law.**


Q/K/V and FFN parameters across _all_ tokens, instead of assigning
separate parameters to NS-tokens (Row 4); ii) Replacing causal attention with full attention (Row 5); iii) Disabling the pyramid stack
by keeping the full token sequence at _all_ layers (Row 6).
In summary, the ablations show that 1) **Auto-Split Tokenizer**
provides a clear advantage over manually grouping non-sequential
features into tokens, indicating that allowing the model to automatically build non-sequential tokens is more effective than relying on
human-defined feature grouping; 2) **Timestamp-aware fusion**
beats intent-based ordering when timestamps exist, suggesting that
temporal ordering should be prioritized over event impact; 3) Under
timestamp- _agnostic_ fusion, learnable **[SEP] tokens** help the model
separate sequences; 4) **Token-specific parameters** for NS-tokens



outperform a shared projection, enabling better feature discrimination; 5) **Causal and full attention** perform similarly, but full
attention disables standard optimizations such as KV caching; 6)
Keeping full-length tokens at all layers provides no benefit: OneTrans effectively summarizes information into a small tail, so the
**pyramid** **design** can safely prune queries to save computation.
Moreover, under a fixed TFLOPs budget, the pyramid design supports _close_ _to_ 1 _._ 75× longer sequences than a full-length design,
better exploiting gains from length extension.


**4.4** **RQ3: Systems Efficiency**


To quantify the optimizations in Section 3.5, we ablate them on an
unoptimized **OneTransS** baseline and report training/inference
metrics in Table 4.
As shown in the table, (i) **Pyramid stack** reduces both training
cost (runtime/memory) and serving overhead (p99 latency/memory)
by pruning sequential _query_ tokens; (ii) **cross-request KV caching**
removes redundant sequence computation, consistently improving runtime/latency and memory in both training and serving;
(iii) **FlashAttention** yields substantial training gains with modest
serving improvements; and (iv) **mixed precision with recompu-**
**tation** provides the largest serving gains (p99 latency and inference
memory), while also improving training efficiency.
These results demonstrate the effectiveness of LLM optimizations
for large-scale recommendation. Building on these results, we scale
to **OneTransL** and show it maintains online efficiency comparable
to the much smaller DCNv2+DIN baseline (Table 5), highlighting
that a _unified_ Transformer backbone enables direct adoption of
LLM optimizations.


**4.5** **RQ4: Scaling-Law Validation**


We probe _scaling laws_ for OneTrans along three axes: (1) **length** input token sequence length, (2) **depth** - number of stacked blocks,
and (3) **width** - hidden-state dimensionality.
As shown in Fig. 3(a), increasing _length_ yields the largest gains
by introducing more behavioral evidence. Between _depth_ and _width_,
we observe a clear trade-off: increasing _depth_ generally delivers
larger performance improvements than simply widening _width_, as
deeper stacks extract higher-order interactions and richer abstractions. However, deeper models also increase serial computation,
whereas widening is more amenable to parallelism. Thus, choosing between _depth_ and _width_ should balance performance benefits
against system efficiency under the target hardware budget.




--- end of page=6 ---

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY Zhang et al.


**Table 4: Impact of variants against the unoptimized OneTransS. Memory is peak GPU usage.**


|Training Inference<br>Variant<br>Runtime (ms) Memory (GB) Latency (p99; ms) Memory (GB)|Col2|Col3|
|---|---|---|
|Unoptimized OneTransS<br>+ Pyramid stack<br>+ Cross-Request KV Caching<br>+ FlashAttention<br>+ Mixed Precision with Recomputation|407<br>53.13<br>−28_._7%<br>−42_._6%<br>−30_._2%<br>−58_._4%<br>−50_._1%<br>−58_._9%<br>−32_._9%<br>−49_._0%|54.00<br>1.70<br>−8_._4%<br>−6_._9%<br>−29_._6%<br>−52_._9%<br>−12_._3%<br>−11_._6%<br>−69_._1%<br>−30_._0%|



**Table 5: Key efficiency comparison between OneTransL** **and**

**the DCNv2+DIN baseline.**


**Metric** **DCNv2+DIN** **OneTransL**


TFLOPs 0.06 8.62
Params (M) 10 330
MFU 13.4 30.8
Inference Latency (p99, ms) 13.6 13.2
Training Memory (GB) 20 32
Inference Memory (GB) 1.8 0.8


We further analyze scaling-law behavior by jointly widening
and deepening OneTrans, and - for comparison - by scaling
the **RankMixer+Transformer** baseline on the RankMixer side
till 1B; we then plot ΔUAUC versus training FLOPs on a log scale.
As shown in Fig. 3(b), OneTrans and RankMixer both exhibit
clear log-linear trends, but OneTrans shows a _steeper_ slope, likely
because RankMixer-centric scaling lacks a unified backbone and
its MoE-based expansion predominantly widens the FFN hidden
dimension. Together, these results suggest that OneTrans is more
_parameter- and compute-efficient_, offering favorable performance–
compute trade-offs for industrial deployment.
While we can deploy OneTransL under strict online p99 latency
constraints, scaling substantially beyond this regime remains constrained by online efficiency, and we leave further system–model
co-optimizations to future work.


**4.6** **RQ5: Online A/B Tests**


We assess the business impact of OneTrans in two large-scale
industrial scenarios: (i) _Feeds_ (home feeds), and (ii) _Mall_ (the overall
setting that includes Feeds and other sub-scenarios). Traffic is split
at the user/account level with hashing and user-level randomization.
Both the _control_ and _treatment_ models are trained and deployed with
the past 1.5 years of production data to ensure a fair comparison.
Our prior production baseline, **RankMixer+Transformer**, serves
as the _control_ (≈ 100M neural-network parameters) and does not
use sequence KV caching. The _treatment_ deploys OneTransL with
the serving optimizations described in Section 3.5.
We report user-level **click/u**, **order/u**, and **gmv/u** as relative
deltas (Δ%) versus the _RankMixer+Transformer_ control with twosided 95% CIs (user-level stratified bootstrap), and **end-to-end**
**latency**, measured as the relative change in p99 per-impression



**Table** **6:** **Online** **A/B** **results:** **OneTransL** **(treatment)** **vs.**

**RankMixer+Transformer (control). Click/u, Order/u, GMV/u,**

**are relative deltas (%). Latency is the** _**relative**_ **end-to-end per-**
**impression change** Δ% **(lower is better). * denotes** _𝑝_ _<_ 0 _._ 05 **,**
**and ** for** _𝑝_ _<_ 0 _._ 01

|Scenario|click/u order/u gmv/u Latency (𝑝99 )↓|
|---|---|
|Feeds<br>Mall|+7_._737%**<br>+4_._351%*<br>+5_._685%*<br>−3_._91%<br>+5_._143%**<br>+2_._577%**<br>+3_._670%*<br>−3_._26%|



time from request arrival to response emission (Δ%; lower is better). As shown in Table 6, OneTransL delivers consistent gains. In
_Feeds_, it achieves +7 _._ 737% click/u, +4 _._ 3510% order/u, +5 _._ 6848%
gmv/u, and −3 _._ 91% latency. In _Mall_, it achieves +5 _._ 143% click/u,
+2 _._ 5772% order/u, +3 _._ 6696% gmv/u, and −3 _._ 26% latency. These
results indicate that the unified modeling framework improves
business metrics while reducing serving time relative to a strong
non-unified baseline.
We further observe a +0 _._ 7478% increase in user _Active Days_ and
a significant improvement of +13 _._ 59% in _cold-start product order/u_,
highlighting the strong generalization capability of the proposed
model.


**5** **Conclusion**


We present OneTrans, a unified Transformer backbone for personalized ranking to replace the conventional _encode–then–interaction_ .
A unified tokenizer converts both sequential and non-sequential attributes into one token sequence, and a unified Transformer block
jointly performs sequence modeling and feature interaction via
shared parameters for homogeneous (sequential) tokens and tokenspecific parameters for heterogeneous (non-sequential) tokens. To
make the unified stack efficient at scale, we adopt a pyramid schedule that progressively prunes sequential tokens and a cross-request
KV Caching that reuses user-side computation; the design further
benefits from LLM-style systems optimizations (e.g., FlashAttention, mixed precision). Across large-scale evaluations, OneTrans
exhibits near log-linear performance gains as width/depth increase,
and delivers statistically significant business lifts while maintaining production-grade latency. We believe this unified design offers
a practical way to scale recommender systems while reusing the
system optimizations that have powered recent LLM advances.




--- end of page=7 ---

OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer in Industrial Recommender Conference acronym ’XX, June 03–05, 2018, Woodstock, NY



**References**


[1] Zheng Chai, Qin Ren, Xijun Xiao, Huizhi Yang, Bo Han, Sijun Zhang, Di Chen,
Hui Lu, Wenlin Zhao, Lele Yu, et al. 2025. LONGER: Scaling Up Long Sequence
Modeling in Industrial Recommenders. _arXiv preprint arXiv:2505.04421_ (2025).

[2] Jianxin Chang, Chenbin Zhang, Yiqun Hui, Dewei Leng, Yanan Niu, Yang Song,
and Kun Gai. 2023. Pepnet: Parameter and embedding personalized network for
infusing with personalized prior information. In _Proceedings of the 29th ACM_
_SIGKDD Conference on Knowledge Discovery and Data Mining_ . 3795–3804.

[3] Yin-Wen Chang, Cho-Jui Hsieh, Kai-Wei Chang, Chih-Jen Lin, et al. 2010. Training
and testing low-degree polynomial data mappings via linear svm. _Journal of_
_Machine Learning Research_ 11, 4 (2010).

[4] Qiwei Chen, Huan Zhao, Wei Li, Pipei Huang, and Wenwu Ou. 2019. Behavior Sequence Transformer for E-commerce Recommendation in Alibaba.
[arXiv:1905.06874 [cs.IR]](https://arxiv.org/abs/1905.06874) [https://arxiv.org/abs/1905.06874](https://arxiv.org/abs/1905.06874)

[5] Heng-Tze Cheng, Levent Koc, Jeremiah Harmsen, Tal Shaked, Tushar Chandra,
Hrishi Aradhye, Glen Anderson, Greg Corrado, Wei Chai, Mustafa Ispir, Rohan
Anil, Zakaria Haque, Lichan Hong, Vihan Jain, Xiaobing Liu, and Hemal Shah.
[2016. Wide & Deep Learning for Recommender Systems. arXiv:1606.07792 [cs.LG]](https://arxiv.org/abs/1606.07792)
[https://arxiv.org/abs/1606.07792](https://arxiv.org/abs/1606.07792)

[6] Paul Covington, Jay Adams, and Emre Sargin. 2016. Deep neural networks
for youtube recommendations. In _Proceedings_ _of_ _the_ _10th_ _ACM_ _conference_ _on_
_recommender systems_ . 191–198.

[7] Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. Flashattention: Fast and memory-efficient exact attention with io-awareness. _Advances_
_in neural information processing systems_ 35 (2022), 16344–16359.

[8] Tri Dao, Aleksander Thomas, Anima Anandkumar, Matei Zaharia, and Christopher Re. 2023. FlashAttention-2: Faster Attention with Better Parallelism and
Work Partitioning. _arXiv preprint arXiv:2307.08691_ (2023).

[9] Yufei Feng, Fuyu Lv, Weichen Shen, Menghan Wang, Fei Sun, Yu Zhu, and Keping
Yang. 2019. Deep Session Interest Network for Click-Through Rate Prediction.
[arXiv:1905.06482 [cs.IR]](https://arxiv.org/abs/1905.06482) [https://arxiv.org/abs/1905.06482](https://arxiv.org/abs/1905.06482)

[10] Audrunas Gruslys, Remi Munos, Ivo Daniel, Oriol Vinyals, and Koray
Kavukcuoglu. 2016. Memory-Efficient Backpropagation through Time. In _Ad-_
_vances in Neural Information Processing Systems (NeurIPS)_ .

[11] Huan Gui, Ruoxi Wang, Ke Yin, Long Jin, Maciej Kula, Taibai Xu, Lichan Hong,
and Ed H. Chi. 2023. Hiformer: Heterogeneous Feature Interactions Learning
with Transformers for Recommender Systems. [arXiv:2311.05884 [cs.IR]](https://arxiv.org/abs/2311.05884) [https:](https://arxiv.org/abs/2311.05884)
[//arxiv.org/abs/2311.05884](https://arxiv.org/abs/2311.05884)

[12] Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, Xiuqiang He, and Zhenhua
Dong. 2018. DeepFM: An End-to-End Wide & Deep Learning Framework for
CTR Prediction. [arXiv:1804.04950 [cs.IR]](https://arxiv.org/abs/1804.04950) [https://arxiv.org/abs/1804.04950](https://arxiv.org/abs/1804.04950)

[13] Junjie Huang, Jizheng Chen, Jianghao Lin, Jiarui Qin, Ziming Feng, Weinan
Zhang, and Yong Yu. 2024. A comprehensive survey on retrieval methods in
recommender systems. _arXiv preprint arXiv:2407.21022_ (2024).

[14] Wang-Cheng Kang and Julian McAuley. 2018. Self-Attentive Sequential Recommendation. [arXiv:1808.09781 [cs.IR]](https://arxiv.org/abs/1808.09781) [https://arxiv.org/abs/1808.09781](https://arxiv.org/abs/1808.09781)

[15] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess,
Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. 2020.
Scaling laws for neural language models. _arXiv preprint arXiv:2001.08361_ (2020).

[16] Shichen Liu, Fei Xiao, Wenwu Ou, and Luo Si. 2017. Cascade ranking for operational e-commerce search. In _Proceedings of the 23rd ACM SIGKDD International_
_Conference on Knowledge Discovery and Data Mining_ . 1557–1565.

[17] Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich
Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh
Venkatesh, et al. 2017. Mixed precision training. _arXiv preprint arXiv:1710.03740_
(2017).

[18] Paulius Micikevicius, Sharan Narang, Jonah Alben, Greg Diamos, Erich Elsen,
David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh
Venkatesh, and Hao Wu. 2018. Mixed Precision Training. In _International Confer-_
_ence on Learning Representations (ICLR)_ .

[19] Maxim Naumov, Dheevatsa Mudigere, Hao-Jun Michael Shi, Jianyu Huang,
Narayanan Sundaraman, Jongsoo Park, Xiaodong Wang, Udit Gupta, CaroleJean Wu, Alisson G Azzolini, et al. 2019. Deep learning recommendation model
for personalization and recommendation systems. _arXiv preprint arXiv:1906.00091_
(2019).

[20] Nikil Pancha, Andrew Zhai, Jure Leskovec, and Charles Rosenberg. 2022. Pinnerformer: Sequence modeling for user representation at pinterest. In _Proceedings_
_of_ _the_ _28th_ _ACM_ _SIGKDD_ _conference_ _on_ _knowledge_ _discovery_ _and_ _data_ _mining_ .



3702–3712.

[21] Qi Pi, Guorui Zhou, Yujing Zhang, Zhe Wang, Lejian Ren, Ying Fan, Xiaoqiang
Zhu, and Kun Gai. 2020. Search-based user interest modeling with lifelong
sequential behavior data for click-through rate prediction. In _Proceedings of the_
_29th ACM International Conference on Information & Knowledge Management_ .
2685–2692.

[22] Jiarui Qin, Jiachen Zhu, Bo Chen, Zhirong Liu, Weiwen Liu, Ruiming Tang, Rui
Zhang, Yong Yu, and Weinan Zhang. 2022. Rankflow: Joint optimization of multistage cascade ranking systems as flows. In _Proceedings of the 45th International_
_ACM_ _SIGIR_ _Conference_ _on_ _Research_ _and_ _Development_ _in_ _Information_ _Retrieval_ .
814–824.

[23] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper,
and Bryan Catanzaro. 2019. Megatron-lm: Training multi-billion parameter
language models using model parallelism. _arXiv preprint arXiv:1909.08053_ (2019).

[24] Weiping Song, Chence Shi, Zhiping Xiao, Zhijian Duan, Yewen Xu, Ming Zhang,
and Jian Tang. 2019. AutoInt: Automatic Feature Interaction Learning via SelfAttentive Neural Networks. In _Proceedings of the 28th ACM International Confer-_
_ence on Information and Knowledge Management_ _(CIKM ’19)_ . ACM, 1161–1170.
[doi:10.1145/3357384.3357925](https://doi.org/10.1145/3357384.3357925)

[25] Fei Sun, Jun Liu, Jian Wu, Changhua Pei, Xiao Lin, Wenwu Ou, and Peng Jiang.
2019. BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer. [arXiv:1904.06690 [cs.IR]](https://arxiv.org/abs/1904.06690) [https://arxiv.org/abs/](https://arxiv.org/abs/1904.06690)
[1904.06690](https://arxiv.org/abs/1904.06690)

[26] Ruoxi Wang, Bin Fu, Gang Fu, and Mingliang Wang. 2017. Deep & Cross Network
for Ad Click Predictions. [arXiv:1708.05123 [cs.LG]](https://arxiv.org/abs/1708.05123) [https://arxiv.org/abs/1708.](https://arxiv.org/abs/1708.05123)
[05123](https://arxiv.org/abs/1708.05123)

[27] Ruoxi Wang, Rakesh Shivanna, Derek Cheng, Sagar Jain, Dong Lin, Lichan Hong,
and Ed Chi. 2021. DCN V2: Improved Deep & Cross Network and Practical
Lessons for Web-scale Learning to Rank Systems. In _Proceedings_ _of_ _the_ _Web_
_Conference 2021 (WWW ’21)_ . ACM, 1785–1797. [doi:10.1145/3442381.3450078](https://doi.org/10.1145/3442381.3450078)

[28] Xue Xia, Pong Eksombatchai, Nikil Pancha, Dhruvil Deven Badani, Po-Wei Wang,
Neng Gu, Saurabh Vishwas Joshi, Nazanin Farahpour, Zhiyuan Zhang, and Andrew Zhai. 2023. Transact: Transformer-based realtime user action model for
recommendation at pinterest. In _Proceedings of the 29th ACM SIGKDD Conference_
_on Knowledge Discovery and Data Mining_ . 5249–5259.

[29] Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing,
Huishuai Zhang, Yanyan Lan, Liwei Wang, and Tieyan Liu. 2020. On layer
normalization in the transformer architecture. In _International_ _conference_ _on_
_machine learning_ . PMLR, 10524–10533.

[30] Zhichen Zeng, Xiaolong Liu, Mengyue Hang, Xiaoyi Liu, Qinghai Zhou, Chaofei
Yang, Yiqun Liu, Yichen Ruan, Laming Chen, Yuxin Chen, et al. 2024. Interformer:
Towards effective heterogeneous interaction learning for click-through rate
prediction. _arXiv preprint arXiv:2411.09852_ (2024).

[31] Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, et al. 2024. Actions speak louder than words:
Trillion-parameter sequential transducers for generative recommendations. _arXiv_
_preprint arXiv:2402.17152_ (2024).

[32] Buyun Zhang, Liang Luo, Yuxin Chen, Jade Nie, Xi Liu, Daifeng Guo, Yanli Zhao,
Shen Li, Yuchen Hao, Yantao Yao, et al. 2024. Wukong: Towards a scaling law for
large-scale recommendation. _arXiv preprint arXiv:2403.02545_ (2024).

[33] Biao Zhang and Rico Sennrich. 2019. Root mean square layer normalization.
_Advances in neural information processing systems_ 32 (2019).

[34] Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang Zhu,
and Kun Gai. 2018. Deep Interest Evolution Network for Click-Through Rate
Prediction. [arXiv:1809.03672 [stat.ML]](https://arxiv.org/abs/1809.03672) [https://arxiv.org/abs/1809.03672](https://arxiv.org/abs/1809.03672)

[35] Guorui Zhou, Chengru Song, Xiaoqiang Zhu, Ying Fan, Han Zhu, Xiao Ma,
Yanghui Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep Interest Network for
Click-Through Rate Prediction. [arXiv:1706.06978 [stat.ML]](https://arxiv.org/abs/1706.06978) [https://arxiv.org/abs/](https://arxiv.org/abs/1706.06978)
[1706.06978](https://arxiv.org/abs/1706.06978)

[36] Han Zhu, Xiang Li, Pengye Zhang, Guozheng Li, Jie He, Han Li, and Kun Gai.
2018. Learning tree-based deep model for recommender systems. In _Proceedings_

_of the 24th ACM SIGKDD international conference on knowledge discovery & data_
_mining_ . 1079–1088.

[37] Jie Zhu, Zhifang Fan, Xiaoxie Zhu, Yuchen Jiang, Hangyu Wang, Xintian Han,
Haoran Ding, Xinmin Wang, Wenlin Zhao, Zhen Gong, Huizhi Yang, Zheng Chai,
Zhe Chen, Yuchao Zheng, Qiwei Chen, Feng Zhang, Xun Zhou, Peng Xu, Xiao
Yang, Di Wu, and Zuotao Liu. 2025. RankMixer: Scaling Up Ranking Models in
Industrial Recommenders. [arXiv:2507.15551 [cs.IR]](https://arxiv.org/abs/2507.15551) [https://arxiv.org/abs/2507.](https://arxiv.org/abs/2507.15551)
[15551](https://arxiv.org/abs/2507.15551)




--- end of page=8 ---

