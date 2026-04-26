# **HyFormer: Revisiting the Roles of Sequence Modeling and Feature Interaction in CTR Prediction** 

Yunwen Huang* huangyunwen.eleanor@bytedance.com ByteDance AML Beijing, China 

Jinqiu Jin* jinjinqiu.02@bytedance.com ByteDance Search Beijing, China 

Zheng Chai[†] chaizheng.cz@bytedance.com ByteDance AML Hangzhou, China 

Shiyong Hong* hongshiyong.66@bytedance.com ByteDance Search Beijing, China 

Xuanyuan Luo xuanyuanluo@bytedance.com ByteDance AML Hangzhou, China 

Shikang Wu[†] wushikang@bytedance.com ByteDance Search Beijing, China 

Xijun Xiao* xiaoxijun@bytedance.com ByteDance AML Beijing, China 

Zhe Wang zhewang.tim@gmail.com ByteDance Search Beijing, China 

Yuchao Zheng zhengyuchao.yc@bytedance.com ByteDance AML Hangzhou, China 

Jingjian Lin linjingjian000@gmail.com ByteDance Search Beijing, China 

## **Abstract** 

Industrial large-scale recommendation models (LRMs) face the challenge of jointly modeling long-range user behavior sequences and heterogeneous non-sequential features under strict efficiency constraints. However, most existing architectures employ a decoupled pipeline: long sequences are first compressed with a querytoken based sequence compressor like LONGER, followed by fusion with dense features through token-mixing modules like RankMixer, which thereby limits both the representation capacity and the interaction flexibility. This paper presents **HyFormer** , a unified hybrid transformer architecture that tightly integrates long-sequence modeling and feature interaction into a single backbone. From the perspective of sequence modeling, we revisit and redesign query tokens in LRMs, and frame the LRM modeling task as an alternating optimization process that integrates two core components: _Query Decoding_ which expands non-sequential features into _Global Tokens_ and performs long sequence decoding over layer-wise key-value representations of long behavioral sequences; and _Query Boosting_ which enhances cross-query and cross-sequence heterogeneous interactions via efficient token mixing. The two complementary 

*These authors contributed equally. †Corresponding Authors. 

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org. _Conference acronym ’XX, Woodstock, NY_ 

© 2025 Copyright held by the owner/author(s). Publication rights licensed to ACM. ACM ISBN 978-x-xxxx-xxxx-x/YYYY/MM https://doi.org/XXXXXXX.XXXXXXX 

mechanisms are performed iteratively to refine semantic representations across layers. Extensive experiments on billion-scale industrial datasets demonstrate that HyFormer consistently outperforms strong LONGER and RankMixer baselines under comparable parameter and FLOPs budgets, while exhibiting superior scaling behavior with increasing parameters and FLOPs. Large-scale online A/B tests in high-traffic production systems further validate its effectiveness, showing significant gains over deployed state-of-theart models. These results highlight the practicality and scalability of HyFormer as a unified modeling framework for industrial LRMs. 

## **CCS Concepts** 

- **Information systems** → **Recommender systems** . 

## **Keywords** 

Feature Interaction, Large Recommendation Models, Long Sequence Modeling, Scaling Law 

## **ACM Reference Format:** 

Yunwen Huang*, Shiyong Hong*, Xijun Xiao*, Jinqiu Jin*, Xuanyuan Luo, Zhe Wang, Zheng Chai[†] , Shikang Wu[†] , Yuchao Zheng, and Jingjian Lin. 2025. HyFormer: Revisiting the Roles of Sequence Modeling and Feature Interaction in CTR Prediction. In _Proceedings of Make sure to enter the correct conference title from your rights confirmation email (Conference acronym ’XX)._ ACM, New York, NY, USA, 10 pages. https://doi.org/XXXXXXX.XXXXXXX 

## **1 Introduction** 

Modern industrial large-scale recommendation models (LRMs) operate in increasingly complex environments, where accurate prediction relies on jointly modeling long-range user behavior histories and rich heterogeneous features, including user profiles, contextual signals, and cross features. As user engagement grows over 

--- end of page.page_number=1 ---

Conference acronym ’XX, June 03–05, 2025, Woodstock, NY 

Huang et al. 

extended time horizons and feature spaces continue to expand, effectively integrating long sequential signals with high-dimensional non-sequential information has become a central challenge for large-scale recommendation and search systems. To address this challenge, recent industrial architectures have largely converged on a separated scaling paradigm that combines _long sequence modeling_ [1, 18, 29] with _feature interaction_ [6, 10, 19, 20]. Within this paradigm, long user behavior sequences are encoded by dedicated sequence transformers to capture temporal dependencies and user interests, and the compressed sequence token(s) are mixed with other heterogeneous features through token-mixing or interaction modules to enable cross-feature reasoning. This “Long Sequence Modeling, Then Heterogeneous Feature Interaction” pipeline has proven effective and has become the dominant design choice for scaling up modern industrial LRMs. Despite strong empirical performance, this prevailing paradigm fundamentally enforces a compressed, late-fusion, and unidirectional interaction pattern. As sequence lengths and model capacities continue to increase, this two-stage design reveals fundamental limitations that restrict both modeling expressiveness and scalability. 

- Sequence transformers in existing architectures often rely on overly simplified query representations [5, 26, 27] during sequence compression. In practice, the query tokens used to aggregate long behavior sequences are usually derived from a limited subset of candidate-related or global features, constraining the amount of contextual information that can be leveraged when modeling long-term user interests. However, directly increasing the number of query tokens would lead to a significant degradation in serving efficiency under KV-Cache and M-Falcon mechanisms [2, 22]. 

- Interactions between sequence-compressed tokens and heterogeneous non-sequential tokens typically occur only at late stages of the model. Under the current paradigm, cross-feature reasoning is deferred until after sequence compression, leading to shallow and implicit interactions between different token types. This delayed fusion limits the model’s ability to capture fine-grained dependencies across multiple behavior sequences and heterogeneous feature groups, and prevents early-layer representations from benefiting from cross-domain contextual information. 

- Since interaction modules operate only on compressed sequence representations, increasing model capacity or sequence length primarily improves isolated components rather than enhancing joint representations. As a result, scaling up depth or parameters leads to a lower scaling efficiency, where performance improvements increase at a slower rate with respect to additional computational budgets, as computation is less effectively translated into richer joint representations. 

These limitations motivate a fundamental rethinking of how long-range sequence modeling and heterogeneous feature interaction should be integrated. Rather than treating sequence encoding and token mixing as two loosely coupled stages, a unified modeling framework is needed to enable deeper, earlier, and bidirectional interactions between sequential and non-sequential signals. 

In this paper, we propose **HyFormer** , a _hybrid transformer_ architecture that unifies sequence modeling and feature interaction within a single backbone. HyFormer introduces a set of **global** 

**tokens** that serve as a shared semantic interface between long behavior sequences and heterogeneous features. Through a stacked design, HyFormer alternates between two lightweight yet expressive mechanisms. The _Query Decoding_ module uses global query tokens to attend over layer-wise key–value representations of long behavioral sequences, allowing global context to directly shape sequence representations. The _Query Boosting_ module further strengthens cross-query and cross-sequence interactions via efficient token mixing, progressively enriching semantic representations across layers. This design enables a bidirectional flow of information between sequence modeling and feature interaction components, overcoming the limitations of traditional decoupled pipelines. Extensive experiments on billion-scale industrial datasets demonstrate that HyFormer consistently outperforms strong sequence-based and token-mixing baselines under comparable parameter and FLOPs budgets. Moreover, HyFormer exhibits superior scaling behavior with respect to model FLOPs and parameters, and achieves significant gains in large-scale online A/B tests deployed in high-traffic production systems. 

In summary, this paper makes the following contributions: 

- We identify fundamental limitations of the prevailing decoupled sequence modeling and feature interaction paradigm in large-scale industrial recommender systems, and analyze how its unidirectional and late-fusion design constrains modeling capacity and scalability. 

- We propose HyFormer, a unified hybrid transformer architecture that enables bidirectional, layer-wise interaction between long-range behavioral sequences and heterogeneous features through Query Decoding and Query Boosting, achieving state-of-the-art performance and scalability in real-world industrial settings. 

- We empirically verify the effectiveness and its superior scaling performance of the proposed models on a billion-scaled industrial dataset. Currently, HyFormer has been fully deployed at Bytedance, serving billions of users each day. 

## **2 Related Work** 

## **2.1 Traditional Recommendation Paradigms** 

Modern industrial LRMs are typically built upon two major components: behavior-sequence modeling and feature-interaction networks. In this paradigm, user behavior histories are first encoded by dedicated sequence models, whose outputs are then consumed by downstream interaction modules together with heterogeneous nonsequential features. Recent industrial systems have substantially advanced the scalability of sequence modeling along this direction. Methods such as SIM [12], ETA [4],TWIN [3, 13], TransAct [17], and LONGER [2] extend sequence encoders to hundreds or thousands of events through efficient attention mechanisms, hierarchical aggregation, KV caching, and serving-friendly designs. These works demonstrate clear power-law scaling trends in modeling long-range user behaviors under large-scale traffic, while largely preserving a two-stage architecture that decouples sequence encoding from feature interaction. 

On the feature-interaction side, early models such as DeepFM[7], xDeepFM[11], and DCNv2[16] model low-order or bounded-degree 

--- end of page.page_number=2 ---

Conference acronym ’XX, June 03–05, 2025, Woodstock, NY 

HyFormer 

feature crosses at scale but suffer from diminishing returns as interaction depth increases. Recent scaling studies like Wukong[24] and RankMixer[28] highlight that cross-module expansion becomes a key driver of industrial performance. These models represent the current state of large-scale feature-interaction design, yet the interaction stack and sequence encoder remain loosely coupled in most production pipelines, resulting in late fusion and preventing unified optimization across heterogeneous signals. 

## **2.2 Unified Recommendation Architectures** 

To reduce the fragmentation between sequence modeling and feature interaction, recent studies explore unified architectures that handle heterogeneous signals within a single backbone. Hierarchical generative architectures such as HSTU[23] represent a unified recommendation paradigm by performing sequence transduction conditioned on contextual and candidate signals. InterFormer[21] bridges the gap between sequence encoders and interaction networks by introducing learnable interaction tokens that enable bidirectional signal exchang. MTGR [8] further pushes unification by reorganizing user, behavior, real-time, and candidate features into heterogeneous tokens and encoding them with a shared Transformerstyle backbone, enabling both sequence information and cross features to be modeled coherently. Following MTGR, OneTrans[25] shares a similar direction by using a single Transformer to jointly capture sequence dependencies and high-order feature interaction, while simplifying the Transformer structure with a pyramidcompression style. This work can be regarded as a simplified version compared to MTGR. 

As MTGR[8] and OneTrans[25] simply increase the number of query tokens as the number of all the non-sequence tokens, it would be readily observed a significant drop in serving efficiency in practice (see Section 4). Besides, a unified transformer structure for modeling feature interaction is generally insufficient in industrial-scale LRMs [28]. Overall, unified architectures represent a step toward dissolving the long-standing separation between sequence models and feature-interaction stacks, though achieving full unification with minimal architectural overhead remains an open challenge. 

## **3 Methodology** 

## **3.1 Problem Statement** 

Let U and I denote the user and item spaces. For a user _𝑢_ ∈U, denote the raw behavioral history as _𝑆_ = [ _𝑖_ 1[(] _[𝑢]_[)] _, . . . ,𝑖𝐾_[(] _[𝑢]_[)][]][with each] _𝑖𝑡_[(] _[𝑢]_[)] ∈I, and let _𝑢_ represent the accompanying non-sequential descriptors such as profile attributes, contextual signals, and cross features. Given a candidate item _𝑣_ ∈I, the goal is to estimate the probability that user _𝑢_ engages with item _𝑣_ : 

**==> picture [166 x 9] intentionally omitted <==**

where _𝑦_ ∈{0 _,_ 1} indicates whether the interaction occurs. 

The model parameters are learned from historical data D = {( _𝑆,𝑢, 𝑣,𝑦_ )} by minimizing the standard binary cross-entropy objective: 

**==> picture [214 x 25] intentionally omitted <==**

where _𝑦_ ˆ = _𝑓𝜃_ ( _𝑆,𝑢, 𝑣_ ) denotes the predicted engagement probability produced by the LRM. 

## **3.2 Overall Framework** 

Traditional LRM architectures generally adopt a pipelined design by performing sequence modeling like LONGER [2] first, and the query token containing the compressed sequence information is then used for subsequence feature interaction like RankMixer[28]. As discussed before, this separate pipeline generally results in an insufficient modeling for both sequence modeling and heterogeneous feature interaction. To overcome the limitation, this work proposes a unified hybrid framework that jointly models non-sequential (NS) tokens and long behavioral sequences through a stack of HyFormer layers. 

The overall architecture of HyFormer is presented in Figure 1. As shown in the figure, each HyFormer layer integrates two complementary mechanisms: (1) _Query Decoding_ , which expands nonsequential and sequential features into multiple semantic **global tokens** (i.e., sequence queries) via MLP-based query generation and performs cross-attention over long-sequence K/V pairs, enabling global information to directly shape the representation of sequence tokens; and (2) _Query Boosting_ , which applies MLP-Mixer-style token mixing to strengthen interactions among decoded queries and non-sequence tokens. 

By tightly coupling global heterogeneous-feature mixing with efficient long-sequence modeling, the proposed framework achieves richer heterogeneous interactions, deeper utilization of sequential structure, and more favorable performance and computation cost compared with existing separate pipelined architectures. 

## **3.3 Query Generation** 

_3.3.1 Input Tokenization._ Following the tokenization strategy in RankMixer[28], input tokens can be organized either by _semantic grouping_ or by _automatic splitting_ . Semantic grouping partitions tokens according to their intrinsic meanings (e.g., user, context, or behavior semantics), while auto-split flattens all features into a single embedding and applies uniform splitting without explicit semantic distinctions. In practice, given the clear semantic roles of input features in our setting, HyFormer adopts semantic grouping to preserve structured inductive bias and improve interpretability. 

_3.3.2 Query Generation._ The Query Generation module converts heterogeneous non-sequential features into semantic query tokens used for decoding long behavioral sequences. All non-sequential feature vectors _𝐹_ 1 _, 𝐹_ 2 _, . . . , 𝐹𝑀_ ∈ R[1][×] _[𝐷]_ are concatenated and mapped through a lightweight feed-forward network. In addition, a global sequence-level summary is obtained via pooling over the behavioral sequence representations and treated as an additional shared input, analogous to non-sequential features. 

The queries are generated by combining non-sequential features with the pooled sequence summary through a lightweight projection: 

**==> picture [232 x 12] intentionally omitted <==**

where 

Global Info = Concat[�] _𝐹_ 1 _, . . . , 𝐹𝑀,_ MeanPool( _𝑆𝑒𝑞_ )[�] _._ (4) 

--- end of page.page_number=3 ---

Conference acronym ’XX, June 03–05, 2025, Woodstock, NY 

Huang et al. 

**==> picture [506 x 213] intentionally omitted <==**

**Figure 1: Overview of the proposed HyFormer architecture. The new arch introduces global tokens that derived from original "candidate item" in sequence modeling, and revisits the roles of long-sequence modeling and feature interaction by boosting the query capacity of long-sequence via MLP-Mixer-based feature interaction. It frames the LRM modeling task as an alternating optimization process through the alternation of** _**Query Decoding**_ **and** _**Query Boosting**_ **modules.** 

To maintain serving efficiency, the module supports feature selection and optional query compression, keeping the number of generated queries stable while preserving sufficient representational capacity for downstream decoding. 

In deeper HyFormer layers, queries are not regenerated through MLPs. Instead, each layer reuses the queries from the previous layer, effectively using deeper cross-attention outputs as updated queries to interrogate the long sequence with progressively richer semantics. 

## **3.4 Query Decoding** 

The Query Decoding module is responsible for transforming nonsequential features into semantic queries and extracting targetaware information from long behavioral sequences through cross attention. With the layer-wise key–value representations of the long sequence produced by the Sequence Representation Encoding module, Query Decoding module decodes the K/V representation with the multiple query tokens from the Query Generation Module via the multi-query cross attention mechanism. 

_3.4.1 Sequence Representation Encoding._ HyFormer supports multiple sequence encoding strategies with different capacity-efficiency trade-off. Given the behavioral sequence _𝑆_ , each strategy produces layer-wise key–value representations ( _𝐾𝑙_[(] _[𝑠]_[)] _,𝑉𝑙_[(] _[𝑠]_[)] ) for subsequent decoding. 

_(i) Full Transformer Encoding[15]._ At the highest modeling capacity, a standard Transformer encoder is applied: 

**==> picture [169 x 11] intentionally omitted <==**

which captures fine-grained interactions and long-range dependencies via full self-attention. 

_(ii) LONGER [2]-style Efficient Encoding._ To improve efficiency for long sequences, full self-attention is replaced by cross-attention between a compact short sequence and the full history: 

**==> picture [174 x 11] intentionally omitted <==**

where _𝑆_ short is a compact short sequence with length _𝐿𝐻_ ≪ _𝐿𝑆_ . Here, _𝑆_ short serves as the query, while _𝑆_ is used as both keys and values. This formulation replaces full self-attention and reduces the computational complexity from O( _𝐿𝑆_[2][)][ to][ O(] _[𝐿][𝐻][𝐿][𝑆]_[)][.] 

_(iii) Decoder-style Lightweight Encoding._ For latency-critical scenarios, sequence representations are transformed using attentionfree feed-forward operations: 

**==> picture [154 x 12] intentionally omitted <==**

trading contextual capacity for minimal computational cost. 

Across all variants, the resulting representations are linearly projected to obtain layer-specific key–value states: 

**==> picture [174 x 12] intentionally omitted <==**

Key–value states are recomputed at each layer, allowing sequence features to evolve jointly with decoder depth while supporting flexible deployment configurations. 

_3.4.2 Query Decoding via Cross-Attention._ Given the sequencespecific query tokens and the corresponding layer-wise key–value representations, HyFormer performs Query Decoding through crossattention. For each behavioral sequence _𝑆_ at layer _𝑙_ , the decoded query representations are obtained as: 

**==> picture [184 x 12] intentionally omitted <==**

--- end of page.page_number=4 ---

Conference acronym ’XX, June 03–05, 2025, Woodstock, NY 

HyFormer 

where CrossAttn(·) denotes a standard multi-head cross-attention operation, and _𝑄_ ( _𝑙_ ) ∈ R _[𝑁]_[×] _[𝐷]_ represents the query token used at layer _𝑙_ . 

This decoding step allows global, non-sequential features to directly attend to long behavioral sequences, injecting contextual signals into the sequence-aware query representations. The decoded query _𝑄_[˜] ( _𝑙_ ) are then used as the semantic interface for subsequent interaction and boosting modules. 

## **3.5 Query Boosting** 

The Query Boosting module enhances query representations before they are fed into the subsequent cross-attention layer. After the decoding step, the queries already encode sequence-aware information, but their interactions with static non-sequential heterogeneous features remain underexplored. Query Boosting addresses this limitation by explicitly mixing information across query tokens and injecting additional non-sequence-feature signals. 

With the decoded output, the unified query representation is defined as 

**==> picture [178 x 12] intentionally omitted <==**

where _𝑇_ = _𝑁_ + _𝑀_ , _𝑄_[˜] ( _𝑙_ ) ∈ R _[𝑁]_[×] _[𝐷]_ denotes the set of decoded query tokens obtained at layer _𝑙_ , and the remaining _𝑀_ tokens correspond to non-sequential feature embeddings. 

Specifically, the boosting module applies an MLP-Mixer-style [14] lightweight token-mixing operation inspired by RankMixer [28] to enrich the decoded queries. Each query token _𝑞𝑡_ ∈ _𝑄_ is first partitioned into _𝑇_ channel subspaces: 

**==> picture [200 x 13] intentionally omitted <==**

For each subspace index _ℎ_ ∈{1 _, . . . ,𝑇_ }, MLP-Mixer aggregates information from all token positions by concatenating the corresponding subspaces: 

**==> picture [192 x 14] intentionally omitted <==**

Collecting all mixed tokens yields the token-mixed representation 

**==> picture [173 x 11] intentionally omitted <==**

The mixed queries are further refined by a lightweight per-token feed-forward module: 

**==> picture [164 x 12] intentionally omitted <==**

where PerToken-FFN(·) applies an independent feed-forward transformation to each query token, enabling subspace-specific refinement while preserving linear computational complexity. 

Finally, a residual connection is applied to stabilize optimization and preserve the original decoded semantics: 

**==> picture [150 x 12] intentionally omitted <==**

The boosted queries are then passed to the next HyFormer layer, allowing deeper layers to interrogate long behavioral sequences with progressively richer and more expressive representations. 

## **3.6 HyFormer Module** 

The HyFormer module is constructed by stacking multiple layers, each consisting of a _Query Decoding_ block followed by a _Query Boosting_ block. At each layer, semantic queries interact with the long behavioral sequence via cross-attention, and the resulting sequence-aware representations are further refined to serve as inputs to deeper layers. 

Formally, at layer _𝑙_ , the Query Decoding block takes the incoming global queries _𝑄_[(] _[𝑙]_[−][1][)] and performs cross-attention over the layerwise key–value representations ( _𝐾_[(] _[𝑙]_[)] _,𝑉_[(] _[𝑙]_[)] ) derived from the long sequence: 

**==> picture [188 x 13] intentionally omitted <==**

The decoded queries _𝑄_[�][(] _[𝑙]_[)] are then concatenated with the nonsequential tokens and passed to the Query Boosting block, which applies a lightweight token-wise transformation to enrich the query representations: 

**==> picture [206 x 12] intentionally omitted <==**

By stacking multiple such layers, HyFormer progressively refines the semantic queries, enabling deeper layers to abstract the long sequence with increasingly expressive representations. The output of the top HyFormer layer is fed into downstream MLPs for final predictions, enabling efficient and flexible integration of heterogeneous non-sequential features with long behavioral sequences in LRMs. 

## **3.7 Multi-Sequence Modeling** 

**==> picture [242 x 181] intentionally omitted <==**

**Figure 2: Multi-Sequence Modeling in HyFormer.** 

In industrial recommendation scenarios, user behaviors are often organized as multiple heterogeneous sequences, for example, videowatch sequence and product-purchase sequence. As practical multisequences are generally with different feature spaces and semantic representations, we empirically find that simple sequence-merge that adopted by MTGR[8] or OneTrans[25] would lead to a significant degradation in performance (see Section 4). Thus, instead of merging different sequences into a single unified stream, HyFormer 

--- end of page.page_number=5 ---

Conference acronym ’XX, June 03–05, 2025, Woodstock, NY 

Huang et al. 

processes each behavior sequence independently in each HyFormer block for both efficiency and effectiveness. As shown in Figure 2, for each sequence, a dedicated set of query tokens is constructed and used to perform Query Decoding over the corresponding sequence representations. This design preserves sequence-specific semantics during decoding, while enabling cross-sequence interaction to be handled later through query-level token mixing, without requiring explicit sequence concatenation. 

## **3.8 Training and Deployment Optimization** 

_3.8.1 GPU Pooling for Long-Sequence._ User long-sequence features can be extremely large, incurring significant data-transfer overhead (e.g., Host-to-Device memory copies) and high memory pressure on the host. Fortunately, the number of truly unique feature IDs in such sequences is limited (typically 25% of the total tokens). We exploit this sparsity to deduplicate features, substantially reducing transfer costs and host-memory footprint. Specifically, before graph execution, features are stored in a compressed embedding-table. - During execution, we build a high performance forward operator that reconstructs the original sequence features directly on the GPU. In the backward pass, the companion backward operator aggregates gradients from the sequence features into gradients for the embedding table. These gradients are then propagated upstream to update the sparse parameters. 

_3.8.2 Asynchronous AllReduce._ To mitigate idle time introduced by synchronous gradient aggregation, the system enables asynchronous AllReduce, allowing the gradient synchronization of step _𝑘_ to overlap with the forward and backward computation of step _𝑘_ +1. This design effectively eliminates communication bubbles and maximizes GPU utilization. The trade-off, however, is the introduction of one-step staleness for dense parameters: since their gradients are only available after the asynchronous reduction completes, the update rule becomes _𝑊𝑘_ = _𝑊𝑘_ −1 + _𝑔𝑘_ −1 indicating that dense parameters at step _𝑘_ use gradients from the previous step. In contrast, sparse parameters can be updated immediately after their local gradients are computed, yielding _𝑊𝑘_ = _𝑊𝑘_ −1 + _𝑔𝑘_ and thus effectively staying one step ahead of the dense parameter updates. Although this hybrid update schedule introduces a small degree of temporal inconsistency between dense and sparse parameter states, empirical results indicate that this staleness does not degrade convergence quality or model performance in practice. 

## **4 Experiments** 

## **4.1 Experimental Setting** 

_4.1.1 Datasets._ We evaluate our model on the Click Rate (CTR) prediction task in the Douyin Search System, a real-world and largescale industrial search recommendation scenario at ByteDance. The dataset is derived from a subset of online user interaction logs spanning 70 consecutive days and comprises 3 billion samples. Each sample incorporates user features, query features, document features, cross-features, and several sequential features. The three primary sequences used in the model are defined as follows: 

- Long-term sequence: The user’s long-term search and click behavior sequence, the length of which can be tailored as needed, with an upper bound of 3000 adopted in this study. 

- Search sequence: The user’s top-50 search behavior items, filtered by the Query Search module. 

- Feed sequence: The user’s top-50 feed behavior items, filtered by the Query Search module. 

_4.1.2 Baselines._ We compared our model against several strong baselines, which can be categorized into two architectural paradigms: Traditional Two-Stage Models and Unified-Architecture Models. 

Traditional Two-Stage Models follow the prevalent mainstream design where sequence modeling and feature interaction are separated into two sequential stages. Specifically, sequential representations are first generated through a dedicated sequence modeling module and subsequently crossed with token-level representations of other features. For long-sequence modeling, we used the LONGER[2] or Full Transformer[15] architecture. To capture interactions between tokenized features, we employed several established architectures designed for feature interaction, including RankMixer[28], Full Transformer[15], and Wukong[24]. 

Unified-Block Models, in contrast, adopt a joint modeling approach where both sequential and non-sequential features are tokenized and processed simultaneously within a single model block. This integrates sequence modeling and heterogeneous feature interaction into one unified stage. An example is MTGR[8], which tokenizes all features and models them jointly using a transformer-style backbone. Similarly, OneTrans[25] follows a comparable simplified design, as it adopts a pyramid-compressed structure as backbone. In our implementation of the MTGR/OneTrans models, we performs MTGR/OneTrans (LONGER) for only cross-attention between non-sequential and sequential features, without the calculation of inner-sequence self-attention. Besides, we perform MTGR/OneTrans (Full Transformer) with full self-attention in sequence to achieve better performance with increased FLOPs. 

_4.1.3 Evaluation Metrics._ For offline evaluation, we employ Querylevel AUC (Area Under the Curve) which calculates the AUC[9] for samples within each query and then averages the results across all queries. We also report the number of dense parameters and training FLOPs, with the latter computed using a batch size of 2048. 

_4.1.4 Implementation Details._ For the convenience of our experiment, the recommendation model is cold-started for offline evaluation and warmed up with checkpoints for online evaluation. All baselines utilize the same 2048 batch size and optimizer settings. The input token count for all MLPMixer modules is aligned to 16. In the multi-sequence HyFormer implementation, it com- prises 13 non sequential tokens and 3 global tokens—one per sequence—summing to a total of 16 tokens. All models are trained with the same hyperparameter tuning, and experiments are conducted on a 64-GPUs cluster. 

## **4.2 Overall Performance** 

_4.2.1 Comparison of existing methods._ Our proposed HyFormer architecture achieves the highest AUC among all evaluated models, outperforming both traditional two-stage models (termed BaseArch) and other unified-block models (termed UniArch). Within the BaseArch group, performance varies significantly with component choice: for feature interaction, RankMixer [28] consistently outperforms 

--- end of page.page_number=6 ---

Conference acronym ’XX, June 03–05, 2025, Woodstock, NY 

HyFormer 

**Table 1: Overall Performance on Industrial Dataset** 

|**Sequence Modeling**|**Feature Interaction**|**Feature Interaction**|**AUC**↑|Δ**AUC**|**Params**<br>**(**×106**)**|**FLOPs**<br>**(**×1012**)**|
|---|---|---|---|---|---|---|
||**BaseArch: Traditional Two-Stage Models**||||||
|LONGER[2]|RankMixer[14,|28]|0.6478|–|386|3.5|
|LONGER[2]|Full Transformer[15]||0.6472|-0.09%|416|6.2|
|LONGER[2]|Wukong[24]||0.6465|-0.20%|385|5.2|
|Full Transformer[15]|RankMixer[14,|28]|0.6481|+0.05%|388|6.6|
|Full Transformer[15]|Full Transformer[15]||0.6474|-0.06%|418|9.3|
|Full Transformer[15]|Wukong[24]||0.6468|-0.15%|387|8.3|
|||**UniArch: Unifed-Block Models**|||||
|MTGR/OneTrans (w/ LONGER)[8, 25]|||0.6480|+0.03%|406|6.6|
|MTGR/OneTrans (w/ Full Transformer)[8, 25]|||0.6483|+0.08%|450|21.9|
|**HyFormer (Ours)**|||**0.6489**|+0.17%|418|3.9|



Self-Attention and Wukong[24], while for sequence modeling, incorporating full self-attention within the sequence generally yields gains. Notably, the best-performing BaseArch combination that employs a Full Transformer for sequence modeling with RankMixer still falls short of HyFormer, owing to its inherent limitation of unidirectional information flow. Furthermore, it is evident from the table that HyFormer demonstrates superior computational efficiency. Despite achieving the highest accuracy, it requires only 3.9×1012 total FLOPs, including forward and backward propagation during training. This computational cost is significantly lower than that of most competitors, including other high-performing models such as MTGR[8]. The overall performance results highlight the inherent limitations of the traditional two-stage paradigm. 

Unified architectures like HyFormer and MTGR demonstrate that integrating sequence modeling and feature interaction into a cohesive design enhances overall effectiveness. However, as evidenced by the results in the table, MTGR/OneTrans[8, 25] relies on SelfAttention for feature interaction—an approach that often degrades AUC and significantly compromises computational efficiency in the interaction module[28]. HyFormer, therefore, distinguishes itself by achieving the best accuracy without resorting to such costly substitutions or complex modeling on the sequence key-value side. This validates its core design principle of iterative query decoding and boosting within a unified block. Besides, MTGR/OneTrans combines Global Tokens and Seq Tokens as keys, while exclusively employing Global Tokens as queries. This design facilitates Global Tokens to attend more readily to themselves rather than sequence tokens. In contrast, HyFormer enforces a separated information flow: it first compresses and absorbs concrete sequence item information into Global Tokens, and then conducts interaction between different abstract Global Tokens, with this two-step process repeatedly stacked across layers. Furthermore, the hybrid architecture of HyFormer offers greater flexibility for future scaling. It allows for independent adjustment of interaction layers/dimensions and sequence modeling layers/dimensions, providing a more adaptable framework than methods that rigidly bind feature interaction and sequence modeling within a single standard attention layer. 

_4.2.2 Ablation Study._ Table 2 presents an ablation study on the primary contributors to HyFormer’s performance improvement. First, we ablate the components of the query. The HyFormer query is generated from three sources: global non-sequential features, multiple sequences pooling tokens, and the original target features. Experiments show that reverting the query to its original, targetfeature-only state severely limits subsequent deep feature interaction, causing a 0.08% AUC decline. Removing the cross-sequence pooling tokens from the full query also leads to a 0.05% AUC loss, confirming that inter-sequence interaction contributes meaningfully within the HyFormer structure. 

Second, we evaluate the overall architectural change. Restoring the baseline architecture (LONGER + RankMixer), which applies sequential modeling followed by separate feature interaction, shows that even with enriched query information, the lack of deepened interaction caps the gains, yielding only a 0.03% AUC improvement(-0.14% vs -0.17%). In contrast, within the HyFormer framework which is designed to strengthen interaction throughout the model, expanding query information delivers a significantly larger 0.08% AUC gain. 

Third, we conduct an ablation study on the multi-sequence modeling strategy within HyFormer. Two principal paradigms exist for handling multiple sequences: merging sequences into one via dimension alignment and concatenation for joint modeling, or keeping sequences separate and modeling them independently. HyFormer adopts the latter approach, using distinct query tokens for each sequence. In our experiments, it is observed that the sequence merging and query sharing resulted in a significant AUC loss of 0.06%. Consequently, this presents the advantages of the HyFormer in expanding queries and enabling broader feature interaction. Additionally, merging forces disparate sequences to share global tokens, ignoring their distinctiveness. The resulting representations capture far less differentiated information than HyFormer’s separate modeling of each sequence. We speculate that this inherent limitation of sequence merging also partly explains why models like MTGR and OneTrans underperform compared to HyFormer. 

In summary, the HyFormer architecture provides a versatile multi-sequence modeling framework by employing independent 

--- end of page.page_number=7 ---

Conference acronym ’XX, June 03–05, 2025, Woodstock, NY 

Huang et al. 

**Table 2: Ablation Study on HyFormer Components** 

|**Confguration**|**AUC**↑|Δ**AUC**|**Params**<br>**(**×106**)**|**FLOPs**<br>**(**×1012**)**|
|---|---|---|---|---|
|**Ablation of Query Global Context**|||||
|HyFormer|0.6489|-|418|3.9|
|Query w/o Seq Pooling Tokens|0.6486|-0.05%|415|3.9|
|Query w/o Nonseq and Seq Pooling Tokens|0.6484|-0.08%|414|3.8|
|**Ablation of Query Boosting**|||||
|HyFormer|0.6489|-|418|3.9|
|HyFormer w/o Global Tokens|0.6484|-0.08%|414|3.8|
|BaseArch w/ Global Tokens|0.6480|-0.14%|505|3.6|
|BaseArch w/o Global Tokens|0.6478|-0.17%|387|3.5|
|**Ablation of Multi-Sequence Modeling**|||||
|HyFormer|0.6489|-|418|3.9|
|HyFormer + Merge Seq|0.6485|-0.06%|397|3.9|



tokens for different sequences, thereby eliminating the need for forced alignment of side information or sparse dimensions across sequences. This design not only preserves the inherent distinctions between sequences to a great extent, but also enables the adaptive allocation of more global tokens to more important sequences, which has yielded measurable gains in our offline experiments. 

## **4.3 Scaling Analysis** 

In this section, we present the scaling analysis of model performance with respect to sequence side information, FLOPs, and the number of parameters. As shown in the overall performance in Table 1, under the paradigm of first performing sequential modeling and then performing heterogeneous feature interaction, LONGER + RankMixer achieves the best performance and is currently the production baseline. Therefore, we use it as the control group as BaseArch in the scaling experiments to compare the scaling performance of the HyFormer architecture. 

**==> picture [242 x 98] intentionally omitted <==**

**----- Start of picture text -----**<br>
0.6 Base 0.6 Base<br>0.5 Hyformer Hyformer<br>0.4 0.4<br>0.3<br>0.2 0.2<br>0.1<br>0.0 0.0<br>-0.1<br>-0.2 -0.2<br>300M 400M 600M 1100M 3T 4T 6T 10T<br>Params FLOPs<br>(a) AUC Scaling with Params (b) AUC Scaling with FLOPs<br>AUC(%) AUC(%)<br>**----- End of picture text -----**<br>


**Figure 3: Scaling performance with respect to FLOPs and model parameters.** 

_4.3.1 Parameters & FLOPs._ We examine the scaling law of the HyFormer architecture across model sizes ranging from 200M to 1B+ parameters. The results are shown in Figure 3(a). As can be observed, while HyFormer initially outperforms the baseline LONGER + RankMixer model, it maintains strong scaling benefits overall, exhibiting a steeper slope than the baseline. This indicates that the 

bidirectional information flow, enabled by the alternating stacked layers of the LONGER and RankMixer in HyFormer, allows it to achieve significantly greater gains from increasing depth compared to the baseline at similar parameter scales. A similar pattern emerges when scaling law is analyzed in terms of computational cost (FLOPs). As shown in Figure 3(b), AUC increases steadily with FLOPs, following a strong power-law trend. This indicates that increasing computational resources enables the model to process sequences with richer information, benefiting from the expansion of the initial query and the repeated enhancement of the query through feature interaction in MLP-Mixer, ultimately leading to greater AUC improvement. 

These results suggest that the architectural design of HyFormer prioritizes scaling efficiency, yielding greater gains per parameter via enriched heterogeneous feature interactions, which results in a steeper performance scaling curve. 

**Table 3: Scaling with Sequence Sparse Dim** 

|**Seq Length**|**Arch**<br>**Seq Sparse Dim**<br>**AUC**↑<br>Δ**AUC**<br>Δ**AUC Gap**|
|---|---|
|1k|BaseArch<br>64<br>0.6478<br>-<br>-<br>224<br>0.6484<br>+0.09%<br>-|
||HyFormer<br>64<br>0.6489<br>-<br>-<br>224<br>0.6497<br>+0.12%<br>+0.03%|
|3k|BaseArch<br>64<br>0.6486<br>-<br>-<br>224<br>0.6490<br>+0.06%<br>-|
||HyFormer<br>64<br>0.6499<br>-<br>-<br>224<br>0.6507<br>+0.12%<br>+0.06%|



_4.3.2 Sparse Dim._ We also analyzed how model performance varies with the expansion of the sequence token input dimension (sparse embedding dim), i.e., the richness of sequence side information. Our experiments show that, regardless of sequence length, enriching sequence side information consistently brings greater benefits to the HyFormer framework than to the baseline LONGER + RankMixer framework. As shown in Table 3, for sequences of length 1000, expanding the sparse dimension width from the original 64 dimensions with three side information types (item ID, search query textnet classification, and timestamp) to 224 dimensions with seven types (adding search query ID, author ID, event ID, and playtime) yielded a ΔAUC of 0.09% for the baseline, compared to a 0.12% gain for HyFormer. The improvement for HyFormer is significantly larger, a trend that holds across other sequence lengths in experiments. Furthermore, the performance gap between HyFormer and the BaseArch widens as sequences grow longer, with the additional gain from dimension expansion increasing from 0.03% at 1k sequence length to 0.06% at 3k. 

These results indicate that expanding the sequence key/value information delivers greater value within the HyFormer framework, and this advantage becomes more pronounced with longer sequences. The benefit stems from HyFormer’s ability to integrate richer global information into sequence queries, coupled with the bidirectional information flow between its LONGER and Mixer modules, which collectively enable more thorough feature interaction. 

--- end of page.page_number=8 ---

Conference acronym ’XX, June 03–05, 2025, Woodstock, NY 

HyFormer 

## **4.4 Online A/B Tests** 

This section presents the online A/B test results for HyFormer model on the Douyin Search platform, where it was evaluated against strong existing RankMixer baseline. For online evaluation, we employ three key metrics: Average Watch Time Per User, Video Finish Play Count Per User, and Query Change Rate. In particular, the Query Change Rate quantifies the probability of a user manually refining a search query to a more specific one (e.g., from “iPhone” to “iPhone 17 Pro”), which is calculated as follows: 

**==> picture [174 x 21] intentionally omitted <==**

where _𝑁_ reform is the number of distinct user-query pairs with query reformulation, and _𝑁_ total is the total number of distinct user-query pairs. This metric serves as an indicator of a negative search experience for users. 

As shown in Table 4, the online A/B Test confirms substantial improvements across key metrics: a 0.293% increase in average watch time per user, a 1.111% growth in video finish play count per user and a 0.236% decrease in query change rate. These significant gains demonstrate the practical value and effectiveness of HyFormer in a real-world, billion-user platform environment. 

**Table 4: Online A/B Test Results on Douyin** 

|**Online Test Metrics**|**Gain**|
|---|---|
|Average Watch Time Per User↑|+0.293%|
|Video Finish Play Count Per User↑|+1.111%|
|Query Change Rate↓|-0.236%|



## **5 Conclusions** 

In this paper, we propose the HyFormer architecture. In contrast to the prevalent "Long Sequence Modeling, Then Feature Interaction" paradigm which first performs sequential modeling and then conducts heterogeneous feature interaction in a unidirectional flow, HyFormer introduces Global Tokens to redefine the roles of long-sequence modeling and feature interaction by boosting the query capacity via feature interaction. The architecture alternates between two core components: Query Decoding and Query Boosting. From a sequential modeling perspective, this corresponds to an iterative optimization process that alternates between decoding long sequences using the Global Tokens and enhancing the Global Tokens through cross-feature interaction. This design provides a novel and effective framework for more thorough sequence modeling and feature interaction, while also providing a flexible paradigm for multi-sequence modeling. Extensive offline and online experiments validate the superiority of upgrading from a unidirectional information flow to a bidirectional, co-evolutionary paradigm, and also raise the scaling ceiling for future LRMs in industry. 

## **References** 

> [1] Fedor Borisyuk, Mingzhou Zhou, Qingquan Song, Siyu Zhu, Birjodh Tiwana, Ganesh Parameswaran, Siddharth Dangi, Lars Hertel, Qiang Charles Xiao, Xiaochen Hou, et al. 2024. LiRank: Industrial Large Scale Ranking Models at LinkedIn. In _Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining_ . 4804–4815. 

- [2] Zheng Chai, Qin Ren, Xijun Xiao, Huizhi Yang, Bo Han, Sijun Zhang, Di Chen, Hui Lu, Wenlin Zhao, Lele Yu, Xionghang Xie, Shiru Ren, Xiang Sun, Yaocheng Tan, Peng Xu, Yuchao Zheng, and Di Wu. 2025. LONGER: Scaling Up Long Sequence Modeling in Industrial Recommenders. arXiv:2505.04421 [cs.IR] https: //arxiv.org/abs/2505.04421 

- [3] Jianxin Chang, Chenbin Zhang, Zhiyi Fu, Xiaoxue Zang, Lin Guan, Jing Lu, Yiqun Hui, Dewei Leng, Yanan Niu, Yang Song, and Kun Gai. 2023. TWIN: TWo-stage Interest Network for Lifelong User Behavior Modeling in CTR Prediction at Kuaishou. arXiv:2302.02352 [cs.IR] https://arxiv.org/abs/2302.02352 

- [4] Qiwei Chen, Yue Xu, Changhua Pei, Shanshan Lv, Tao Zhuang, and Junfeng Ge. 2022. Efficient long sequential user data modeling for click-through rate prediction. _arXiv preprint arXiv:2209.12212_ (2022). 

- [5] Yufei Feng, Fuyu Lv, Weichen Shen, Menghan Wang, Fei Sun, Yu Zhu, and Keping Yang. 2019. Deep session interest network for click-through rate prediction. _arXiv preprint arXiv:1905.06482_ (2019). 

- [6] Huan Gui, Ruoxi Wang, Ke Yin, Long Jin, Maciej Kula, Taibai Xu, Lichan Hong, and Ed H Chi. 2023. Hiformer: Heterogeneous feature interactions learning with transformers for recommender systems. _arXiv preprint arXiv:2311.05884_ (2023). 

- [7] Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, and Xiuqiang He. 2017. DeepFM: A Factorization-Machine based Neural Network for CTR Prediction. arXiv:1703.04247 [cs.IR] https://arxiv.org/abs/1703.04247 

- [8] Ruidong Han, Bin Yin, Shangyu Chen, He Jiang, Fei Jiang, Xiang Li, Chi Ma, Mincong Huang, Xiaoguang Li, Chunzhen Jing, Yueming Han, MengLei Zhou, Lei Yu, Chuan Liu, and Wei Lin. 2025. MTGR: Industrial-Scale Generative Recommendation Framework in Meituan. In _Proceedings of the 34th ACM International Conference on Information and Knowledge Management (CIKM ’25)_ . ACM, 5731–5738. doi:10.1145/3746252.3761565 

- [9] David J Hand and Robert J Till. 2001. A simple generalisation of the area under the ROC curve for multiple class classification problems. _Machine learning_ 45, 2 (2001), 171–186. 

- [10] Kirill Khrylchenko, Artem Matveev, Sergei Makeev, and Vladimir Baikalov. 2025. Scaling recommender transformers to one billion parameters. _arXiv preprint arXiv:2507.15994_ (2025). 

- [11] Jianxun Lian, Xiaohuan Zhou, Fuzheng Zhang, Zhongxia Chen, Xing Xie, and Guangzhong Sun. 2018. xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems. In _Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD ’18)_ . ACM, 1754–1763. doi:10.1145/3219819.3220023 

- [12] Pi Qi, Xiaoqiang Zhu, Guorui Zhou, Yujing Zhang, Zhe Wang, Lejian Ren, Ying Fan, and Kun Gai. 2020. Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction. arXiv:2006.05639 [cs.IR] https://arxiv.org/abs/2006.05639 

- [13] Zihua Si, Lin Guan, Zhongxiang Sun, Xiaoxue Zang, Jing Lu, Yiqun Hui, Xingchao Cao, Zeyu Yang, Yichen Zheng, Dewei Leng, Kai Zheng, Chenbin Zhang, Yanan Niu, Yang Song, and Kun Gai. 2024. TWIN V2: Scaling Ultra-Long User Behavior Sequence Modeling for Enhanced CTR Prediction at Kuaishou. In _Proceedings of the 33rd ACM International Conference on Information and Knowledge Management (CIKM ’24)_ . ACM, 4890–4897. doi:10.1145/3627673.3680030 

- [14] Ilya O Tolstikhin, Neil Houlsby, Alexander Kolesnikov, Lucas Beyer, Xiaohua Zhai, Thomas Unterthiner, Jessica Yung, Andreas Steiner, Daniel Keysers, Jakob Uszkoreit, et al. 2021. Mlp-mixer: An all-mlp architecture for vision. _Advances in neural information processing systems_ 34 (2021), 24261–24272. 

- [15] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. _Advances in neural information processing systems_ 30 (2017). 

- [16] Ruoxi Wang, Rakesh Shivanna, Derek Cheng, Sagar Jain, Dong Lin, Lichan Hong, and Ed Chi. 2021. DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems. In _Proceedings of the Web Conference 2021 (WWW ’21)_ . ACM, 1785–1797. doi:10.1145/3442381.3450078 

- [17] Xue Xia, Pong Eksombatchai, Nikil Pancha, Dhruvil Deven Badani, Po-Wei Wang, Neng Gu, Saurabh Vishwas Joshi, Nazanin Farahpour, Zhiyuan Zhang, and Andrew Zhai. 2023. TransAct: Transformer-based Realtime User Action Model for Recommendation at Pinterest. In _Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD ’23)_ . ACM, 5249–5259. doi:10.1145/3580305.3599918 

- [18] Songpei Xu, Shijia Wang, Da Guo, Xianwen Guo, Qiang Xiao, Bin Huang, Guanlin Wu, and Chuanjiang Luo. 2025. Climber: Toward Efficient Scaling Laws for Large Recommendation Models. In _Proceedings of the 34th ACM International Conference on Information and Knowledge Management (CIKM ’25)_ . ACM, 6193–6200. doi:10. 1145/3746252.3761561 

- [19] Yi Xu, Chaofan Fan, Jinxin Hu, Yu Zhang, Zeng Xiaoyi, and Jing Zhang. 2025. STORE: Semantic Tokenization, Orthogonal Rotation and Efficient Attention for Scaling Up Ranking Models. _arXiv preprint arXiv:2511.18805_ (2025). 

- [20] Liren Yu, Wenming Zhang, Silu Zhou, Tao Zhang, Zhixuan Zhang, and Dan Ou. 2025. HHFT: Hierarchical Heterogeneous Feature Transformer for Recommendation Systems. arXiv:2511.20235 [cs.IR] https://arxiv.org/abs/2511.20235 

--- end of page.page_number=9 ---

Conference acronym ’XX, June 03–05, 2025, Woodstock, NY 

Huang et al. 

- [21] Zhichen Zeng, Xiaolong Liu, Mengyue Hang, Xiaoyi Liu, Qinghai Zhou, Chaofei Yang, Yiqun Liu, Yichen Ruan, Laming Chen, Yuxin Chen, Yujia Hao, Jiaqi Xu, Jade Nie, Xi Liu, Buyun Zhang, Wei Wen, Siyang Yuan, Hang Yin, Xin Zhang, Kai Wang, Wen-Yen Chen, Yiping Han, Huayu Li, Chunzhi Yang, Bo Long, Philip S. Yu, Hanghang Tong, and Jiyan Yang. 2025. InterFormer: Effective Heterogeneous Interaction Learning for Click-Through Rate Prediction. arXiv:2411.09852 [cs.IR] https://arxiv.org/abs/2411.09852 

- [22] Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, et al. 2024. Actions speak louder than words: Trillion-parameter sequential transducers for generative recommendations. _arXiv preprint arXiv:2402.17152_ (2024). 

- [23] Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, Yinghai Lu, and Yu Shi. 2024. Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations. arXiv:2402.17152 [cs.LG] https://arxiv.org/abs/2402.17152 

- [24] Buyun Zhang, Liang Luo, Yuxin Chen, Jade Nie, Xi Liu, Daifeng Guo, Yanli Zhao, Shen Li, Yuchen Hao, Yantao Yao, et al. 2024. Wukong: Towards a scaling law for large-scale recommendation. _arXiv preprint arXiv:2403.02545_ (2024). 

- [25] Zhaoqi Zhang, Haolei Pei, Jun Guo, Tianyu Wang, Yufei Feng, Hui Sun, Shaowei Liu, and Aixin Sun. 2025. OneTrans: Unified Feature Interaction 

and Sequence Modeling with One Transformer in Industrial Recommender. arXiv:2510.26104 [cs.IR] https://arxiv.org/abs/2510.26104 

- [26] Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang Zhu, and Kun Gai. 2019. Deep interest evolution network for click-through rate prediction. In _Proceedings of the AAAI conference on artificial intelligence_ , Vol. 33. 5941–5948. 

- [27] Guorui Zhou, Xiaoqiang Zhu, Chenru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep interest network for click-through rate prediction. In _Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery & data mining_ . 1059–1068. 

- [28] Jie Zhu, Zhifang Fan, Xiaoxie Zhu, Yuchen Jiang, Hangyu Wang, Xintian Han, Haoran Ding, Xinmin Wang, Wenlin Zhao, Zhen Gong, Huizhi Yang, Zheng Chai, Zhe Chen, Yuchao Zheng, Qiwei Chen, Feng Zhang, Xun Zhou, Peng Xu, Xiao Yang, Di Wu, and Zuotao Liu. 2025. RankMixer: Scaling Up Ranking Models in Industrial Recommenders. arXiv:2507.15551 [cs.IR] https://arxiv.org/abs/2507. 15551 

- [29] Pablo Zivic, Hernan Vazquez, and Jorge Sánchez. 2024. Scaling Sequential Recommendation Models with Transformers. In _Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2024)_ . ACM, 1567–1577. doi:10.1145/3626772.3657816 

--- end of page.page_number=10 ---

