# **InterFormer: Effective Heterogeneous Interaction Learning for Click-Through Rate Prediction** 

Zhichen Zeng[∗][1] Xiaolong Liu[∗][3] Mengyue Hang[∗][2] Xiaoyi Liu[∗][2] Qinghai Zhou[2] Chaofei Yang[2] Yiqun Liu[2] Yichen Ruan[2] Laming Chen[2] Yuxin Chen[2] Yujia Hao[2] Jiaqi Xu[2] Jade Nie[2] Xi Liu[2] Buyun Zhang[2] Wei Wen[2] Siyang Yuan[2] Hang Yin[2] Xin Zhang[2] Kai Wang[2] Wen-Yen Chen[2] Yiping Han[2] Huayu Li[2] Chunzhi Yang[2] Bo Long[2] Philip S. Yu[3] Hanghang Tong[1] Jiyan Yang[2] 1 University of Illinois Urbana-Champaign, 2 Meta AI, 3 University of Illinois Chicago 

{zhichenz, htong}@illinois.edu, {xliu262, psyu}@uic.edu, {hangm, xiaoyliu, chocjy}@meta.com 

## **Abstract** 

Click-through rate (CTR) prediction, which predicts the probability of a user clicking an ad, is a fundamental task in recommender systems. The emergence of heterogeneous information, such as user profile and behavior sequences, depicts user interests from different aspects. A mutually beneficial integration of heterogeneous information is the cornerstone towards the success of CTR prediction. However, most of the existing methods suffer from two fundamental limitations, including (1) _insufficient inter-mode interaction_ due to the unidirectional information flow between modes, and (2) _aggressive information aggregation_ caused by early summarization, resulting in excessive information loss. To address these limitations, we propose a novel module named InterFormer to learn heterogeneous information interaction in an _interleaving_ style. To achieve better interaction learning, InterFormer enables bidirectional information flow for mutually beneficial learning across different modes. To avoid aggressive information aggregation, we retain complete information in each data mode and use a separate Cross Arch for effective information selection and summarization. InterFormer has been deployed across multiple platforms at Meta Ads, achieving 0.15% performance gain and 24% QPS gain compared to prior state-of-the-art models and yielding sizable online impact. 

## **Keywords** 

Recommendation, CTR Prediction, Heterogeneous Information 

## **1 Introduction** 

Click-through rate (CTR) prediction, which predicts the probability of a user clicking an item, is the fundamental task for various applications such as online advertising and recommender systems [78, 79]. The quality of CTR prediction significantly influences company revenue and user experience, drawing extensive attention from academia and industry [22, 27–30, 69, 84, 85]. For example, in ad bidding, CTR prediction helps advertisers optimize the bids and 

Permission to make digital or hard copies of all or part of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for components of this work owned by others than the author(s) must be honored. Abstracting with credit is permitted. To copy otherwise, or republish, to post on servers or to redistribute to lists, requires prior specific permission and/or a fee. Request permissions from permissions@acm.org. _Conference acronym ’XX, June 03–05, 2018, Woodstock, NY_ 

> © 2018 Copyright held by the owner/author(s). Publication rights licensed to ACM. ACM ISBN 978-1-4503-XXXX-X/18/06 https://doi.org/XXXXXXX.XXXXXXX 

target the most receptive audiences. In content recommendation, it enables platforms to suggest relevant content to users. 

To achieve better CTR prediction, it is crucial to capture the user interests in the evolving environment [32, 49, 85]. The abundance of heterogeneous information presents both opportunities and challenges. On the one hand, heterogeneous information depicts user interests from different aspects, providing diverse context [81]. For instance, the non-sequence features, e.g., user profile and context features, offer a static view on general user interests, while behavior sequences provide substantial information for modeling dynamic user interests [49]. On the other hand, the heterogeneous nature of the data requires different modeling approaches and careful integration across different information modes [81]. For example, while modeling interactions among non-sequential information is critical to personalized recommendation [21, 35, 47], capturing sequential dependencies is the major focus for user behavior modeling [5, 39]. 

Most of the existing CTR prediction models fall into two categories, including _non-sequential_ and _sequential models_ . Non-sequential models focus on learning informative embeddings through feature interaction via inner-product [21, 40], MLP [45, 47] and deep structured semantic model [8, 13], but ignore the sequential information in user behaviors. Sequential models, in contrast, employ additional modules like CNN [41], RNN [39, 85] and Attention modules [32, 77, 84], to capture the sequential dependencies in user behaviors. Promising as it might be, existing sequential methods mostly employ a unidirectional information flow, where the nonsequential information is used to guide sequence learning, while the reverse information flow from sequence to non-sequence is largely ignored, resulting in insufficient inter-mode interaction. For example, the non-sequential information captures long-term interests, while the sequential information reveals momentary interests, such as a sudden focus on a specific category of products, which can enhance the non-sequential context with immediate preference. Besides, due to the computational challenges of performing interaction learning among numerous non-sequence features and lengthy sequences, aggressive feature aggregation, e.g., sequence summation [85], pooling [53], and concatenation [84], is often performed in the early stages, inevitably leading to excessive information loss. 

In light of the above limitations, we propose a novel heterogeneous interaction learning module named InterFormer, whose ideas are two-fold. To avoid insufficient inter-mode interaction, we enable bidirectional information flows between different modes, such that non-sequence and sequence learning are performed in an interleaving style. Specifically, to learn context-aware sequence 

--- end of page.page_number=1 ---

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

Zhichen Zeng et al. 

embeddings, non-sequence summarization guides sequence learning via Personalized FeedForward Network (PFFN) and Multihead Attention (MHA) [43]. To learn behavior-aware non-sequence embeddings, sequence summarization instructs non-sequence learning via an interaction module. To mitigate aggressive information aggregation, we adopt MHA for effective information selection such that the one-to-one mappings between input and output tokens are retained. Note that our framework is compatible with various interaction learning models like DCNv2 [47], DHEN [79], etc. 

The main contributions of this paper are summarized as follows: 

- **Challenges.** We identify two key bottlenecks of heterogeneous interaction learning, namely insufficient inter-mode interaction and aggressive information aggregation. 

- **Model Design.** A novel heterogeneous interaction learning framework named InterFormer is proposed for effective feature interaction and selective information aggregation. To our best knowledge, we are the first to address the mutual benefits in heterogeneous interaction learning. 

- **Experiments and Analysis.** Extensive experiments suggest that InterFormer achieves up to 0.14% AUC improvement on benchmark datasets and 0.15% Normalized Entropy (NE) gain on industrial dataset. In addition, the internal deployment at Meta suggests that InterFormer exhibits promising scaling results, achieving 0.15% performance gain and 24% QPS gain compared to SOTA CTR models, and yielding sizable online impact. 

The rest of the paper is organized as follows. Section 2 briefly reviews the recent works on interaction learning. Section 3 summarizes the preliminaries, and section 4 introduces our proposed InterFormer. Extensive experiments and analyses are carried out in Section 5. We conclude our paper in Section 6. 

## **2 Related Works** 

In the era of big data and AI [2, 23–25, 55–65, 70–76], recommender systems have drawn significant attention, exerting profound influence on company revenue and user experience [14, 15, 17–19, 44– 48, 67]. In this section, we review the related works on CTR prediction, including non-sequential and sequential methods. 

## **2.1 Non-Sequential Methods** 

The vast majority of non-sequential models is built upon the idea of Factorization Machine (FM) [21, 35, 40], which models the useritem interaction by linearly combining their low-dimensional embeddings [80]. [35] is the very first FM model to capture pairwise interactions. To model high-order interactions, different methods combine FMs with deep neural networks, where FMs learn low-order interaction via pairwise operation and neural networks learn high-order interactions via deep architectures. For example, MLP [21, 40, 47, 66, 83] captures high-order interactions via dense connections between features, and Attention mechanism [37, 52, 54] learns more complex embeddings through linear combination. These deep learning-based approaches enable end-to-end training without hand-craft feature designs, and are capable of handling heterogeneous information like text, image and video [80]. Besides, recent works address the scaling law in recommendation, 

where DHEN [79] ensembles multiple interaction modules and Wukong [78] stacks FMs to learn a hierarchy of interactions. Promising as they are, non-sequential models fail to capture the sequential dependencies in user behaviors, resulting in suboptimal solutions. 

## **2.2 Sequential Methods** 

With the recent emergence of sequential information, e.g., user interaction history, in recommender systems, extensive efforts have been made to capture the evolving user interest. A key challenge behind sequential methods is to combine the sequential information with non-sequential information in a mutually beneficial manner. Markov models [10, 36, 68] consider sequential data as a stochastic process over discrete random variables, but the oversimplified Markovian property limits the model capability in capturing long-term sequential dependencies [33]. To model the long-term dependencies, RNN and Attention mechanism are employed as the backbone module for many sequential methods. For example, various attentionbased networks are designed [32, 84], and Transformer [7, 26, 43] is adopted for sequential modeling [5, 39]. Besides, to model multifaceted user interests, [9, 53] propose to capture multiple user interests from multi-behavior sequences. More recently, TransAct [51] adopt a hybrid ranking model to combine real-time user actions for immediate preference and batch user representations for long-term interests. LiRank [3] improves CTR prediction at LinkedIn by ensembling multiple interaction modules, accelerated by quantization and vocabulary compression. CARL [6] achieves fast inference on large-scale recommendation in Kuaishou by utilizing cached results, monitored by a reinforcement learning-based framework. While most of the existing sequential methods leverage non-sequential information for personalized sequence modeling, sequential information is rarely explored for non-sequence learning. We believe such unidirectional design limits the expressiveness of the learned embeddings, and a bidirectional information flow between different modes is the key towards better heterogeneous interaction learning. 

## **3 Preliminaries** 

Table 1 summarizes the main symbols and notations used throughout the paper. We use bold uppercase letters for matrices (e.g., X), bold lowercase letters for vectors (e.g., x), and lowercase letters for scalars (e.g., _𝑛_ ). The element at the _𝑖_ -th row and _𝑗_ -th column of a matrix X is denoted as X( _𝑖, 𝑗_ ). The transpose of X is denoted by the superscript T (e.g., X[T] ). We use superscript _𝑢_ to denote users, and subscripts _𝑖_ and _𝑡_ to denote item and timestamp, respectively (e.g., _𝑦𝑖[𝑢] 𝑡_[). We use][ x][(] _𝑗[𝑙]_[)] to denote the _𝑗_ -th non-sequence feature of the _𝑙_ -th layer, and s _𝑡_[(] _[𝑙]_[)] to denote the sequence feature of the _𝑙_ -th layer at timestamp _𝑡_ . We consider the scenario with _𝑚_ dense features, _𝑛_ sparse features, and _𝑘_ sequence features of length _𝑇_ . We use _𝑑_ to denote the embedding dimension of the CTR model. 

## **3.1 Click-Through Rate (CTR) Prediction** 

CTR prediction estimates the probability of a user clicking on an item given heterogeneous information such as static context and behavior sequences. Formally, given a user set U and an item set I, the interaction sequence of a user _𝑢_ ∈U is defined as _𝑆[𝑢]_ = [ _𝑖[𝑢]_ 1 _[,𝑖][𝑢]_ 2 _[, . . . ,𝑖] 𝑇[𝑢]_[]][, where] _[ 𝑖] 𝑡[𝑢]_[∈I][is the item interacted at time step] _[ 𝑡]_[by] user _𝑢_ . We aim to estimate the probability of a user clicking on a new 

--- end of page.page_number=2 ---

InterFormer: Effective Heterogeneous Interaction Learning for Click-Through Rate Prediction 

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

**Table 1: Symbols and notations.** 

|Symbol|Defnition|
|---|---|
|U_,_I|user set and item set|
|x(_𝑙_)<br>_𝑗_<br>s(_𝑙_)<br>_𝑡_|_𝑗_-th non-sequence feature of layer_𝑙_<br>sequence feature of layer_𝑙_at time step_𝑡_|
|_𝑚,𝑛,𝑘_|number of dense, sparse and sequence features|
|_𝑇,𝑑_|sequence length and embedding dimension|
|⊙|Hadamard product|
|⟨·_,_·⟩|inner product|
|[·∥·]|horizontal concatenation of vectors|



item _𝑖𝑇[𝑢]_ +1[, denoted as] _[𝑦] 𝑖[𝑢] 𝑇_ +1[, given the historical interaction sequence] _𝑆[𝑢]_ . Formally, we seek to learn a function _𝑓_ : U × I × S →[0 _,_ 1], where S is the set of all possible sequences, such that: 

**==> picture [200 x 11] intentionally omitted <==**

To optimize the model, the cross-entropy loss, which measures the difference between predicted and groundtruth click probabilities, is commonly employed as the objective function. Since the formulation in Eq. (1) incorporates temporal dynamics in user behaviors, it potentially leads to better CTR predictions than non-sequential methods that ignore the sequential nature of user interactions. 

## **3.2 Feature Interaction** 

Interaction learning, which aims to capture the complex relationships between different features, is the key towards the success of CTR prediction. We briefly introduce three prominent feature interaction modules: inner product, DCNv2 [47] and DHEN [79]. **Inner Product-based Interaction.** Given input feature vector x ∈ R _[𝑑]_ , the inner product-based interaction, exemplified by Factorization Machines (FM) [35], learns a latent vector v _𝑗_ ∈ R _[𝑟]_ for each feature _𝑗_ , whose inner product ⟨v _𝑗,_ v _𝑘_ ⟩ describes the interaction strength between features x( _𝑗_ ) and x( _𝑘_ ). Hence, the second-order feature interactions can be modeled as: 

**==> picture [198 x 28] intentionally omitted <==**

**Deep & Cross Network (DCNv2) [47].** The DCNv2 model combines a cross network for explicit feature interactions with a deep neural network for implicit feature interactions. Given input feature vector x[(][0][)] ∈ R _[𝑑]_ , the _𝑙_ -th layer of the cross network models the second order interaction as follows: 

**==> picture [142 x 17] intentionally omitted <==**

DCNv2 further combines the stacked cross layers for explicit interactions with a deep layer for implicit interactions, enabling an output enriched with comprehensive information. 

**Deep Hierarchical Ensemble Network (DHEN) [79].** DHEN learns a hierarchy of interactions based on a layered structure where each layer is an ensemble of multiple heterogeneous interaction modules. Given the concatenation of _𝑚_ input features X[(] _[𝑙]_[)] ∈ R _[𝑑]_[×] _[𝑚]_ , the output of the _𝑙_ -th DHEN layer is computed as: 

**==> picture [244 x 17] intentionally omitted <==**

where Norm(·) is a normalization function, Interaction _𝑖_ represents different interaction modules that are further assembled by Ensemble _[𝑘] 𝑖_ =1[(·)] such as summation and concatenation, and ShortCut(·) is an MLP serving as the residual connection for deep layer stacking. 

## **3.3 Attention Mechanism** 

Attention mechanisms [1] have become an integral part of sequence modeling, serving as the core component behind various model designs [7, 43]. We briefly review attention mechanisms, including Multi-Head Attention and Pooling by Multihead Attention (PMA). **Multi-Head Attention (MHA) [43]** allows sequence modeling without regard to distance between tokens [43]. Given an input sequence S = [s1 _, . . . ,_ s _𝑇_ ], where s _𝑡_ ∈ R _[𝑑]_ is the embedding vector at timestamp _𝑡_ , the self-attention operation is defined as: 

**==> picture [192 x 18] intentionally omitted <==**

where Q _,_ K _,_ V ∈ R _[𝑛]_[×] _[𝑑][𝑘]_ are query, key and value representations computed by linear projections Q = S[T] W _[𝑄] ,_ K = S[T] W _[𝐾] ,_ V = S[T] W _[𝑉]_ . 

To enable joint attention to information from different embedding subspaces, MHA aggregates _ℎ_ parallel attention as follows: 

**==> picture [199 x 11] intentionally omitted <==**

where heads are computed by self-attention **head** _𝑖_ = Attn(QW _[𝑄] 𝑖[,]_ KW _𝑖[𝐾][,]_[ VW] _[𝑉] 𝑖_[)][ and aggregated via an output projector][ W] _[𝑂]_[∈][R] _[ℎ𝑑][𝑘]_[×] _[𝑑]_[.] **Pooling by Multi-Head Attention (PMA) [17].** Rather than obtaining query, key and values from the same input sequence S, PMA utilizes a _learnable_ query QPMA ∈ R _[𝑘]_[×] _[𝑑][𝑘]_ to summarize the sequence from _𝑘_ different aspects, which can be defined as follows 

**==> picture [188 x 9] intentionally omitted <==**

Intuitively, each column in QPMA is a seed vector summarizing S as a _𝑑_ -dimensional vector, and the output of PMA is the concatenation of _𝑘_ summarization depicting sequence from different aspects. 

## **4 Methodology** 

In this section, we present our proposed InterFormer. We first introduce the preprocessing module in Section 4.1, followed by three major modules, including Interaction Arch, Sequence Arch and Cross Arch. To learn behavior-aware non-sequence embeddings, the Interaction Arch models feature interactions (Section 4.2). To learn context-aware sequence embeddings, the Sequence Arch is proposed to optimize sequence (Section 4.3). The Cross Arch connects Interaction and Sequence Arches, enabling effective information summarization and exchange between different modes (Section 4.4). An overview of InterFormer is shown in Figure 1. 

## **4.1 Feature Preprocessing** 

**Non-Sequence Feature Preproessing.** Two types of non-sequence features are considered, including dense features like user age and item price, and sparse features like user id and item category. To unify the heterogeneity in non-sequence features, different features are transformed into embeddings of the same dimensionality. 

Specifically, raw dense features _𝑥_ dense[(][0][)] _𝑖_[are][first][concatenated] T to form a dense vector xdense[(][0][)][=] � _𝑥_ dense[(][0][)] 1 _[, . . . ,𝑥]_ dense[(][0][)] _𝑚_ � , which is further transformed into a _𝑑_ -dimensional dense embedding vector 

--- end of page.page_number=3 ---

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

Zhichen Zeng et al. 

**==> picture [506 x 254] intentionally omitted <==**

**Figure 1: An overview of the InterFormer model architecture. Each block consists of three parts, including (1) Interaction Arch (orange) to learn behavior-aware non-sequence embeddings given sequence queries; (2) Sequence Arch (blue) to learn context-aware sequence embeddings given non-sequence queries; (3) Cross Arch (green) to exchange information between Interaction and Sequence Arch. Note that the dashed green line for CLS token appending only happens at the first layer.** 

via linear transformation, i.e., xdense[(][1][)][=][ W][dense][x] dense[(][0][)][. Similarly, each] raw sparse feature is first encoded as an one-hot vector xsparse[(][0][)] _𝑖_[∈] R _[𝑛][𝑣𝑖]_ , where _𝑛𝑣𝑖_ is the vocabulary size of the _𝑖_ -th sparse feature, and further transformed into a _𝑑_ -dimensional embedding vector by xsparse[(][1][)][=][ W] sparse[x] sparse[(][0][)][.] 

By concatenating the dense and sparse embedding vectors, the input non-sequence embedding matrix can be obtained as follows 

**==> picture [190 x 18] intentionally omitted <==**

**Sequence Feature Preprocessing.** Similar to the non-sequence feature preprocessing, an embedding layer is employed such that each interacted item in the sequence is mapped to a _𝑑_ -dimensional vector s _𝑡_ , and the behavior sequences is represented as the concatenation of item embeddings, i.e., S[(][0][)] = �s1[(][0][)][∥] _[. . .]_[ ∥][s] _𝑇_[(][0][)] � ∈ R _[𝑑]_[×] _[𝑇]_ . 

Real-world scenarios often encounter multiple sequences from different user actions (e.g., click and conversion)or various platforms. Moreover, due to the uncertainty of user behaviors, these sequences often contain noisy and irrelevant user-item interactions. To address this, a MaskNet [50] is employed to unify multiple sequences and filter out the internal noises via self-masking. 

Specifically, given _𝑘_ sequences S1 _,_ · · · _,_ S _𝑘_ , they are first concateT nated along the embedding dimension, i.e., �S1[(][0][)][T] ∥· · · ∥S _𝑘_[(][0][)][T] � ∈ R _[𝑘𝑑]_[×] _[𝑇]_ , and further processed by the MaskNet operation as follows 

MaskNet(S) = MLPlce (S ⊙ MLPmask (S)) _,_ (6) 

where MLPmask : R _[𝑘𝑑]_[×] _[𝑇]_ → R _[𝑘𝑑]_[×] _[𝑇]_ computes self-masking to select relevant information from input sequences, and MLPlce : R _[𝑘𝑑]_[×] _[𝑇]_ → 

R _[𝑑]_[×] _[𝑇]_ linearly combines multiple sequences into one, matching the dimensionalities of non-sequence and sequence features. 

## **4.2 Interaction Arch: Towards Behavior-Aware Interaction Learning** 

Non-sequence features, such as user profile and ad content, provide substantial information in understanding user preference over a specific item. Modeling the interaction among non-sequence features is the key towards the success of CTR prediction [35, 47]. While non-sequence features reflect static user interests [21, 79], the behavior sequence provides complementary information depicting user interests from a dynamic view [84]. For instance, while user profile exhibits a general interest in electronics, the recent browsing history on smartphones offers more specific and timely information on current needs. Therefore, it is crucial to learn behavior-aware non-sequence interactions to adapt to the evolving environment. 

To learn behavior-aware non-sequence interaction, we model the interactions among non-sequence features, as well as sequence summarization, by an interaction module. Formally, given the nonsequence input X[(] _[𝑙]_[)] and sequence summarization Ssum[(] _[𝑙]_[)][at the] _[ 𝑙]_[-th] layer, the output of _𝑙_ -th Interaction Arch is defined as: 

**==> picture [209 x 18] intentionally omitted <==**

where Interaction[(] _[𝑙]_[)] (·) is the interaction module. Note that we do not adhere to a specific interaction module, but rather, various backbone models, such as inner product, DCNv2 [47] and DHEN [79], 

--- end of page.page_number=4 ---

InterFormer: Effective Heterogeneous Interaction Learning for Click-Through Rate Prediction 

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

can be adopted. Additionally, an MLP is used to transform the output X[(] _[𝑙]_[+][1][)] to match the shape of the input X[(] _[𝑙]_[)] enabling selective information aggregation and facilitating easy layer stacking. 

By performing interaction learning on the concatenation of X[(] _[𝑙]_[)] and Ssum[(] _[𝑙]_[)][, Eq.][ (7)][ incorporates non-sequence and sequence features.] The interactions among non-sequence features capture explicit user interests by computing the relevance between user profile and target item content, while the interactions between non-sequence and sequence capture implicit user interests by computing the relevance between target item and user’s current need within the interaction sequence. Additionally, by computing the interactions among sequence features, the most representative information is promoted with high interaction scores, while inactive items with low scores are filtered out. By stacking multiple layers, the Interaction Arch captures rich behavior-aware interactions at different orders. 

## **4.3 Sequence Arch: Towards Context-Aware Sequence Modeling** 

In addition to the explicit static user preference in non-sequence features, the implicit dynamic user interests behind behavior sequences provide complementary information [39, 84]. However, given that behavior sequences are highly random and noisy, solely relying on sequential information is ineffective. It is important to incorporate non-sequential context into sequence modeling. For example, a user may randomly browse items on shopping platforms, but given the static information that the user is an electronic fan, electronic items, e.g., smartphones and laptops, in the browsing history provide key information demanding extra attention. 

To learn context-aware sequence embeddings, a Sequence Arch is designed based on two key ideas: Personalized FFN (PFFN) and Multi-Head Attention (MHA). To enable interactions between nonsequential and sequential information, PFFN is employed to transform sequence embeddings given non-sequence summarization as query. Given non-sequence summarization Xsum[(] _[𝑙]_[)][and sequence] embedding S[(] _[𝑙]_[)] at the _𝑙_ -th layer, the PFFN operation is defined as: 

**==> picture [183 x 18] intentionally omitted <==**

where _𝑓_ Xsum[(] _[𝑙]_[)] is an MLP that aims to learn the linear projection � � on sequence based on non-sequence summarization. 

Besides, to model the relationship among events in a sequence, MHA is applied to enable the model to attend to different parts of the sequence, capturing long-range dependencies and contextual information. To incorporate non-sequential context, before feeding into the first InterFormer layer, the non-sequence summarization Xsum[(][1][)][is prepended to the sequence as the CLS token,] i.e., S[(][1][)] = Xsum[(][1][)][∥][S][(][1][)][�] , hence the following MHA on the CLS to� ken can aggregate sequential information using non-sequential information as the query [7, 43]. This is similar to the early fusion idea described in Transact [51] but we primarily consider ’append’ instead of ’concat’ as the fusion method. Additionally, rotary position embeddings [38] are applied on tokens so that the positional information in sequences can be effectively leveraged. In general, the Sequence Arch can be written as follow: 

**==> picture [190 x 17] intentionally omitted <==**

As the output S[(] _[𝑙]_[+][1][)] is of the same shape as the input S[(] _[𝑙]_[)] , aggressive aggregation can be avoided and layers can be easily stacked. 

Through layer stacking, for one thing, the sequence embeddings is aware of non-sequence interactions at different orders via PFFN; for another, MHA at different layers focuses on different parts of the sequence, capturing multi-scale sequential information. Therefore, the model can learn a rich context-aware encoding of the sequential data capturing both local and global patterns within the sequence. 

## **4.4 Cross Arch: Towards Effective Information Selection and Summarization** 

Though selective information aggregation is achieved in both the Interaction and Sequence Arch, as the dimensionalities of input and output features are retained till the final layer, it is infeasible to directly exchange such information due to (1) _ineffectiveness_ given the noisy information and (2) _inefficiency_ given the highdimensionality. To solve this dilemma, we propose a cross Arch to select and summarize information before exchanging information. 

To start with, given the large scale of non-sequence embeddings, it is important to selectively summarize them to guide sequence learning. To this end, we highlight the most useful information through a personalized gated selection mechanism as follows: 

**==> picture [191 x 26] intentionally omitted <==**

where MLP: R _[𝑑]_[×] _[𝑛]_ → R _[𝑑]_[×] _[𝑛]_[sum] with _𝑛_ sum ≪ _𝑛_ , and _𝜎_ is the activation function, e.g., sigmoid, tanh or even identity functions. Self-gating [4] provides sparse masking on the embeddings such that relevant information is retained while irrelevant noises are filtered out, providing high-quality context for sequence learning. 

For sequential information, three types of summarization are neatly designed, including CLS tokens, PMA tokens and recent interacted tokens. The CLS tokens SCLS learned by MHA are selected as context-aware sequence summarization. However, the quality of CLS tokens largely depend on the learned non-sequential context. To compensate such heavy reliance and enable more flexibility, the PMA tokens SPMA [17], which are essentially sequence summarization based on learnable queries, are employed. Besides, the _𝐾_ most recent interacted tokens (Srecent) have been proven to be effective in capturing the user’s recent interests [3, 51]. The combination of the above information is further gated by a self-gating layer, serving as the behavior summarization for non-sequence interaction: 

**==> picture [190 x 17] intentionally omitted <==**

In general, the benefits of the cross Arch are two-fold. On the one hand, by separating information summarization from Interaction and Sequence Arch, information can be retained in both arches, avoiding aggressive information aggregation. On the other hand, effective information exchange can be achieved as high-dimensional non-sequence/sequence features are selected and summarized into low-dimensional embeddings. Therefore, the Cross Arch plays a pivotal role in enabling the model to capture complex interactions between non-sequence behaviors and sequential patterns, leading to more comprehensive representations of the input data. 

--- end of page.page_number=5 ---

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

Zhichen Zeng et al. 

## **5 Experiment** 

In this section, we carry out extensive experiments to evaluate the proposed InterFormer. We first introduce the experiment setup in Section 5.1. Afterwards, we evaluate InterFormer on public benchmark datasets are carried out in Section 5.2. The proposed InterFormer is deployed at Meta, and the post-launch results on internal industrial-scale dataset are provided in Section 5.3. 

## **5.1 Experiment Setup** 

**Datasets.** We adopt three benchmark datasets, including AmazonElectronics [11], TaobaoAd [42], KuaiVideo [20], and a large-scale internal dataset for evaluation. Dataset statistics are summarized in Table 2 with more details in Appendix B.1. 

**Table 2: Dataset Summary.** 

|Dataset|#Samples|#Feat. (Seq/Non-Seq)|Seq Length|
|---|---|---|---|
|Amazon|3.0M|6 (2/4)|100|
|TaobaoAd|25.0M|22 (3/19)|50|
|KuaiVideo|13.7M|9 (4/5)|100|



**Baseline Methods.** We compare the proposed InterFormer with 11 state-of-the-art models, including (1) non-sequential methods: FM [35], xDeepFM [21], AutoInt+ [37], DCNv2 [47], FmFM [40], DOT product, DHEN [79], Wukong [78], and (2) sequential methods: DIN [85], DIEN [84], BST [5], DMIN [53], DMR [32], TransAct [51]. We adopt DHEN as the Interaction Arch in the experiments. Detailed model configurations are provided in Appendix B.2. **Metrics.** We adopt four widely-used metrics to evaluate the models from different aspects, including: 

- AUC provides an aggregated measure of model capacity in correctly classifying positive and negative samples across all thresholds. Higher the better. 

- gAUC provides personalized AUC evaluation, where users are weighted by their click account. Higher the better. 

- LogLoss (cross-entropy loss) measures the distance between the prediction _𝑦_ ˆ and the label _𝑦_ , and is computed as _𝐿_ ( _𝑦, 𝑦_ ˆ) = −( _𝑦_ log ( _𝑦_ ˆ) + (1− _𝑦_ ) log (1− _𝑦_ ˆ)). Lower the better. 

- NE (normalized entropy) [12], is the LogLoss normalized by the entropy of the average empirical CTR of the training set. NE provides a data-insensitive evaluation on model performance as the normalization alleviates the effect of background CTR on model evaluation. Lower the better. 

## **5.2 Evaluation on Benchmark Datasets** 

_5.2.1 Results._ The experiment results are shown in Table 3. We first observe that sequential methods consistently outperforms nonsequential methods on all datasets. For non-sequential methods, sequence information is naively aggregated in early stages and further processed together with non-sequence information. While in sequential methods, neatly designed sequence processing modules, e.g., RNN [39, 84] and attention mechanism [5, 32, 52, 85], are employed, so that sequential information can be processed in aware of non-sequence context. The universal outperformance of sequential methods validates that different data modes should be processed differently. Besides, results show that aggressive sequence summarization in the early stages, without considering non-sequence context, will impair model performance. 

Comparing InterFormer with other sequential methods, InterFormer achieves state-of-the-art performance. Specifically, InterFormer outperforms the best competitor by up to 0.9% in gAUC, 0.14% in AUC and 0.54% in LogLoss. These results demonstrate InterFormer’s effectiveness on diverse datasets and generalization across different recommendation tasks. 

_5.2.2 Analysis of the Model._ First ( _Interleaving Learning Style_ ), we analyze how the interleaving learning style benefits heterogeneous interaction learning. To validate the universality of InterFormer, we consider three backbone Interaction Arch, including dot product (DOT), DCNv2, and DHEN, and five different scenarios, including 

- sole where only Interaction Arch is adopted, while sequence information is naively aggregated in early stage. 

- sep where inter-mode interaction is disabled and Sequence and Interaction Arch are learnt separately. 

- s2n where only sequence-to-non-sequence information flow is enabled, while the reverse direction is disabled. 

- n2s where only non-sequence-to-sequence information flow is enabled, while the reverse direction is disabled. 

- int where the bidirectional information flows are activated. 

As shown in Figure 2, int consistently outperforms other scenarios regardless of the backbone Interaction Arch, with an up to 1.46% outperformance in AUC, validating the universal benefits brought by our proposed interleaving learning style. We also observe an ascending order in model performance when more information is exchanged between different data modes, i.e., sole<sep<n2s≈s2n<int. This validates our claim that the insufficient inter-mode interaction is a key bottleneck of heterogeneous interaction learning, and bidirectional information flow enables different data modes to be learnt in a mutually beneficial manner. Specifically, when equipped with an additional Sequence Arch (sep), the model performance consistently outperforms sole w/o sequence modeling. This not only shows the necessity of employing different arch for different data modes, but also implies the possible performance degradation when heterogeneous data is integrated naively. Furthermore, given that the bidirectional information flow (int) consistently outperforms the unidirectional setting (n2s and s2n), we attribute the outperformance of InterFormer on other state-of-the-art sequential methods [5, 53, 84] to the bidirectional information flow. 

Second ( _Selective Information Aggregation_ ), we evaluate the effect of selective information aggregation by comparing with three aggressive aggregation variants, where sequence information is first compressed by (1) average pooling, (2) MLP, and (3) MHA, and further combined with non-sequence features by the interaction module DHEN. The experimental results are shown in Figure 3. As the results suggest, selective aggregation (InterFormer) consistently achieves the best performance compared with other aggressive variants. In general, we can regard MLP as a more selective version of average pooling as MLP gradually compresses the sequence information, and similarly, MHA process sequence less aggressive than MLP. Therefore, we may conclude that with more selective aggregation, the CTR prediction quality improves. 

Third ( _Sequence Modeling_ ), we visualize the learned attention map in Figure 4 to understand sequence modeling. We observe that the attention map exhibits a cluster structure, i.e., surrounding 

--- end of page.page_number=6 ---

InterFormer: Effective Heterogeneous Interaction Learning for Click-Through Rate Prediction 

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

**Table 3: Experiments on benchmark datasets. Methods with high gAUC and AUC, and low LogLoss and #Params are preferred.** 

|**Dataset**<br>**Metric**|**gAUC**|**AmazonElectronics**<br>**AUC**<br>**LogLoss**<br>**#Params**|**AmazonElectronics**<br>**AUC**<br>**LogLoss**<br>**#Params**|**gAUC**|**TaobaoAds**<br>**AUC**<br>**LogLoss**<br>**#Params**|**TaobaoAds**<br>**AUC**<br>**LogLoss**<br>**#Params**|**gAUC**|**KuaiVideo**<br>**AUC**<br>**LogLoss**<br>**#Params**|**KuaiVideo**<br>**AUC**<br>**LogLoss**<br>**#Params**|
|---|---|---|---|---|---|---|---|---|---|
|FM<br>xDeepFM<br>AutoInt+<br>DCNv2<br>FmFM<br>DOT<br>DHEN<br>Wukong|0.8494<br>0.8763<br>0.8786<br>0.8783<br>0.8521<br>0.8697<br>0.8759<br>0.8747|0.8485<br>0.8791<br>0.8804<br>0.8807<br>0.8537<br>0.8703<br>0.8790<br>0.8765|0.5060<br>4.23M<br>0.4394<br>5.46M<br>0.4441<br>5.87M<br>0.4447<br>5.23M<br>0.4796<br>4.21M<br>0.4485<br>4.23M<br>0.4398<br>4.99M<br>0.4455<br>4.28M|0.5628<br>0.5675<br>0.5701<br>0.5704<br>0.5698<br>0.5701<br>0.5708<br>0.5693|0.6231<br>0.6378<br>0.6467<br>0.6472<br>0.6330<br>0.6482<br>0.6509<br>0.6478|0.1973<br>43.08M<br>0.1960<br>53.79M<br>0.1941<br>42.05M<br>0.1933<br>43.71M<br>0.1963<br>43.06M<br>0.1941<br>41.54M<br>0.1929<br>43.89M<br>0.1932<br>41.72M|0.6567<br>0.6621<br>0.6619<br>0.6627<br>0.6552<br>0.6605<br>0.6589<br>0.6587|0.7389<br>0.7423<br>0.7420<br>0.7426<br>0.7389<br>0.7435<br>0.7424<br>0.7423|0.4445<br>52.76M<br>0.4382<br>43.56M<br>0.4369<br>43.95M<br>0.4378<br>42.48M<br>0.4429<br>51.97M<br>0.4361<br>41.29M<br>0.4365<br>42.06M<br>0.4372<br>41.37M|
|DIN<br>DIEN<br>BST<br>DMIN<br>DMR<br>TransAct|0.8817<br>0.8825<br>0.8823<br>0.8831<br>0.8827<br>0.8835|0.8848<br>0.8856<br>0.8847<br>0.8852<br>0.8848<br>0.8851|0.4324<br>5.40M<br>0.4276<br>5.37M<br>0.4305<br>5.30M<br>0.4298<br>5.94M<br>0.4309<br>6.47M<br>0.4285<br>7.56M|0.5719<br>0.5721<br>0.5698<br>0.5723<br>0.5711<br>0.5715|0.6507<br>0.6519<br>0.6489<br>0.6498<br>0.6504<br>0.6498|0.1931<br>42.26M<br>0.1929<br>42.38M<br>0.1935<br>42.05M<br>0.1933<br>42.17M<br>0.1932<br>45.82M<br>0.1933<br>44.39M|0.6621<br>**0.6651**<br>0.6617<br>0.6623<br>0.6642<br>0.6632|0.7437<br>0.7451<br>0.7446<br>0.7449<br>0.7449<br>0.7448|0.4353<br>43.03M<br>0.4343<br>43.43M<br>0.4352<br>42.83M<br>0.4356<br>41.61M<br>0.4355<br>44.15M<br>0.4352<br>42.97M|
|InterFormer|**0.8843**|**0.8865**|**0.4253**<br>7.18M|**0.5728**|**0.6528**|**0.1926**<br>44.73M|0.6637|**0.7453**|**0.4340**<br>43.61M|
||**(a) DOT**|||**(b)**|**DCNv2**|||**(c) DHEN**||



**Figure 2: Study on the interleaving learning style. We consider different non-sequence backbones (DOT, DCNv2, DHEN) and different scenarios (sole, sep, n2s, s2n, int). With more information exchanged between different data modes, we observe an ascending order in performance: sole<sep<n2s** ≈ **s2n<int, validating the necessity of the interleaving learning style (int).** 

**==> picture [242 x 102] intentionally omitted <==**

**Figure 3: Study on information aggregation. We compare the performance with early summarization via average pooling, MLP, and MHA, and InterFormer’s selective aggregation.** 

tokens are likely to interact, which can be regarded as a weighted pooling within selected surrounding tokens. Such selective pooling process alleviates random noises in the behavior history to extract better temporal user interests. Besides, MHAs at different layers focus on different tokens at different scales. For example, the attention map is quite uniform in the first layer, indicating pooling in a broad scale for long-term interests. In contrast, the third layer exhibits stronger interactions within smaller clusters, resulting in fine-grained aggregation for short-term interests. Furthermore, the 

**==> picture [242 x 87] intentionally omitted <==**

**Figure 4: Attention map on TaobaoAds. The first 4 tokens are CLS tokens, followed by the behavior sequence of length 50.** 

second layer focuses on specific tokens, e.g., recent tokens (tokens in right columns) and the 24-th token, for item-specific information. 

_5.2.3 Ablation Study._ To better understand how different model designs contribute to the final performance, we ablate different exchanged information, including PMA tokens and recent interacted tokens, as well as different modules like the gating module, PFFN and MHA. As the results shown in Figure 5, all the exchanged information and modules contribute to the model performance. Specifically, PMA tokens provide effective sequence summarization given non-sequence context and are of great importance, ablating which decreases AUC by up to 0.004. The gating modules help selective summarize information from different data modes contribute 

--- end of page.page_number=7 ---

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

Zhichen Zeng et al. 

**==> picture [242 x 102] intentionally omitted <==**

**Figure 5: Ablation study on InterFormer, where ’-’ indicates ablating different information or modules.** 

up to 0.003 AUC improvement. The sequence modeling modules (PFFN and MHA) also improves the performance to some extent. 

## **5.3 Evaluation on Industrial Datasets** 

To evaluate InterFormer’s performance at industrial-scale data, we carry out experiments on a large-scale internal dataset from Meta, containing 70B samples in total, hundreds of non-sequence features and 10 sequences of length 200 to 1,000. 

_5.3.1 Results._ In general, a 3-layer InterFormer achieves a 0.15% NE gain compared to the internal SOTA model with similar FLOPs and 24% Queries Per Second (QPS) gain. Together with feature scaling, the improvement on NE can be further enlarged with a 10% of Model FLOPs Utilization (MFU) on 512 GPUs attained. InterFormer shows great generalizability on a wide range of models showing promising ROI. 

Besides ( _Sequence Feature Scaling_ ), we evaluate how the performance of InterFormer changes when the sequence feature scale increases in internal dataset. In addition to six sequences of length 100, we include two additional long sequences of length 1000, and we observe a 0.14% improvement in NE. As shown in Figure 6a, InterFormer exhibits better scalability compared to the strong internal baseline (Internal) that leverages cross-attention to capture sequence and non-sequence information, as NE curve of InterFormer continues to decrease when more training samples are involved, outperforming Internal by 0.06% in NE. Besides, we also tried to merge six sequences to generate one long sequence of length 600, and we observe promising efficiency improvements in QPS (+20%) and MFU (+17%) with a 0.02% NE tradeoff. From the modeling perspective, the results validate that InterFormer is able to enlarge the NE gain brought by the sequence feature scaling. 

In addition ( _Model Scaling_ ), we evaluate how InterFormer performs when the model scale increases. As Figure 6b shows, scaling InterFormer from 1 to 4 layers achieves consistent NE gains, exhibiting good scaling properties. Specifically, compared to a single layer InterFormer, a two-layer InterFormer achieves a significant 0.13% NE gain, with an additional 0.05% and 0.04% NE gain achieved by stacking 3 and 4 layers, respectively. 

**==> picture [116 x 88] intentionally omitted <==**

**==> picture [116 x 88] intentionally omitted <==**

**==> picture [182 x 9] intentionally omitted <==**

**----- Start of picture text -----**<br>
(a) Feature scaling (b) Model scaling<br>**----- End of picture text -----**<br>


**Figure 6: Scalability results on (a) feature scaling and (b) model scaling. InterFormer achieves better scaling curve than Internal, and promising layer-stacking performance.** 

For _communication overhead reduction_ , the Interaction Arch DHEN with heavy parameters and relatively light computation tends to be FSDP [82] communication-bound in distributed training, while the Sequence Arch Transformer with much higher computation (FLOPs) to parameter ratio is normally computation-bound. To alleviate such inefficiency, our parallel design of Interaction and Sequence Arch allows the exposed communication from DHEN modules to overlap with sequence computation effectively, resulting in a 20% QPS improvement compared to the performing two modules sequentially. 

For _computation efficiency_ , we perform a series of optimizations, including 1) reallocating FLOPs from small, low-return modules to larger, high ROI modules and 2) combining smaller kernels to better utilize GPU resources. These optimizations improve MFU for interaction modules from 11% to 16%, and DHEN from 38% to 45%, with a 19% MFU improvement for the overall InterFormer layer. 

_5.3.3 Online Impact._ Interformer has been deployed in key Ads models, including the largest ones through [31], showing superior ROI in scaling compared to other state-of-the-art architectures. Pilot launches in 2024 have yielded a 0.6% improvement in topline metrics. We expect great impact to be delivered in subsequent deployment. 

## **6 Conclusion** 

In this paper, we propose a novel building block for heterogeneous interaction learning in CTR prediction named InterFormer. The key idea is an interleaving learning style between different data modes to achieve effective inter-mode interaction, as well as selective information aggregation. In general, An Interaction Arch and a Sequence Arch are adopted to achieve behavior-aware interaction learning and context-aware sequence modeling, respectively. A Cross Arch is further proposed to for effective information selection and summarization. InterFormer achieves consistent outperformance on benchmark datasets, and 0.15% improvement on the NE of CTR prediction on internal large-scale dataset. Pilot launches in key Ads models have yielded a 0.6% improvement in topline metrics and we expect great impact to be delivered. 

_5.3.2 Model-System Co-Design._ Model architecture design plays a crucial role in training efficiency with its implication on GPU FLOPs utilization and inter-GPU communication. We highlight two optimizations based on InterFormer architecture that in total boost training efficiency by more than 30%, including _communication overhead reduction_ and _computation efficiency_ . 

--- end of page.page_number=8 ---

InterFormer: Effective Heterogeneous Interaction Learning for Click-Through Rate Prediction 

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

## **References** 

- [1] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. 2014. Neural machine translation by jointly learning to align and translate. _arXiv preprint arXiv:1409.0473_ (2014). 

- [2] Wenxuan Bao, Zhichen Zeng, Zhining Liu, Hanghang Tong, and Jingrui He. 2024. Matcha: Mitigating Graph Structure Shifts with Test-Time Adaptation. _arXiv preprint arXiv:2410.06976_ (2024). 

- [3] Fedor Borisyuk, Mingzhou Zhou, Qingquan Song, Siyu Zhu, Birjodh Tiwana, Ganesh Parameswaran, Siddharth Dangi, Lars Hertel, Qiang Xiao, Xiaochen Hou, et al. 2024. LiRank: Industrial Large Scale Ranking Models at LinkedIn. _arXiv preprint arXiv:2402.06859_ (2024). 

- [4] Yekun Chai, Shuo Jin, and Xinwen Hou. 2020. Highway transformer: Self-gating enhanced self-attentive networks. _arXiv preprint arXiv:2004.08178_ (2020). 

- [5] Qiwei Chen, Huan Zhao, Wei Li, Pipei Huang, and Wenwu Ou. 2019. Behavior sequence transformer for e-commerce recommendation in alibaba. In _Proceedings of the 1st international workshop on deep learning practice for high-dimensional sparse data_ . 1–4. 

- [6] Xiaoshuang Chen, Gengrui Zhang, Yao Wang, Yulin Wu, Shuo Su, Kaiqiao Zhan, and Ben Wang. 2024. Cache-Aware Reinforcement Learning in Large-Scale Recommender Systems. In _Companion Proceedings of the ACM on Web Conference 2024_ . 284–291. 

- [7] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. 2018. Bert: Pre-training of deep bidirectional transformers for language understanding. _arXiv preprint arXiv:1810.04805_ (2018). 

- [8] Ali Mamdouh Elkahky, Yang Song, and Xiaodong He. 2015. A multi-view deep learning approach for cross domain user modeling in recommendation systems. In _Proceedings of the 24th international conference on world wide web_ . 278–288. 

- [9] Yongqiang Han, Hao Wang, Kefan Wang, Likang Wu, Zhi Li, Wei Guo, Yong Liu, Defu Lian, and Enhong Chen. 2024. Efficient Noise-Decoupling for Multi-Behavior Sequential Recommendation. In _Proceedings of the ACM on Web Conference 2024_ . 3297–3306. 

- [10] Ruining He and Julian McAuley. 2016. Fusing similarity models with markov chains for sparse sequential recommendation. In _2016 IEEE 16th international conference on data mining (ICDM)_ . IEEE, 191–200. 

- [11] Ruining He and Julian McAuley. 2016. Ups and downs: Modeling the visual evolution of fashion trends with one-class collaborative filtering. In _proceedings of the 25th international conference on world wide web_ . 507–517. 

- [12] Xinran He, Junfeng Pan, Ou Jin, Tianbing Xu, Bo Liu, Tao Xu, Yanxin Shi, Antoine Atallah, Ralf Herbrich, Stuart Bowers, et al. 2014. Practical lessons from predicting clicks on ads at facebook. In _Proceedings of the eighth international workshop on data mining for online advertising_ . 1–9. 

- [13] Po-Sen Huang, Xiaodong He, Jianfeng Gao, Li Deng, Alex Acero, and Larry Heck. 2013. Learning deep structured semantic models for web search using clickthrough data. In _Proceedings of the 22nd ACM international conference on Information & Knowledge Management_ . 2333–2338. 

- [14] Baoyu Jing, Yuchen Yan, Kaize Ding, Chanyoung Park, Yada Zhu, Huan Liu, and Hanghang Tong. 2024. Sterling: Synergistic representation learning on bipartite graphs. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , Vol. 38. 12976–12984. 

- [15] Baoyu Jing, Yuchen Yan, Yada Zhu, and Hanghang Tong. 2022. Coin: Co-cluster infomax for bipartite graphs. _arXiv preprint arXiv:2206.00006_ (2022). 

- [16] Diederik P Kingma. 2014. Adam: A method for stochastic optimization. _arXiv preprint arXiv:1412.6980_ (2014). 

- [17] Juho Lee, Yoonho Lee, Jungtaek Kim, Adam Kosiorek, Seungjin Choi, and Yee Whye Teh. 2019. Set transformer: A framework for attention-based permutation-invariant neural networks. In _International conference on machine learning_ . PMLR, 3744–3753. 

- [18] Jinning Li, Ruipeng Han, Chenkai Sun, Dachun Sun, Ruijie Wang, Jingying Zeng, Yuchen Yan, Hanghang Tong, and Tarek Abdelzaher. 2024. Large language modelguided disentangled belief representation learning on polarized social graphs. In _2024 33rd International Conference on Computer Communications and Networks (ICCCN)_ . IEEE, 1–9. 

- [19] Jinning Li, Huajie Shao, Dachun Sun, Ruijie Wang, Yuchen Yan, Jinyang Li, Shengzhong Liu, Hanghang Tong, and Tarek Abdelzaher. 2022. Unsupervised belief representation learning with information-theoretic variational graph autoencoders. In _Proceedings of the 45th International ACM SIGIR Conference on Research and Development in Information Retrieval_ . 1728–1738. 

- [20] Yongqi Li, Meng Liu, Jianhua Yin, Chaoran Cui, Xin-Shun Xu, and Liqiang Nie. 2019. Routing micro-videos via a temporal graph-guided recommendation system. In _Proceedings of the 27th ACM international conference on multimedia_ . 1464–1472. 

- [21] Jianxun Lian, Xiaohuan Zhou, Fuzheng Zhang, Zhongxia Chen, Xing Xie, and Guangzhong Sun. 2018. xdeepfm: Combining explicit and implicit feature interactions for recommender systems. In _Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery & data mining_ . 1754–1763. 

- [22] Mingfu Liang, Xi Liu, Rong Jin, Boyang Liu, Qiuling Suo, Qinghai Zhou, Song Zhou, Laming Chen, Hua Zheng, Zhiyuan Li, Shali Jiang, Jiyan Yang, Xiaozhen Xia, Fan Yang, Yasmine Badr, Ellie Wen, Shuyu Xu, Hansey Chen, Zhengyu Zhang, Jade Nie, Chunzhi Yang, Zhichen Zeng, Weilin Zhang, Xingliang Huang, 

Qianru Li, Shiquan Wang, Evelyn Lyu, Wenjing Lu, Rui Zhang, Wenjun Wang, Jason Rudy, Mengyue Hang, Kai Wang, Bo Long, Wenlin Chen, Santanu Kolay, and Huayu Li. 2025. External Large Foundation Model: How to Efficiently Serve Trillions of Parameters for Online Ads Recommendation. In _Companion Proceedings of the ACM on Web Conference 2025_ (Sydney NSW, Australia) _(WWW ’25)_ . Association for Computing Machinery, New York, NY, USA, 344–353. https: //doi.org/10.1145/3701716.3715223 

- [23] Haokun Lin, Teng Wang, Yixiao Ge, Yuying Ge, Zhichao Lu, Ying Wei, Qingfu Zhang, Zhenan Sun, and Ying Shan. 2025. Toklip: Marry visual tokens to clip for multimodal comprehension and generation. _arXiv preprint arXiv:2505.05422_ (2025). 

- [24] Haokun Lin, Haobo Xu, Yichen Wu, Jingzhi Cui, Yingtao Zhang, Linzhan Mou, Linqi Song, Zhenan Sun, and Ying Wei. 2024. Duquant: Distributing outliers via dual transformation makes stronger quantized llms. _Advances in Neural Information Processing Systems_ 37 (2024), 87766–87800. 

- [25] Haokun Lin, Haobo Xu, Yichen Wu, Ziyu Guo, Renrui Zhang, Zhichao Lu, Ying Wei, Qingfu Zhang, and Zhenan Sun. 2025. Quantization Meets dLLMs: A Systematic Study of Post-training Quantization for Diffusion LLMs. _arXiv preprint arXiv:2508.14896_ (2025). 

- [26] Xiao Lin, Zhichen Zeng, Tianxin Wei, Zhining Liu, Hanghang Tong, et al. 2025. Cats: Mitigating correlation shift for multivariate time series classification. _arXiv preprint arXiv:2504.04283_ (2025). 

- [27] Xiaolong Liu, Zhichen Zeng, Xiaoyi Liu, Siyang Yuan, Weinan Song, Mengyue Hang, Yiqun Liu, Chaofei Yang, Donghyun Kim, Wen-Yen Chen, et al. 2024. A collaborative ensemble framework for ctr prediction. _arXiv preprint arXiv:2411.13700_ (2024). 

- [28] Zhining Liu, Ruizhong Qiu, Zhichen Zeng, Hyunsik Yoo, David Zhou, Zhe Xu, Yada Zhu, Kommy Weldemariam, Jingrui He, and Hanghang Tong. 2023. Class-imbalanced graph learning without class rebalancing. _arXiv preprint arXiv:2308.14181_ (2023). 

- [29] Zhining Liu, Ruizhong Qiu, Zhichen Zeng, Yada Zhu, Hendrik Hamann, and Hanghang Tong. 2024. AIM: Attributing, interpreting, mitigating data unfairness. In _Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining_ . 2014–2025. 

- [30] Zhining Liu, Ze Yang, Xiao Lin, Ruizhong Qiu, Tianxin Wei, Yada Zhu, Hendrik Hamann, Jingrui He, and Hanghang Tong. 2025. Breaking Silos: Adaptive Model Fusion Unlocks Better Time Series Forecasting. _arXiv preprint arXiv:2505.18442_ (2025). 

- [31] Liang Luo, Mengyue Hang, Zhengyu Zhang, Andrew Gu, Buyun Zhang, Boyang Liu, Chen Chen, Fan Yang, Huayu Li, Jade Nie, et al. [n. d.]. M3C: a Multi-Domain Multi-Objective, Mixed-Modality Framework for Cost-Effective, Industry Scale Recommendation. ([n. d.]). 

- [32] Ze Lyu, Yu Dong, Chengfu Huo, and Weijun Ren. 2020. Deep match to rank model for personalized click-through rate prediction. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , Vol. 34. 156–163. 

- [33] Massimo Quadrana, Paolo Cremonesi, and Dietmar Jannach. 2018. Sequenceaware recommender systems. _ACM computing surveys (CSUR)_ 51, 4 (2018), 1–36. 

- [34] Prajit Ramachandran, Barret Zoph, and Quoc V Le. 2017. Searching for activation functions. _arXiv preprint arXiv:1710.05941_ (2017). 

- [35] Steffen Rendle. 2010. Factorization machines. In _2010 IEEE International conference on data mining_ . IEEE, 995–1000. 

- [36] Guy Shani, David Heckerman, Ronen I Brafman, and Craig Boutilier. 2005. An MDP-based recommender system. _Journal of machine Learning research_ 6, 9 (2005). 

- [37] Weiping Song, Chence Shi, Zhiping Xiao, Zhijian Duan, Yewen Xu, Ming Zhang, and Jian Tang. 2019. Autoint: Automatic feature interaction learning via selfattentive neural networks. In _Proceedings of the 28th ACM international conference on information and knowledge management_ . 1161–1170. 

- [38] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. 2024. Roformer: Enhanced transformer with rotary position embedding. _Neurocomputing_ 568 (2024), 127063. 

- [39] Fei Sun, Jun Liu, Jian Wu, Changhua Pei, Xiao Lin, Wenwu Ou, and Peng Jiang. 2019. BERT4Rec: Sequential recommendation with bidirectional encoder representations from transformer. In _Proceedings of the 28th ACM international conference on information and knowledge management_ . 1441–1450. 

- [40] Yang Sun, Junwei Pan, Alex Zhang, and Aaron Flores. 2021. FM2: Field-matrixed factorization machines for recommender systems. In _Proceedings of the web conference 2021_ . 2828–2837. 

- [41] Jiaxi Tang and Ke Wang. 2018. Personalized top-n sequential recommendation via convolutional sequence embedding. In _Proceedings of the eleventh ACM international conference on web search and data mining_ . 565–573. 

- [42] Tianchi. [n. d.]. Ad display/click data on taobao.com, 2018. https://tianchi.aliyun. com/dataset/56. 

- [43] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. _Advances in neural information processing systems_ 30 (2017). 

- [44] Dingsu Wang, Yuchen Yan, Ruizhong Qiu, Yada Zhu, Kaiyu Guan, Andrew Margenot, and Hanghang Tong. 2023. Networked time series imputation via 

--- end of page.page_number=9 ---

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

Zhichen Zeng et al. 

position-aware graph enhanced variational autoencoders. In _Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining_ . 2256– 2268. 

- [45] Ruoxi Wang, Bin Fu, Gang Fu, and Mingliang Wang. 2017. Deep & cross network for ad click predictions. In _Proceedings of the ADKDD’17_ . 1–7. 

- [46] Ruijie Wang, Baoyu Li, Yichen Lu, Dachun Sun, Jinning Li, Yuchen Yan, Shengzhong Liu, Hanghang Tong, and Tarek F Abdelzaher. 2023. Noisy positiveunlabeled learning with self-training for speculative knowledge graph reasoning. _arXiv preprint arXiv:2306.07512_ (2023). 

- [47] Ruoxi Wang, Rakesh Shivanna, Derek Cheng, Sagar Jain, Dong Lin, Lichan Hong, and Ed Chi. 2021. Dcn v2: Improved deep & cross network and practical lessons for web-scale learning to rank systems. In _Proceedings of the web conference 2021_ . 1785–1797. 

- [48] Ruijie Wang, Yuchen Yan, Jialu Wang, Yuting Jia, Ye Zhang, Weinan Zhang, and Xinbing Wang. 2018. Acekg: A large-scale knowledge graph for academic data mining. In _Proceedings of the 27th ACM international conference on information and knowledge management_ . 1487–1490. 

- [49] Shoujin Wang, Liang Hu, Yan Wang, Longbing Cao, Quan Z Sheng, and Mehmet Orgun. 2019. Sequential recommender systems: challenges, progress and prospects. _arXiv preprint arXiv:2001.04830_ (2019). 

- [50] Zhiqiang Wang, Qingyun She, and Junlin Zhang. 2021. Masknet: Introducing feature-wise multiplication to CTR ranking models by instance-guided mask. _arXiv preprint arXiv:2102.07619_ (2021). 

- [51] Xue Xia, Pong Eksombatchai, Nikil Pancha, Dhruvil Deven Badani, Po-Wei Wang, Neng Gu, Saurabh Vishwas Joshi, Nazanin Farahpour, Zhiyuan Zhang, and Andrew Zhai. 2023. Transact: Transformer-based realtime user action model for recommendation at pinterest. In _Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining_ . 5249–5259. 

- [52] Jun Xiao, Hao Ye, Xiangnan He, Hanwang Zhang, Fei Wu, and Tat-Seng Chua. 2017. Attentional factorization machines: learning the weight of feature interactions via attention networks. In _Proceedings of the 26th International Joint Conference on Artificial Intelligence_ . 3119–3125. 

- [53] Zhibo Xiao, Luwei Yang, Wen Jiang, Yi Wei, Yi Hu, and Hao Wang. 2020. Deep multi-interest network for click-through rate prediction. In _Proceedings of the 29th ACM International Conference on Information & Knowledge Management_ . 2265–2268. 

- [54] Xin Xin, Bo Chen, Xiangnan He, Dong Wang, Yue Ding, and Joemon M Jose. 2019. CFM: Convolutional factorization machines for context-aware recommendation.. In _IJCAI_ , Vol. 19. 3926–3932. 

- [55] Haobo Xu, Yuchen Yan, Dingsu Wang, Zhe Xu, Zhichen Zeng, Tarek F Abdelzaher, Jiawei Han, and Hanghang Tong. [n. d.]. Slog: An inductive spectral graph neural network beyond polynomial filter. In _Forty-first International Conference on Machine Learning_ . 

- [56] Zhe Xu, Ruizhong Qiu, Yuzhong Chen, Huiyuan Chen, Xiran Fan, Menghai Pan, Zhichen Zeng, Mahashweta Das, and Hanghang Tong. 2024. Discrete-state continuous-time diffusion for graph generation. _Advances in Neural Information Processing Systems_ 37 (2024), 79704–79740. 

- [57] Yuchen Yan, Yuzhong Chen, Huiyuan Chen, Xiaoting Li, Zhe Xu, Zhichen Zeng, Lihui Liu, Zhining Liu, and Hanghang Tong. 2024. Thegcn: Temporal heterophilic graph convolutional network. _arXiv preprint arXiv:2412.16435_ (2024). 

- [58] Yuchen Yan, Yuzhong Chen, Huiyuan Chen, Minghua Xu, Mahashweta Das, Hao Yang, and Hanghang Tong. 2023. From trainable negative depth to edge heterophily in graphs. _Advances in Neural Information Processing Systems_ 36 (2023), 70162–70178. 

- [59] Yuchen Yan, Yuzhong Chen, Mahashweta Das, Hao Yang, and Hanghang Tong. [n. d.]. ReD-GCN: Revisit the Depth of Graph Convolutional Network. ([n. d.]). 

- [60] Yuchen Yan, Yongyi Hu, Qinghai Zhou, Lihui Liu, Zhichen Zeng, Yuzhong Chen, Menghai Pan, Huiyuan Chen, Mahashweta Das, and Hanghang Tong. 2024. Pacer: Network embedding from positional to structural. In _Proceedings of the ACM Web Conference 2024_ . 2485–2496. 

- [61] Yuchen Yan, Yongyi Hu, Qinghai Zhou, Shurang Wu, Dingsu Wang, and Hanghang Tong. 2024. Topological anonymous walk embedding: A new structural node embedding approach. In _Proceedings of the 33rd ACM International Conference on Information and Knowledge Management_ . 2796–2806. 

- [62] Yuchen Yan, Baoyu Jing, Lihui Liu, Ruijie Wang, Jinning Li, Tarek Abdelzaher, and Hanghang Tong. 2023. Reconciling competing sampling strategies of network embedding. _Advances in Neural Information Processing Systems_ 36 (2023), 6844– 6861. 

- [63] Yuchen Yan, Lihui Liu, Yikun Ban, Baoyu Jing, and Hanghang Tong. 2021. Dynamic knowledge graph alignment. In _Proceedings of the AAAI conference on artificial intelligence_ , Vol. 35. 4564–4572. 

- [64] Yuchen Yan, Si Zhang, and Hanghang Tong. 2021. Bright: A bridging algorithm for network alignment. In _Proceedings of the web conference 2021_ . 3907–3917. 

- [65] Yuchen Yan, Qinghai Zhou, Jinning Li, Tarek Abdelzaher, and Hanghang Tong. 2022. Dissecting cross-layer dependency inference on multi-layered interdependent networks. In _Proceedings of the 31st ACM International Conference on Information & Knowledge Management_ . 2341–2351. 

- [66] Carl Yang, Lanxiao Bai, Chao Zhang, Quan Yuan, and Jiawei Han. 2017. Bridging collaborative filtering and semi-supervised learning: a neural approach for poi recommendation. In _Proceedings of the 23rd ACM SIGKDD international conference on knowledge discovery and data mining_ . 1245–1254. 

- [67] Xiaodong Yang, Huiyuan Chen, Yuchen Yan, Yuxin Tang, Yuying Zhao, Eric Xu, Yiwei Cai, and Hanghang Tong. 2024. SimCE: Simplifying Cross-Entropy Loss for Collaborative Filtering. _arXiv preprint arXiv:2406.16170_ (2024). 

- [68] Yeongwook Yang, Hong-Jun Jang, and Byoungwook Kim. 2020. A hybrid recommender system for sequential recommendation: combining similarity models with markov chains. _IEEE Access_ 8 (2020), 190136–190146. 

- [69] Hyunsik Yoo, Zhichen Zeng, Jian Kang, Ruizhong Qiu, David Zhou, Zhining Liu, Fei Wang, Charlie Xu, Eunice Chan, and Hanghang Tong. 2024. Ensuring user-side fairness in dynamic recommender systems. In _Proceedings of the ACM Web Conference 2024_ . 3667–3678. 

- [70] Qi Yu, Zhichen Zeng, Yuchen Yan, Zhining Liu, Baoyu Jing, Ruizhong Qiu, Ariful Azad, and Hanghang Tong. 2025. PLANETALIGN: A Comprehensive Python Library for Benchmarking Network Alignment. _arXiv preprint arXiv:2505.21366_ (2025). 

- [71] Qi Yu, Zhichen Zeng, Yuchen Yan, Lei Ying, R Srikant, and Hanghang Tong. 2025. Joint optimal transport and embedding for network alignment. In _Proceedings of the ACM on Web Conference 2025_ . 2064–2075. 

- [72] Zhichen Zeng, Boxin Du, Si Zhang, Yinglong Xia, Zhining Liu, and Hanghang Tong. 2024. Hierarchical multi-marginal optimal transport for network alignment. In _Proceedings of the AAAI Conference on Artificial Intelligence_ , Vol. 38. 16660– 16668. 

- [73] Zhichen Zeng, Ruizhong Qiu, Wenxuan Bao, Tianxin Wei, Xiao Lin, Yuchen Yan, Tarek F Abdelzaher, Jiawei Han, and Hanghang Tong. 2025. Pave Your Own Path: Graph Gradual Domain Adaptation on Fused Gromov-Wasserstein Geodesics. _arXiv preprint arXiv:2505.12709_ (2025). 

- [74] Zhichen Zeng, Ruizhong Qiu, Zhe Xu, Zhining Liu, Yuchen Yan, Tianxin Wei, Lei Ying, Jingrui He, and Hanghang Tong. [n. d.]. Graph mixup on approximate gromov–wasserstein geodesics. In _Forty-first International Conference on Machine Learning_ . 

- [75] Zhichen Zeng, Si Zhang, Yinglong Xia, and Hanghang Tong. 2023. Parrot: Position-aware regularized optimal transport for network alignment. In _Proceedings of the ACM web conference 2023_ . 372–382. 

- [76] Zhichen Zeng, Ruike Zhu, Yinglong Xia, Hanqing Zeng, and Hanghang Tong. 2023. Generative graph dictionary learning. In _International Conference on Machine Learning_ . PMLR, 40749–40769. 

- [77] Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, et al. 2024. Actions speak louder than words: Trillion-parameter sequential transducers for generative recommendations. _arXiv preprint arXiv:2402.17152_ (2024). 

- [78] Buyun Zhang, Liang Luo, Yuxin Chen, Jade Nie, Xi Liu, Daifeng Guo, Yanli Zhao, Shen Li, Yuchen Hao, Yantao Yao, et al. 2024. Wukong: Towards a Scaling Law for Large-Scale Recommendation. _arXiv preprint arXiv:2403.02545_ (2024). 

- [79] Buyun Zhang, Liang Luo, Xi Liu, Jay Li, Zeliang Chen, Weilin Zhang, Xiaohan Wei, Yuchen Hao, Michael Tsang, Wenjun Wang, et al. 2022. DHEN: A deep and hierarchical ensemble network for large-scale click-through rate prediction. _arXiv preprint arXiv:2203.11014_ (2022). 

- [80] Shuai Zhang, Lina Yao, Aixin Sun, and Yi Tay. 2019. Deep learning based recommender system: A survey and new perspectives. _ACM computing surveys (CSUR)_ 52, 1 (2019), 1–38. 

- [81] Yongfeng Zhang, Qingyao Ai, Xu Chen, and W Bruce Croft. 2017. Joint representation learning for top-n recommendation with heterogeneous information sources. In _Proceedings of the 2017 ACM on Conference on Information and Knowledge Management_ . 1449–1458. 

- [82] Yanli Zhao, Andrew Gu, Rohan Varma, Liang Luo, Chien-Chin Huang, Min Xu, Less Wright, Hamid Shojanazeri, Myle Ott, Sam Shleifer, et al. 2023. Pytorch fsdp: experiences on scaling fully sharded data parallel. _arXiv preprint arXiv:2304.11277_ (2023). 

- [83] Guorui Zhou, Weijie Bian, Kailun Wu, Lejian Ren, Qi Pi, Yujing Zhang, Can Xiao, Xiang-Rong Sheng, Na Mou, Xinchen Luo, et al. 2020. CAN: revisiting feature coaction for click-through rate prediction. _arXiv preprint arXiv:2011.05625_ (2020). 

- [84] Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang Zhu, and Kun Gai. 2019. Deep interest evolution network for click-through rate prediction. In _Proceedings of the AAAI conference on artificial intelligence_ , Vol. 33. 5941–5948. 

- [85] Guorui Zhou, Xiaoqiang Zhu, Chenru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep interest network for click-through rate prediction. In _Proceedings of the 24th ACM SIGKDD international conference on knowledge discovery & data mining_ . 1059–1068. 

- [86] Jieming Zhu, Quanyu Dai, Liangcai Su, Rong Ma, Jinyang Liu, Guohao Cai, Xi Xiao, and Rui Zhang. 2022. Bars: Towards open benchmarking for recommender systems. In _Proceedings of the 45th International ACM SIGIR Conference on Research and Development in Information Retrieval_ . 2912–2923. 

--- end of page.page_number=10 ---

InterFormer: Effective Heterogeneous Interaction Learning for Click-Through Rate Prediction 

Conference acronym ’XX, June 03–05, 2018, Woodstock, NY 

## **Appendix** 

## **A Model Design** 

## **A.1 Algorithm** 

We present the overall algorithm of InterFormer in Algorithm 1. 

## **Algorithm 1** InterFormer 

**Input:** Non-sequence feature X[(][0][)] , sequence feature S[(][0][)] , number of layers _𝐿_ ; 

**Output:** CTR prediction _𝑦_ ˆ; 

- 1: Preprocess X[(][0][)] _,_ S[(][0][)] via Eqs. (5) and (6) to obtain X[(][1][)] _,_ S[(][1][)] ; 

- 2: Compute non-sequence summarization Xsum[(][1][)][via Eq. (10);] 3: Prepend Xsum[(][1][)][before][ S][(][1][)][as CLS tokens;] 

- 4: **for** _𝑙_ = 1 _,_ 2 _, . . . , 𝐿_ **do** 5: Cross Arch: compute non-sequence summarization Xsum[(] _[𝑙]_[)] and sequence summarization Ssum[(] _[𝑙]_[)][by Eqs. (10) and (11);] 

- 6: Interaction Arch: compute non-sequence embeddings X[(] _[𝑙]_[+][1][)] given X[(] _[𝑙]_[)] and Ssum[(] _[𝑙]_[)][by Eq. (7);] 

- 7: Sequence Arch: compute sequence embeddings S[(] _[𝑙]_[+][1][)] given S[(] _[𝑙]_[)] and Xsum[(] _[𝑙]_[)][by Eq. (9);] 

- 8: **end for** 

**==> picture [206 x 17] intentionally omitted <==**

- 10: **return** CTR prediction _𝑦_ ˆ. 

## **A.2 More Details on Module Blocks** 

We provide more details on module blocks involved in InterFormer architecture, including Linear Compressed Embedding (LCE), and personalized FeedForward Network (PFFN). 

_A.2.1 Linear Compressed Embedding._ Given numerous non-sequence features, it is essential to compress embeddings to a manageable size. In general, given _𝑁𝑑_ -dimensional features X ∈ R _[𝑑]_[×] _[𝑁]_ , LCE is a linear transformation on the sample dimension W ∈ R _[𝑁]_[×] _[𝑀]_ , such that the linear transformation XW ∈ R _[𝑑]_[×] _[𝑀]_ serves as the compressed embedding with _𝑀_ features. Together with self-gating modules, LCE selectively compress and denoise numerous embeddings, benefiting the model in both efficiency and effectiveness. 

_A.2.2 Personalized FFN._ PFFN learns interactions between nonsequence and sequence embeddings, whose key idea is to apply an FFN on the sequence embeddings with weight learned based on the summarized non-sequence embeddings. Given non-sequence summarization Xsum ∈ R _[𝑑]_[×] _[𝑛]_[sum] and sequence embedding S ∈ R _[𝑑]_[×] _[𝑇]_ , PFFN first learns the transformation weight WPFFN = XsumW ∈ R _[𝑑]_[×] _[𝑑]_ , which is further applied on the feature dimension of sequence embeddings, i.e., WPFFNS. In contrast to the vanilla FFN in Transformer that may not add too much value to subsequent sequence modeling, PFFN integrate side information from other data modes. In fact, PFFN is essentially computing enhanced dot-products based interaction between sequence embeddings and summarized nonsequence embeddings that brings much more value for the following sequence modeling. 

## **B Experiment Pipeline** 

We adopt the public BARS evaluation framework [86] for benchmark experiments. In general, an Adam [16] optimizer with a learning rate scheduler is adopted for optimization, where initial learning rate is tuned in {1e-1, 1e-2, 1e-3}. We use a batch size of 2048, and train up to 100 epochs with early stop. We adopt the Swish function [34] for activation. We use NVIDIA A100 for benchmark experiments and NVIDIA H100 for internal experiments. More details on datasets and model configurations are provided as follows. 

## **B.1 Datasets** 

We provide a brief description of datasets used in the paper. 

- **AmazonElectronics** [11] contains product reviews and metadata from Amazon with 192,403 users, 63,001 goods, 801 categories and 1,689,188 samples. Non-sequence features include user id, item id and item category. Sequence features include interacted items and corresponding categories with length of 100. We follow the public split with 2.60M samples for training and 0.38M samples for testing. 

- **TaobaoAds** [42] contains 8 days of ad click-through data on Taobao (26 million records) randomly sampled from 1,140,000 users. Non-sequence features include item-related features, e.g., ad id, category, and price, and user-related features, e.g., user id, gender, and age. Sequence features include interacted items’ brands and categories, and user behaviors with length of 50. We follow the public split with 22.0M samples for training and 3.1M samples for testing. 

- **KuaiVideo** [20] contains 10,000 users and their 3,239,534 interacted micro-videos. Non-sequence features include user id, video id, and visual embeddings of videos. Sequence features include different behaviors, e.g., click, like, and not click, with length of 100. We follow the public split with 10.9M samples for training and 2.7M samples for testing. 

- **Internal** contains 70B entries in total, with hundreds of non-sequence features describing users and items, and 10 sequence features of length 200 to 1,000. 

## **B.2 Model Configuration** 

We provide the model configurations in the paper. We use the best searched model configurations on BARS whenever possible, and use the provided model default hyperparameters for the rest. In general, the attention MLP has sizes in {512,256,128,64} with number of heads ranged in {1,2,4,8}. An MLP with sizes in {1024,512,256,128} is adopted as the classifier head. Other model-specific configurations are provided as follows 

- **xDeepFM** [21]: The compressed interaction network (CIN) is an MLP with size of 32. 

- **DCNv2** [47]: The parallel structure is an MLP of size 512, and the stacked structure is an MLP with size of 500. We set the low-rank of the cross layer as 32. 

- **DHEN** [79]: We adopt DOT product and DCN as the ensembled modules. The number of layers ranged in {1,2,3}. 

- **InterFormer** : The number of cls tokens is set to be 4, the number of PMA tokens ranged is set to be 2, and the number of recent tokens ranged is set to be 2. 

Received 20 February 2007; revised 12 March 2009; accepted 5 June 2009 

--- end of page.page_number=11 ---

