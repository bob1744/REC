## **RankMixer: Scaling Up Ranking Models in** **Industrial Recommenders**

Jie Zhu*, Zhifang Fan*, Xiaoxie Zhu*, Yuchen Jiang*, Hangyu Wang, Xintian Han, Haoran Ding,

Xinmin Wang, Wenlin Zhao, Zhen Gong, Huizhi Yang, Zheng Chai, Zhe Chen, Yuchao Zheng,
Qiwei Chen [†], Feng Zhang, Xun Zhou, Peng Xu, Xiao Yang, Di Wu, Zuotao Liu

ByteDance

{zhujie.zj, zhuxiaoxie.777, jiangyuchen.jyc, wanghangyu.123, hanxintian, dinghaoran, xinmin.wang, zhaowenlin,

gongzhen.666, yanghuizhi, chaizheng.cz, chenzhe.john, zhengyuchao.yc, feng.zhang, zhouxun, xupeng, wuqi.shaw,

di.wu, michael.liu}@bytedance.com, {fanzhifangfzf, chenqiwei05}@gmail.com



**Abstract**


Recent progress on large language models (LLMs) has spurred in
terest in scaling up recommendation systems, yet two practical

obstacles remain. First, training and serving cost on industrial Rec
ommenders must respect strict latency bounds and high QPS de
mands. Second, most human-designed feature-crossing modules in

ranking models were inherited from the CPU era and fail to exploit

modern GPUs, resulting in low Model Flops Utilization (MFU) and

poor scalability. We introduce RankMixer, a hardware-aware model

design tailored towards a unified and scalable feature-interaction

architecture. RankMixer retains the transformer’s high parallelism

while replacing quadratic self-attention with multi-head token mix
ing module for higher efficiency. Besides, RankMixer maintains

both the modeling for distinct feature subspaces and cross-feature
space interactions with Per-token FFNs. We further extend it to

one billion parameters with a Sparse-MoE variant for higher ROI.

A dynamic routing strategy is adapted to address the inadequacy

and imbalance of experts training. Experiments show RankMixer’s

superior scaling abilities on a trillion-scale production dataset. By

replacing previously diverse handcrafted low-MFU modules with

RankMixer, we boost the model MFU from **4.5%** to **45%**, and scale

our online ranking model parameters by two orders of magnitude

while maintaining roughly the same inference latency. We verify

RankMixer’s universality with online A/B tests across two core ap
plication scenarios (Recommendation and Advertisement). Finally,

we launch 1B Dense-Parameters RankMixer for full traffic serving

without increasing the serving cost, which improves user active

days by **0.3%** and total in-app usage duration by **1.08%** .


**CCS Concepts**


- **Information systems** → **Recommender systems** .


**Keywords**


Scaling Laws, Ranking Model, Recommender System


**1** **Introduction**


Recommender System (RS) is essential in the process of distribut
ing information. As a significant machine learning scenario, RS

predicts users’ behaviors towards items based on a large amount

of multi-field feature data, including numerical features such as di
verse statistics, categorical features such as user and item IDs, user


- Equal Contributions.

- Corresponding authors.



behavior features and content features [19, 41]. The state-of-the-art

recommendation methods are based on Deep Learning Recommen
dation Models (DLRMs), which flexibly capture feature interactions

based on neural networks as the dense interaction layers above the

input embeddings from features. The Dense interaction layer in

DLRM is critical for RS performance and diverse model structures

are proposed [7, 11, 33, 38, 42].

Driven by advancements in Large Language Models (LLMs) that

benefit from increasing parameters [1, 14, 16], scaling up DLRMs to

take full advantage of the volume of data is an urgent need. Previous

research has yielded numerous outcomes on the scaling DLRMs,

early studies [2, 6, 40] just widen or stack feature interaction layers

without modifying the structure. The benefits achieved in this way

are modest and occasionally negative [18, 32]. Then the follow-up

efforts, such as DHEN [39] and Wukong [38], focus on design
ing innovative DNN structures to boost the scaling performance.

However, leveraging model scale to improve performance in rec
ommendation presents unique practical challenges. Unlike NLP or

vision tasks, industrial-scale recommendation systems must strictly

adhere to tight latency constraints and support extremely high QPS

(queries per second). As a result, the core challenge lies in finding

a sweet spot that balances model effectiveness and computational

efficiency.

Historically, the architecture of ranking models in recommenda
tion has been shaped by CPU-era design principles. These models

typically relied on combining heterogeneous diverse handcrafted

cross-feature modules to extract feature interactions, but many of

their core operators are memory-bound rather than compute-bound

on modern GPUs, leading to poor GPU parallelism and extremely

low MFU(Model Flops Utilization) often in the single-digit per
centage range.Moreover, since the computational cost of CPU-era

models was approximately proportional to the number of param
eters, the potential ROI from aggressive scaling—as suggested by

scaling laws—was difficult to realize in practice.

In summary, the research on scaling laws of DLRMs must over
come the following problems:


- Architectures should be hardware-aligned, maximizing MFU and

compute throughput on modern GPUs.

- The model design must leverage the characteristics of recom
mendation data, such as the heterogeneous feature spaces and

personalized cross-feature interactions among hundreds of fields.


To address these challenges, we propose a hardware-aware model

design method, RankMixer. The core design of RankMixer is based

on two scalable components: 1. _Multi-head token mixing_ achieves


Conference acronym ’XX, June 03–05, 2018, Woodstock, NY Zhifang Fan et al.



cross-token feature interactions only through the parameter-free

operator. This strategy outperforms the self-attention mechanism

in terms of performance and computational efficiency. 2. _Per-token_
_feed-forward networks (FFNs)_ expand model capacity significantly

and tackle inter-feature-space domination problem by allocating

independent parameters for different feature subspace modeling.

These FFNs also align well with the recommendation data patterns,

enabling a better scaling behavior. To further boost the ROI of

large-scale models, we extend the per-token FFN modules into a

_Sparse Mixture-of-Experts (MoE)_ structure. By dynamically activat
ing only a subset of experts per token for different data, we can

significantly increase the model capacity with a minimal increase in

computational cost. RankMixer adopts a highly parallel architecture

similar to transformers, but overcomes several critical limitations

of self-attention based feature-interaction: low training efficiency,

the combinatorial explosion when modeling cross-space ID similar
ity and severe memory-bound caused by attention weights matrix.

At the same time, RankMixer offers greater model capacity and

learning capability under the same Flops compared with Vanilla

Transformer.

In production deployment on Douyin’s recommendation system,

we demonstrate that it is feasible to scale model parameters by

over 100× while maintaining shorter inference latency compared

with previous baseline. This is made possible by the RankMixer

architecture’s ability to decouple parameter growth from FLOPs,

and decouple FLOPs growth from actual cost through high MFU

and engineering optimization.

The main contributions can be summarized as follows:


- We propose a novel architecture called RankMixer follows a

hardware-aware model-design philosophy. We design the multi
head token mixing and per-token FFN strategies to capture hetero
geneous feature interactions efficiently, and using dynamic rout
ing strategy to improve the scalability of SparseMoE in RankMixer.

- Leveraging levers of high MFU and performance-optimization,

we scale the model parameters by 70× without increasing the

inference cost, including improving MFU and Quantization.

- We conduct extensive offline and online experiments and investi
gate the model’s scaling law on the trillion-scale industrial recom
mendation dataset. The RankMixer model has been successfully

deployed on the Douyin Feed Recommendation Ranking for full
traffic serving, achieving 0.3% and 1.08% increase on active days

and App duration, respectively.


**2** **Related Work**


Modern recommendation systems are based on Deep Learning Rec
ommendation Models (DLRMs) and how to effectively model the

feature interactions is a crucial factor for DLRMs [5, 11, 15, 22, 31,

33, 39]. Wide&Deep [5] is one of the earliest efforts, which com
bines the logistic regression (wide part) and DNN (deep part) to

capture low-order and high-order feature interactions respectively.

DeepFM [11] is another achievement, which integrates the Factor
ization Machine (FM) and the DNN. In addition, DeepCross [26]

is an extension of the residual network [13], aiming to learn auto
matic feature interactions implicitly. While it has proven to be quite

challenging to simply rely on DNNs to learn high-order feature



interactions [22, 25]. Explicit cross methods design different opera
tors to explicitly capture high-order feature interactions, such as

PNN [22], DCN [32] and its successor DCNv2 [33], xDeepFM [18],

FGCNN [20] and FiGNN [17]. AutoInt [28] and Hiformer [10] em
ploy attention mechanism with residual connections to learn com
plex interactions. DHEN [39] proposes to combine multiple inter
action operators together. Despite improving accuracy, these new

architectures increase the model latency and memory consumption

and their model size is relatively small.

Scaling law has emerged as a fundamental theme in deep learn
ing and a pivotal catalyst for numerous breakthroughs over the past

decade, particularly in Natural Language Processing (NLP) [14, 16],

Computer Vision (CV) [8, 37], and multi-modality modeling [23, 24],

which describe the power-law correlations between model per
formance and scaling factors, such as model size, data volume,

and computational capacity [1, 16, 29, 30]. Recently, scaling laws

in recommendation systems have drawn much attention from re
searchers [12]. Studies have explored the scaling strategy for pre
training user activity sequences [6], general-purpose user repre
sentations [27, 40] and online retrieval [9, 34]. Wukong [38] stacks

FMs and LCB to learn the feature interactions. Orthogonally, Zhang

et al. [40] scaled up a sequential recommendation model to 0.8B

parameters. HSTU [36] enhances the scaling effect of Generative

Recommenders (GRs) which focus more on the sequence part.


**3** **Methodology**

**3.1** **Overall Architecture**


RankMixer’s overall architecture consists of T input tokens pro
cessed by L successive RankMixer blocks, followed by an output

pooling operator. Each RankMixer block has two main components:

(1) a Multi-Head Token Mixing layer, and (2) a Per-Token Feed
Forward Network (PFFN) layer, as illustrated in Figure 1 . First, the

input vector einput is tokenized into _𝑇_ feature tokens x1 _,_ x2 _, ...,_ x _𝑇_,

each representing a coherent feature vector. RankMixer blocks

iteratively refine token representations for _𝐿_ layers through:


S _𝑛_ −1 = LN (TokenMixing (X _𝑛_ −1) + X _𝑛_ −1) _,_

(1)
X _𝑛_ = LN (PFFN (S _𝑛_ −1) + S _𝑛_ −1) _,_


where LN(·) is a layer normalization function, TokenMixing(·) and
PFFN(·) are the multi-head Token Mixing module and the pertoken FFN module, X _𝑛_ ∈ R _[𝑇]_ [×] _[𝐷]_ is the output of the _𝑛_ -th RankMixer
block, X0 ∈ R _[𝑇]_ [×] _[𝐷]_ is stacked by x1 _,_ x2 _, ...,_ x _𝑇_, and _𝐷_ is the hidden
dimension of the model. The output representation ooutput derives
from the mean pooling of final layers’s representations X _𝐿_ which

will be used to compute the different task’s predictions.


**3.2** **Input Layer and Feature Tokenization**


The first thing to build a large-scale recommendation model is to

prepare inputs with abundant information, such as **User features**
include user ID and other user information, **candidate features**
include video ID, author ID etc., **Sequence** **Features** processed

through Sequence Module [4, 42] to capture temporal interests,

yielding e _𝑠_ and **Cross Features** . the cross features between the

user and the candidate. All the features will be transformed into

embeddings with diverse dimensions.


RankMixer: Scaling Up Ranking Models in Industrial Recommenders Conference acronym ’XX, June 03–05, 2018, Woodstock, NY





























L layers
























|Hundreds of feature embedding|Col2|Col3|Col4|
|---|---|---|---|
|||||
|User Profiles|Video Features|Sequence Features|Interacted Features|



**Figure 1: The architecture of a RankMixer block. A RankMixer block consists of two modules: Multi-head Token Mixing and**
**SMoE based Per-token FFN. The token-mixing module divides each token’s embedding into** _𝐻_ **smaller parts (heads), then**
**recombines these parts across tokens to create new mixed tokens. This allows information from different features to interact**
**with each other.**



To enable efficient parallel computation in later stages, embed
dings of varying dimensions must be transformed into dimension
aligned vectors, called feature-tokens. We refer to this embedding

alignment process as tokenization. The simplest strategy is assign
ing one embedding per feature which introduces several challenges

given typically hundreds of features. Having hundreds of tokens

inevitably reduces the parameters and computation allocated per

token to small fragments, resulting in insufficient modeling of im
portant features and under-utilization of GPU cores. Conversely,

too few tokens (e.g. a single token) degrade the model structure

into a simple Deep Neural Network (DNN), unable to distinctly

represent diverse feature spaces, which risks dominant features

overshadowing others.

To overcome these issues, we propose a semantic-based tok
enization approach with domain knowledge and group features

into several semantically coherent clusters. These grouped fea
tures are sequentially concatenated into one embedding vector

_𝑒_ input = [ _𝑒_ 1; _𝑒_ 2; _. . ._ ; _𝑒𝑁_ ], and subsequently partitioned into an

appropriate number of tokens with fixed dimension sizes. Each

feature token _𝑥𝑖_ ∈ R _[𝐷]_ captures a set of feature embeddings that

represent a similar semantic aspect.


x _𝑖_ = Proj( _𝑒_ input    - _𝑑_    - ( _𝑖_    - 1) : _𝑑_    - _𝑖_ �) _,_ _𝑖_ = 1 _, . . .,𝑇,_ (2)



where _𝑒_ input is the concatenated embedding vector, _𝑑_ is the fixed

dimension per token, _𝑁_ is the number of feature-groups, and _𝑇_ is

the resulting token count and the Proj function maps the splitted

embedding into _𝐷_ dimension.


**3.3** **RankMixer Block**


_3.3.1_ _Multi-head Token Mixing._ To facilitate effective information

exchange across tokens which is important for feature cross and

global information modeling, we introduce the multi-head Token

Mixing module. Each token is evenly divided into _𝐻_ heads, with

the _ℎ_ -th head of token x _𝑡_ denoted as _𝑥𝑡_ _[ℎ]_ [:]

      -       x _𝑡_ [(][1][)] ∥ x _𝑡_ [(][2][)] ∥ _. . ._ ∥ x _𝑡_ [(] _[𝐻]_ [)] = SplitHead (x _𝑡_ ) _._ (3)


These heads can be seen as projections of the token x _𝑡_ into a lower
dimensional feature subspace since recommendation is task taking

different perspectives into considerations. Token Mixing is used to

fuse these sub-space vector for global feature interactions. Formally,

the _ℎ_ -th token s _[ℎ]_ corresponding to the _ℎ_ -th head after the multi
head Token Mixing is constructed as:


                  -                   s _[ℎ]_ = Concat x _[ℎ]_ 1 _[,]_ [ x] _[ℎ]_ 2 _[, ...,]_ [ x] _𝑇_ _[ℎ]_ _._ (4)


Conference acronym ’XX, June 03–05, 2018, Woodstock, NY Zhifang Fan et al.



The output of the multi-head Token Mixing module is S ∈ R _[𝐻]_ [×] _[𝑇𝐷]_ _𝐻_,

which is stacked by all the shuffled tokens s1 _,_ s2 _, ...,_ s _𝐻_ . In this work,
we set _𝐻_ = _𝑇_ to maintain the same number of tokens after Token

Mixing for residual connection.

After a residual connection and normalization module we can

generate


s1 _,_ s2 _, ...,_ s _𝑇_ = LN (TokenMixing (x1 _,_ x2 _, ...,_ x _𝑇_ ) + (x1 _,_ x2 _, ...,_ x _𝑇_ )) _,_

(5)

Although self-attention has proven highly effective in large lan
guage models, we find it to be suboptimal for recommendation

systems. In self-attention, attention weights are calculated using

the inner product of tokens. This method works well for NLP, where

all tokens share a unified embedding space. However, in recommen
dation tasks, the feature spaces are inherently heterogeneous. Com
puting an inner-product similarity between two heterogeneous se
mantic spaces is notoriously difficult—particularly in recommender

systems, where the ID space of the features from user and item side

may contain hundreds of millions of elements. Consequently, ap
plying self-attention to such diverse inputs does not outperform the

parameter-free multi-head Token Mixing approach and consumes

more computations, Memory IO operations and GPU memory us
age.


_3.3.2_ _Per-token FFN._ Previous DLRM and DHEN models tend to

mix features from many disparate semantic spaces in a single inter
action module, which may causes high-frequency fields dominate

drowning out lower-frequency or long-tail signals and ultimately

hurting overall recommendation quality. We introduce a parameter
isolated feed-forward network architecture, termed per-token FFN.

In traditional designs, the parameters of FFN are shared across

all tokens, but our approach processes each token with dedicated

transformations, thus isolating the parameters for each token. For

the _𝑡_ -th token s _𝑡_, the per-token FFN can be expressed as



splits the inputs and the parameters simultaneously which is good

for learning diversity in different feature sub-spaces.


**3.4** **Sparse MoE in RankMixer**


To further increase the scaling ROI, we can replace the dense FFNs of

each pertoken with _Sparse Mixture-of-Experts_ (MoE) blocks, so that

the model’s capacity grows while computation cost remains roughly

constant. Vanilla Sparse-MoE, however, degrades in RankMixer be
cause: (i) **uniform** _𝑘_ **-expert routing** . Top- _𝑘_ selection treats all fea
ture tokens equally, wasting the budget on low-information tokens

and starving high-information ones, which hinders the model from

capturing differences between tokens. (ii) **expert under-training** .

Per-token FFNs already multiply parameters by #tokens; adding

non-shared experts further explodes the expert count, producing

highly unbalanced routing and poorly trained experts;

We combine two complementary training strategies to solve the

above problems.


_ReLU Routing._ To grant tokens flexible expert counts and maintain differentiability, we replace the common Top _𝑘_ +softmax with a

ReLU gate plus an adaptive _ℓ_ 1 penalty [35]. Given the _𝑗_ -th expert
_𝑒𝑖,𝑗_ (·) for token _𝑠𝑖_ ∈ R _[𝑑][ℎ]_ and router _ℎ_ (·):



_𝐺𝑖,𝑗_ = ReLU [�] _ℎ_ (s _𝑖_ ) [�] _,_ v _𝑖_ =



∑︁ _𝑁𝑒_

_𝐺𝑖,𝑗_ _𝑒𝑖,𝑗_ (s _𝑖_ ) _,_ (10)

_𝑗_ =1



where _𝑁𝑒_ is the number of experts per token, _𝑁𝑡_ is the number of to
kens. ReLU Routing will activate more experts for high-information

tokens and improve the parameter efficiency. Sparsity is steered

by Lreg with an coefficient _𝜆_ that keeps the average active-expert

ratio near the budget:



L = Ltask + _𝜆_ Lreg _,_ Lreg =



∑︁ _𝑁𝑒_

_𝐺𝑖,𝑗_ _._ (11)

_𝑗_ =1



v _𝑡_ = _𝑓_ pffn _[𝑡,]_ [2]




- - ��
Gelu _𝑓_ _[𝑡,]_ [1] _,_ (6)
pffn [(][s] _[𝑡]_ [)]



∑︁ _𝑁𝑡_


_𝑖_ =1



where
_𝑓_ pffn _[𝑡,𝑖]_ [(][x][)] [=][ xW] _[𝑡,𝑖]_ pffn [+][ b] _[𝑡,𝑖]_ pffn (7)

is the _𝑖_ -th layer MLP of the per-token FFN, W _[𝑡,]_ pffn [1] [∈] [R] _[𝐷]_ [×] _[𝑘𝐷]_ [,][ b] _[𝑡,]_ pffn [1] [∈]

R _[𝑘𝐷]_, W _[𝑡,]_ pffn [2] [∈] [R] _[𝑘𝐷]_ [×] _[𝐷]_ [,][ b] _[𝑡,]_ pffn [2] [∈] [R] _[𝐷]_ [,] _[ 𝑘]_ [is a hyperparameter to adjust]
the hidden dimension of the per-token FFN, Gelu(·) is the Gelu
activation function, s _𝑡_ ∈ R _[𝐷]_ is the _𝑡_ -th token.

We summarize the Per-token FFN module as


v1 _,_ v2 _, ...,_ v _𝑇_ = PFFN (s1 _,_ s2 _, ...,_ s _𝑇_ ) _,_ (8)


where



_Dense-training / Sparse-inference (DTSI-MoE)._ Inspired by [21],
two routers _ℎ_ train and _ℎ_ infer are adopted, and Lreg is applied only

to _ℎ_ infer. Both _ℎ_ train and _ℎ_ infer are updated during training, while

only _ℎ_ infer is used in inference. It turns out that DS-MoE makes

experts do not suffer from under-training while reducing inference

cost.


**3.5** **Scaling Up Directions**


RankMixer is intrinsically a highly parallel and extensible architec
ture. Its parameter count and computational cost can be expanded

along four orthogonal axes: Token count _𝑇_, Model width _𝐷_, Layers _𝐿_

and Expert Numbers _𝐸_ . For full-dense-activated version, parameter

and forward FLOPs for one sample can be computed as


#Param ≈ 2 _𝑘𝐿𝑇𝐷_ [2] _,_ FLOPs ≈ 4 _𝑘𝐿𝑇𝐷_ [2] _,_ (12)


The _𝑘_ is the scale ratio adjusting the hidden dimension of FFN. In

the _Sparse-MoE_ version, the _effective_ parameters and compute per
token are further scaled by the sparsity ratio _𝑠_ = [#Activated_Param] #Total_Param .



PFFN (s1 _,_ s2 _, ...,_ s _𝑇_ ) = _𝑓_ pffn _[𝑡,]_ [2]




- - ��
Gelu _𝑓_ _[𝑡,]_ [1] _._ (9)
pffn [(][s][1] _[,]_ [ s][2] _[, ...,]_ [ s] _[𝑇]_ [)]



Compared to the parameter-all-shared FFN, per-token FFN en
hances the modeling ability by introducing more parameters while

keeping the computational complexity unchanged.

It is worth emphasizing that a Per-token FFN differs from MMoE

experts in that each Per-token FFN sees a distinct token input,

whereas all experts in a MMoE share the same input. Unlike a

MMoE, where many experts process the same input, and unlike

a Transformer, where different input share one FFN, RankMixer


RankMixer: Scaling Up Ranking Models in Industrial Recommenders Conference acronym ’XX, June 03–05, 2018, Woodstock, NY



**4** **Experiments**

**4.1** **Experiment Settings**


_4.1.1_ _Datasets and Environment._ The offline experiments were con
ducted using the training data from the Douyin recommendation

system. These data are derived from Douyin’s online logs and user

feedback labels. The training dataset includes over 300 features,

such as numerical features, ID features, cross features, and sequen
tial features, involving billions of user IDs and hundreds of millions

of video IDs, which are all converted into embeddings. The data

covers trillions of records per day, and experiments were conducted

on data collected over a two-week period.


_4.1.2_ _Evaluation Metrics._ To evaluate model performance, we use

AUC (Area Under the Curve) and UAUC (User-level AUC) as the pri
mary performance metrics and Parameter count, FLOPs and MFU as

the efficiency metrics listed as follows: **Finish/Skip AUC/UAUC:**

A finish=1/0 or skip=1/0 label indicates whether a user completed

watching a video or slide to the next video in a short-time. We

evaluate the AUC and UAUC for this finish label. an AUC increase

of 0.0001 can be regarded as a confidently significant improvement.

**Dense-Param:** The number of parameters in the dense part, excluding the sparse embedding parameters. Training **Flops/Batch:**

The number of floating-point operations (FLOPs) required to run a

single batch of 512 through the model, representing the computa
tional cost of training. **MFU:** MFU(Model FLOPs Utilization) is a

metric that measures how effectively a model utilizes floating-point

operations provided by the hardware, calculated by dividing the

model’s actual FLOPs consumption by the hardware’s theoretical

FLOPs capacity.


_4.1.3_ _Baselines._ We compare against the following widely recognized SOTA baselines: **DLRM-MLP** :which is the vanilla MLP for
feature crossing as the experiment baseline, **DCNv2** [33], **RDCN** [3]
the Sota of feature cross model. **MoE** scales up by using mutliply parallel experts. **AutoInt** [28], **Hiformer** [10] combines hetero
geneous self-attention layer and low-rank approximation matrix

computation. **DHEN** [39]: which combines different kind of feature
cross block and stacks multiple layers (DCN/self-attention/FM/LR)

**Wukong** [38] investigates the scaling law of feature interaction fol
lowing the arch of DHEN with Factorization Machine Block (FMB)

and Linear Compress Block (LCB).

All experiments were conducted on hundreds of GPUs in a hy
brid distributed training framework that the sparse part is updated

asynchronously, while the dense part is updated synchronously.

The optimizer hyperparameters were kept consistent across all

models. For the dense part, we used the RMSProp optimizer with

a learning rate of 0.01, while the sparse part used the Adagrad

optimizer.


**4.2** **Comparison with SOTA methods**


To explore how to scale up the model, we compare models with

similar parameter sizes around 100 million to determine which

model structure performs best with the same computational cost.

The main results of the performance of our method and baselines

are summarized in Table 1. We can observe RankMixer significantly

outperforms other SOTA models across multiple objectives and

metrics.



**Table** **1:** **Performance** **&** **efficiency** **comparison** **of** ∼ **100** **M-**
**parameter recommendation models (best values in bold).**


Model **Finish** **Skip** **Efficiency**

AUC↑ UAUC↑ AUC↑ UAUC↑ Params FLOPs/Batch


DLRM-MLP (base) 0.8554 0.8270 0.8124 0.7294 8.7 M 52 G


DLRM-MLP-100M +0.15% - +0.15% - 95 M 185 G

DCNv2 +0.13% +0.13% +0.15% +0.26% 22 M 170 G

RDCN +0.09% +0.12% +0.10% +0.22% 22.6 M 172 G

MoE +0.09% +0.12% +0.08% +0.21% 47.6 M 158 G

AutoInt +0.10% +0.14% +0.12% +0.23% 19.2 M 307 G

DHEN +0.18% +0.26% +0.36% +0.52% 22 M 158 G

HiFormer +0.48%  -  -  - 116 M 326 G

Wukong +0.29% +0.29% +0.49% +0.65% 122 M 442 G


**RankMixer-100M** **+0.64%** **+0.72%** **+0.86%** **+1.33%** 107 M 233 G
**RankMixer-1B** **+0.95%** **+1.22%** **+1.25%** **+1.82%** **1.1 B** **2.1T**


**Figure** **2:** **Scaling** **laws** **between** **finish** **Auc-gain** **and**
**Params/Flops** **of** **different** **models.** **The** **x-axis** **uses** **a** **loga-**
**rithmic scale.**


We take a closer look at each model. First, simply scaling DLRM

up to 100 million parameters yields only limited gains, underscoring

the necessity of designing models tailored to recommendation data

characteristics for better scaling performance. We then compare

the RankMixer model with other classic cross-structure designs

such as DCN, RDCN, AutoInt, and DHEN, and find they suffer from

an imbalance between model parameters and computational cost.

Even with relatively small parameter sizes, these models already

exhibit large FLOPs, indicating design shortcomings that constrain

their results in the table. Meanwhile, although RankMixer achieves

the best performance, its FLOPs remain relatively moderate among

all the models when scaled to 100 million parameters, reflecting a

balanced approach to model capacity and computational load.

We also compare RankMixer with several commonly used state
of-the-art scaling-up models—like Hiformer and wukong—and find

that under similar parameter settings, RankMixer not only performs

better but also has lower computational requirements.


**4.3** **Scaling Laws of different models**


In the Figure 2, we show the scaling law curves observed from both

parameter size and Flops. The RankMixer model shows the steepest

scaling law both interms of parameters, and FLOPs. RankMixer is

consistently superior to the other models.


Conference acronym ’XX, June 03–05, 2018, Woodstock, NY Zhifang Fan et al.



Although the wukong model exhibits a relatively steep parameter

curve, its computational cost increases even more rapidly; as a result,

the gap between it and both RankMixer and hiformer is even larger

on the AUC vs FLOPs curve. Moreover, hiformer’s performance

is slightly inferior to RankMixer’s, reflecting that its reliance on

token segmentation at a feature level and on Attention affects its

efficiency. The scaling of DHEN is not ideal, reflecting the limited

scalability of its cross structure. Moreover, MoE’s strategy of scaling

by adding experts brings about challenges in maintaining expert

balance, which results in suboptimal scaling performance.

To be Sepcific, We can scale up RankMixer model by increasing

width ( _𝐷_ ), feature token ( _𝑇_ ) and Layer( _𝐿_ ). In our experiments we

observed a conclusion shared with LLM scaling laws: model qual
ity correlates primarily with the total number of parameters, and

different scaling directions (depth L, width D, tokens T) yield al
most identical performance. From a compute-efficiency standpoint,

while larger hidden-dim generate larger matrix-multiply shapes

and thus achieve higher MFU than stacking more layers. So the

final configuration for 100M and 1B are set as ( _𝐷_ =768, _𝑇_ =16, _𝐿_ =2)

and ( _𝐷_ =1536, _𝑇_ =32, _𝐿_ =2) respectively.


**4.4** **Ablation Study**


**Table 2: Ablation on components of RankMixer-100M**


**Setting** ΔAUC


w/o skip connections −0 _._ 07%
w/o multi-head token mixing −0 _._ 50%
w/o layer normalization −0 _._ 05%
Per-token FFN → shared FFN −0 _._ 31%


**Table 3: Token2FFN Routing–strategy comparison**


**Routing strategy** ΔAUC ΔParams ΔFLOPs


All-Concat-MLP −0 _._ 18% 0.0% 0.0%
All-Share −0 _._ 25% 0.0% 0.0%
Self-Attention −0 _._ 03% +16% +71.8%


In the RankMixer-100M model, we performed ablation studies on

residual connections, Multi-Head Token-Mixing. From Table 2, we

can see that removing these components significantly decreased the

model’s performance. Removing Multi-Head Token-Mixing loses

global information, as each FFN only models partial features with
out interaction. Removing residual connections and LayerNorm

also worsens performance, reducing training stability and making

gradient explosion or vanishing issues more likely.

We further analyzed the token mixing strategies, i.e., the routing

strategies from feature tokens to FFNs in the Table 3. The routing

strategies compared with Multi-Head Token Mixing (Multi-Head

Token-Mixing) include: _All-Concat-MLP:_ Concatenates all tokens

and processes them through a large MLP before splitting them

into the same number of tokens. The decrease of performance

shows the challenges in learning large matrices and weakening

local information learning. _All-Share:_ No splitting, the entire input



**Figure** **3:** **AUC** **performance** **of** **RankMixer** **variants** **under**
**decreasingly sparse activation ratio (1,1/2,1/4,1/8 of experts):**
**dense-training** **+** **ReLU-routed** **SMoE** **preserves** **almost** **all**
**accuracy of the 1 B dense model.**


layer 1


layer 2


**Figure** **4:** **activated** **expert** **ratio** **for** **different** **token** **in**
**RankMixer.**


vector is shared and fed to each per-token FFN similar as MoE. The

performane declines siginifantly which show the importance of

feature subspace split and independent modeling contrast to all
shared input. _Self-Attention:_ Applies self-attention between tokens

for routing. Its performance is slightly inferior to the Multi-Head

Token-Mixing and also suffers from high computational cost, which

shows the difficulty of learning similarity across hundreds of differ
ent feature subspaces.


**4.5** **Sparse-MoE Scalability and Expert Balance**


_Scalability._ Figure 3 plots offline AUC gains versus Sparsity of

SMoE. Combining Dense-Training-Sparse-Inference with ReLU

routing is essential for preserving accuracy under aggressive spar
sity, enabling RankMixer to scale parameter capacity (and memory

footprint) by > 8× with nearly no loss in AUC and with substan
tial inference-time savings (+50% improvement over throughput).

Vanilla SMoE’s performance drops monotonically as fewer experts

are activated, illustrating the expert-imbalance and under-training

issues we identified. Adding a load-balancing loss reduces the degra
dation relative to vanilla SMoE, yet still falls short of the DTSI +

ReLU version because the problems mostly lies in the expert train
ing instead of the router. This validates Sparse-MoE as the path to

scale RankMixer from the current 1 B parameters to future 10 B
scale deployments without breaching the cost budgets.


RankMixer: Scaling Up Ranking Models in Industrial Recommenders Conference acronym ’XX, June 03–05, 2018, Woodstock, NY


**Table 4: Online AB test result for Feed Recommendation Scenarios in both Douyin and Douyin lite app and the improvements**
**are all statistically significant. According to long-term reverse A/B tests and continuous observations over long-term reverse**
**experiments, the gains provided by RankMixer-1B have not yet converged, and the results presented here are still improving.**


**Douyin app** **Douyin lite**


**Active Day** ↑ **Duration** ↑ **Like** ↑ **Finish** ↑ **Comment** ↑ **Active Day** ↑ **Duration** ↑ **Like** ↑ **Finish** ↑ **Comment** ↑
**Overall** +0.2908% +1.0836% +2.3852% +1.9874% +0.7886% +0.1968% +0.9869% +1.1318% +2.0744% +1.1338%
**Low-active** +1.7412% +3.6434% +8.1641% +4.5393% +2.9368% +0.5389% +2.1831% +4.4486% +3.3958% +0.9595%
**Middle-active** +0.7081% +1.5269% +2.5823% +2.5062% +1.2266% +0.4235% +1.9011% +1.7491% +2.6568% +0.6782%
**High-active** +0.1445% +0.6259% +1.828% +1.4939% +0.4151% +0.0929% +1.1356% +1.8212% +1.7683% +2.3683%



**Table 5: Online lift of RankMixer in Advertising**


**Advertising**


Metric ΔAUC↑ ADVV↑


Lift +0.73% +3.90%


**Table 6: Metrics of Online Model Deployment and Cost**

|Metric|OnlineBase-16M|RankMixer-1B|Change|
|---|---|---|---|
|#Param<br>FLOPs<br>Flops/Param(G/M)<br>MFU<br>Hardware FLOPs<br>Latency|15.8M<br>107G<br>6.8<br>4.47%<br>fp32<br>14.5ms|1.1B<br>2106G<br>1.9<br>**44.57**%<br>fp16<br>**14.3ms**|↑**70**×<br>↑20.7×<br>↓3.6×<br>↑10×<br>↑2×<br>-|



_Expert balance and diversity._ Vanilla Sparse MoE often suffers

from expert imbalance, which in turn leaves some experts under
trained and eventually leads to “dying experts” (experts that are

almost never activated) and only a few fixed experts are constantly

activated. Figure 4 shows that combining DTSI (dense-training,

sparse-inference) with ReLU routing effectively resolves this issue:

Dense-training guarantees that most expert receives sufficient gradi
ent updates, preventing expert starvation. ReLU routing makes the

activation ratio dynamic across tokens—the activation proportion

shows in the figure varies adaptively according to its information

content, which aligns well with the diverse and highly dynamic

distribution of recommendation data.


**4.6** **Online Serving cost**


How can we prevent inference latency from exploding with a two
order-of-magnitude increase in parameters? In practical systems,

latency is inversely proportional to throughput and directly propor
tional to the cost of serving machine resources. Compared to our

previous fully-deployed 16M-parameter model (with a structure

integrated with DLRM and DCN), our RankMixer model scaled

parameters by approximately 70× to 1B. Despite this significant

parameter increase, the final inference latency remained stable due

to our hardware-aligned model design and optimization strategies.

When greatly increasing model parameters, latency can be de
composed into the following formula:


#Param × FLOPs/Param ratio
Latency =
MFU × (Theoretical Hardware FLOPs)



As illustrated in Table 6, the two-order-of-magnitude parameter in
crease is progressively counteracted by **3.6** × decrease of FLOPs/Param
ratio, **10** × increase of MFU and Quatization-based **2** × Hardware

FlOPs improvements.


(1) **FLOPs/Param ratio.** The three row of Table 6 reports the number of floating-point operations (FLOPs) required _per parameter_ .

Thanks to the model design, RankMixer achieves a 70-fold in
crease in parameters with only around a 20-fold increase in

FLOPs, achieving only one-third the FLOPs/Param ratio of the

baseline—a **3.6,** × **efficiency gain** . In other words, RankMixer

can accommodate three times more parameters than the baseline

at the same FLOPs budget.

(2) **Model FLOPs Utilization (MFU).** Also shown in Table 6, MFU

indicates the utilization of machine computing. By using large

GEMM shapes, good parallel topology (fusing parallel per-token

FFNs into one kernel), reduce the memory bandwith cost and

overhead, RankMixer raises MFU by nearly **10** ×, shifting the
model from an _Memory-bound_ to a _Compute-bound_ regime.
(3) **Quantization** Half-precision (fp16) inference will increase the
theoretical peak Hardware FLOPS of GPUs by **2** ×.The primary

computations in RankMixer consist of several large matrix multi
plications that are well suited for half-precision (fp16) inference

as mentioned before


**4.7** **Online Performance**


To verify the universality of RankMixer as a scaling recommenda
tion model framework, we conducted online experiments in the two

core application scenarios of personalised ranking— _feed recommen-_
_dation_ and _advertising_, covering major use-cases of personalized

ranking. For each scenario we monitor the following key perfor
mance indicators:


  - **Feed–Recommendation.** _Active Days_ is he average num
ber of active days per user during the experiment period,

a substitute for DAU growth.; _Duration_ measures cumulative stay time on the App; _Finish/Like/Comment:_ User’s total

complete plays, likes, and comments.

  - **Advertising.** We report the model quality metrics (Δ _AUC_ )
and revenue metrics _ADVV_ (Advertiser Value).


The Previous baselines in these scenarios are 16M parameter

model combined with DLRM and DCN. We replaced the Dense

part with the RankMixer-1B model improving a 0.7% AUC. We

conduct online A/B test experiments across Feed Recommendation

and Advertising. The long-term observation of A/B test result on


Conference acronym ’XX, June 03–05, 2018, Woodstock, NY Zhifang Fan et al.



Feed Recommendation for 8 months are shown on the Table 4 [1] and

the result of Advertising is shown on the Table 5.

RankMixer was deployed and evaluated in the three personalised
ranking application including the Feed Recommendation (RankMixer
1B) and Advertising (RankMixer-1B). RankMixer delivered statisti
cally significant uplifts on all business-critical metrics. We can also

observe that the improvements on low-active users are largest on

the Table 4 compared to other activeness level user groups with

over 1.7412% Active Days improvements, which demonstrates the

model’s strong generalization capability. These results demonstrate

that the RankMixer as a unified backbone generalises reliably to

different application scenarios.


**5** **Conclusion**


In this article, we introduce our latest RankMixer model that has

been fully deployed on Douyin Feed ranking. It combines the model

designs for heterogeneous feature interactions and the highly par
allelizable architecture for serving efficiency. Experiments have

demonstrated its superior performance and steep scaling law. After

its full deployment on the Douyin app, it has obtained 0.3% and 1%

increase on active days and App duartion.


**References**


[1] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Floren
cia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal
Anadkat, et al. 2023. Gpt-4 technical report. _arXiv_ _preprint_ _arXiv:2303.08774_

(2023).

[2] Newsha Ardalani, Carole-Jean Wu, Zeliang Chen, Bhargav Bhushanam, and

Adnan Aziz. 2022. Understanding scaling laws for recommendation models.
_arXiv preprint arXiv:2208.08489_ (2022).

[3] Fedor Borisyuk, Mingzhou Zhou, Qingquan Song, Siyu Zhu, Birjodh Tiwana,

Ganesh Parameswaran, Siddharth Dangi, Lars Hertel, Qiang Charles Xiao, Xi
aochen Hou, Yunbo Ouyang, Aman Gupta, Sheallika Singh, Dan Liu, Hailing

Cheng, Lei Le, Jonathan Hung, S. Sathiya Keerthi, Ruoyan Wang, Fengyu Zhang,

Mohit Kothari, Chen Zhu, Daqi Sun, Yun Dai, Xun Luan, Sirou Zhu, Zhiwei Wang,

Neil Daftary, Qianqi Shen, Chengming Jiang, Haichao Wei, Maneesh Varshney,

Amol Ghoting, and Souvik Ghosh. 2024. LiRank: Industrial Large Scale Ranking Models at LinkedIn. In _Proceedings of the 30th ACM SIGKDD Conference on_
_Knowledge Discovery and Data Mining, KDD 2024, Barcelona, Spain, August 25-29,_
_2024_ . 4804–4815.

[4] Zheng Chai, Qin Ren, Xijun Xiao, Huizhi Yang, Bo Han, Sijun Zhang, Di Chen,

Hui Lu, Wenlin Zhao, Lele Yu, Xionghang Xie, Shiru Ren, Xiang Sun, Yaocheng

Tan, Peng Xu, Yuchao Zheng, and Di Wu. 2025. LONGER: Scaling Up Long

Sequence Modeling in Industrial Recommenders. [arXiv:2505.04421 [cs.IR]](https://arxiv.org/abs/2505.04421) [https:](https://arxiv.org/abs/2505.04421)

[//arxiv.org/abs/2505.04421](https://arxiv.org/abs/2505.04421)

[5] Heng-Tze Cheng, Levent Koc, Jeremiah Harmsen, Tal Shaked, Tushar Chandra,

Hrishi Aradhye, Glen Anderson, Greg Corrado, Wei Chai, Mustafa Ispir, et al.
2016. Wide & deep learning for recommender systems. In _Proceedings of the 1st_
_workshop on deep learning for recommender systems_ . 7–10.

[6] Sharad Chitlangia, Krishna Reddy Kesari, and Rajat Agarwal. 2023. Scaling

generative pre-training for user ad activity sequences. (2023).

[7] Paul Covington, Jay Adams, and Emre Sargin. 2016. Deep neural networks
for youtube recommendations. In _Proceedings_ _of_ _the_ _10th_ _ACM_ _conference_ _on_
_recommender systems_ . 191–198.

[8] Alexey Dosovitskiy. 2020. An image is worth 16x16 words: Transformers for
image recognition at scale. _arXiv preprint arXiv:2010.11929_ (2020).

[9] Yan Fang, Jingtao Zhan, Qingyao Ai, Jiaxin Mao, Weihang Su, Jia Chen, and Yiqun
Liu. 2024. Scaling laws for dense retrieval. In _Proceedings of the 47th International_
_ACM_ _SIGIR_ _Conference_ _on_ _Research_ _and_ _Development_ _in_ _Information_ _Retrieval_ .

1339–1349.

[10] Huan Gui, Ruoxi Wang, Ke Yin, Long Jin, Maciej Kula, Taibai Xu, Lichan Hong,

and Ed H Chi. 2023. Hiformer: Heterogeneous Feature Interactions Learning
with Transformers for Recommender Systems. _arXiv preprint arXiv:2311.05884_

(2023).


1This result was updated on July 24, 2025, since the long-term experiments indicating

the gains had not yet saturated.




[11] Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, and Xiuqiang He. 2017.
DeepFM: a factorization-machine based neural network for CTR prediction. _arXiv_
_preprint arXiv:1703.04247_ (2017).

[12] Wei Guo, Hao Wang, Luankang Zhang, Jin Yao Chin, Zhongzhou Liu, Kai

Cheng, Qiushi Pan, Yi Quan Lee, Wanqi Xue, Tingjia Shen, et al. 2024. Scaling New Frontiers: Insights into Large Recommendation Models. _arXiv preprint_
_arXiv:2412.00714_ (2024).

[13] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. Deep residual
learning for image recognition. In _Proceedings of the IEEE conference on computer_
_vision and pattern recognition_ . 770–778.

[14] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya,

Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes

Welbl, Aidan Clark, et al. 2022. Training compute-optimal large language models.
_arXiv preprint arXiv:2203.15556_ (2022).

[15] Yanhua Huang, Hangyu Wang, Yiyun Miao, Ruiwen Xu, Lei Zhang, and Weinan
Zhang. 2022. Neural statistics for click-through rate prediction. In _Proceedings_
_of the 45th International ACM SIGIR Conference on Research and Development in_
_Information Retrieval_ . 1849–1853.

[16] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess,

Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. 2020.
Scaling laws for neural language models. _arXiv preprint arXiv:2001.08361_ (2020).

[17] Zekun Li, Zeyu Cui, Shu Wu, Xiaoyu Zhang, and Liang Wang. 2019. Fi-gnn:

Modeling feature interactions via graph neural networks for ctr prediction. In
_Proceedings of the 28th ACM international conference on information and knowledge_
_management_ . 539–548.

[18] Jianxun Lian, Xiaohuan Zhou, Fuzheng Zhang, Zhongxia Chen, Xing Xie, and

Guangzhong Sun. 2018. xdeepfm: Combining explicit and implicit feature interactions for recommender systems. In _Proceedings of the 24th ACM SIGKDD_
_international conference on knowledge discovery & data mining_ . 1754–1763.

[19] Jianghao Lin, Xinyi Dai, Yunjia Xi, Weiwen Liu, Bo Chen, Hao Zhang, Yong Liu,

Chuhan Wu, Xiangyang Li, Chenxu Zhu, et al. 2023. How can recommender
systems benefit from large language models: A survey. _ACM Transactions on_
_Information Systems_ (2023).

[20] Bin Liu, Ruiming Tang, Yingzhi Chen, Jinkai Yu, Huifeng Guo, and Yuzhou Zhang.

2019. Feature generation by convolutional neural network for click-through rate
prediction. In _The World Wide Web Conference_ . 1119–1129.

[21] Junwei Pan, Wei Xue, Ximei Wang, Haibin Yu, Xun Liu, Shijie Quan, Xueming Qiu,

Dapeng Liu, Lei Xiao, and Jie Jiang. 2024. Ads recommendation in a collapsed
and entangled world. In _Proceedings_ _of_ _the_ _30th_ _ACM_ _SIGKDD_ _Conference_ _on_
_Knowledge Discovery and Data Mining_ . 5566–5577.

[22] Yanru Qu, Bohui Fang, Weinan Zhang, Ruiming Tang, Minzhe Niu, Huifeng Guo,

Yong Yu, and Xiuqiang He. 2018. Product-based neural networks for user response
prediction over multi-field categorical data. _ACM Transactions on Information_
_Systems (TOIS)_ 37, 1 (2018), 1–35.

[23] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh,

Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark,

et al. 2021. Learning transferable visual models from natural language supervision.
In _International conference on machine learning_ . PMLR, 8748–8763.

[24] Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott Gray, Chelsea Voss, Alec

Radford, Mark Chen, and Ilya Sutskever. 2021. Zero-shot text-to-image generation.
In _International conference on machine learning_ . Pmlr, 8821–8831.

[25] Steffen Rendle, Walid Krichene, Li Zhang, and John Anderson. 2020. Neural
collaborative filtering vs. matrix factorization revisited. In _Proceedings of the 14th_
_ACM Conference on Recommender Systems_ . 240–248.

[26] Ying Shan, T Ryan Hoens, Jian Jiao, Haijing Wang, Dong Yu, and JC Mao. 2016.

Deep crossing: Web-scale modeling without manually crafted combinatorial
features. In _Proceedings_ _of_ _the_ _22nd_ _ACM_ _SIGKDD_ _international_ _conference_ _on_
_knowledge discovery and data mining_ . 255–262.

[27] Kyuyong Shin, Hanock Kwak, Su Young Kim, Max Nihlén Ramström, Jisu Jeong,

Jung-Woo Ha, and Kyung-Min Kim. 2023. Scaling law for recommendation
models: Towards general-purpose user representations. In _Proceedings_ _of_ _the_
_AAAI Conference on Artificial Intelligence_, Vol. 37. 4596–4604.

[28] Weiping Song, Chence Shi, Zhiping Xiao, Zhijian Duan, Yewen Xu, Ming Zhang,

and Jian Tang. 2019. Autoint: Automatic feature interaction learning via selfattentive neural networks. In _Proceedings of the 28th ACM international conference_
_on information and knowledge management_ . 1161–1170.

[29] Gemma Team, Thomas Mesnard, Cassidy Hardin, Robert Dadashi, Surya Bhupati
raju, Shreya Pathak, Laurent Sifre, Morgane Rivière, Mihir Sanjay Kale, Juliette

Love, et al. 2024. Gemma: Open models based on gemini research and technology.
_arXiv preprint arXiv:2403.08295_ (2024).

[30] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yas
mine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. 2023. Llama 2: Open foundation and fine-tuned chat models. _arXiv_
_preprint arXiv:2307.09288_ (2023).

[31] Hangyu Wang, Jianghao Lin, Xiangyang Li, Bo Chen, Chenxu Zhu, Ruiming Tang,

Weinan Zhang, and Yong Yu. 2024. FLIP: Fine-grained Alignment between IDbased Models and Pretrained Language Models for CTR Prediction. In _Proceedings_
_of the 18th ACM Conference on Recommender Systems_ . 94–104.


RankMixer: Scaling Up Ranking Models in Industrial Recommenders Conference acronym ’XX, June 03–05, 2018, Woodstock, NY




[32] Ruoxi Wang, Bin Fu, Gang Fu, and Mingliang Wang. 2017. Deep & cross network
for ad click predictions. In _Proceedings of the ADKDD’17_ . 1–7.

[33] Ruoxi Wang, Rakesh Shivanna, Derek Cheng, Sagar Jain, Dong Lin, Lichan Hong,

and Ed Chi. 2021. Dcn v2: Improved deep & cross network and practical lessons
for web-scale learning to rank systems. In _Proceedings of the web conference 2021_ .

1785–1797.

[34] Yunli Wang, Zixuan Yang, Zhen Zhang, Zhiqiang Wang, Jian Yang, Shiyang Wen,

Peng Jiang, and Kun Gai. 2024. Scaling Laws for Online Advertisement Retrieval.
_arXiv preprint arXiv:2411.13322_ (2024).

[35] Ziteng Wang, Jianfei Chen, and Jun Zhu. 2024. ReMoE: Fully Differentiable
Mixture-of-Experts with ReLU Routing. _CoRR_ abs/2412.14711 (2024). [doi:10.](https://doi.org/10.48550/ARXIV.2412.14711)

[48550/ARXIV.2412.14711 arXiv:2412.14711](https://doi.org/10.48550/ARXIV.2412.14711)

[36] Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhao
jie Gong, Fangda Gu, Jiayuan He, et al. [n. d.]. Actions Speak Louder than Words:

Trillion-Parameter Sequential Transducers for Generative Recommendations. In
_Forty-first International Conference on Machine Learning_ .

[37] Xiaohua Zhai, Alexander Kolesnikov, Neil Houlsby, and Lucas Beyer. 2022. Scaling
vision transformers. In _Proceedings of the IEEE/CVF conference on computer vision_
_and pattern recognition_ . 12104–12113.




[38] Buyun Zhang, Liang Luo, Yuxin Chen, Jade Nie, Xi Liu, Shen Li, Yanli Zhao,

Yuchen Hao, Yantao Yao, Ellie Dingqiao Wen, et al. [n. d.]. Wukong: Towards a
Scaling Law for Large-Scale Recommendation. In _Forty-first International Confer-_
_ence on Machine Learning_ .

[39] Buyun Zhang, Liang Luo, Xi Liu, Jay Li, Zeliang Chen, Weilin Zhang, Xiaohan

Wei, Yuchen Hao, Michael Tsang, Wenjun Wang, et al. 2022. DHEN: A deep

and hierarchical ensemble network for large-scale click-through rate prediction.
_arXiv preprint arXiv:2203.11014_ (2022).

[40] Gaowei Zhang, Yupeng Hou, Hongyu Lu, Yu Chen, Wayne Xin Zhao, and Ji
Rong Wen. 2024. Scaling law of large sequential recommendation models. In
_Proceedings of the 18th ACM Conference on Recommender Systems_ . 444–453.

[41] Weinan Zhang, Jiarui Qin, Wei Guo, Ruiming Tang, and Xiuqiang He. 2021. Deep
learning for click-through rate estimation. _arXiv preprint arXiv:2104.10584_ (2021).

[42] Guorui Zhou, Xiaoqiang Zhu, Chenru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui

Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep Interest Network for ClickThrough Rate Prediction. In _Proceedings of the 24th ACM SIGKDD International_
_Conference on Knowledge Discovery & Data Mining_ (London, United Kingdom)
_(KDD ’18)_ . Association for Computing Machinery, New York, NY, USA, 1059–1068.

[doi:10.1145/3219819.3219823](https://doi.org/10.1145/3219819.3219823)


