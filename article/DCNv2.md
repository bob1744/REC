## **DCN V2: Improved Deep & Cross Network and Practical Lessons** **for Web-scale Learning to Rank Systems**

Ruoxi Wang, Rakesh Shivanna, Derek Z. Cheng, Sagar Jain, Dong Lin, Lichan Hong, Ed H. Chi

Google Inc.

{ruoxi, rakeshshivanna, zcheng, sagarj, dongl, lichan, edchi}@google.com



**ABSTRACT**


Learning effective feature crosses is the key behind building recom
mender systems. However, the sparse and large feature space re
quires exhaustive search to identify effective crosses. Deep & Cross

Network (DCN) was proposed to automatically and efficiently learn

bounded-degree predictive feature interactions. Unfortunately, in

models that serve web-scale traffic with billions of training exam
ples, DCN showed limited expressiveness in its cross network at

learning more predictive feature interactions. Despite significant

research progress made, many deep learning models in produc
tion still rely on traditional feed-forward neural networks to learn

feature crosses inefficiently.

In light of the pros/cons of DCN and existing feature interaction

learning approaches, we propose an improved framework DCN-V2

to make DCN more practical in large-scale industrial settings. In a

comprehensive experimental study with extensive hyper-parameter

search and model tuning, we observed that DCN-V2 approaches out
perform all the state-of-the-art algorithms on popular benchmark

datasets. The improved DCN-V2 is more expressive yet remains cost

efficient at feature interaction learning, especially when coupled

with a mixture of low-rank architecture. DCN-V2 is simple, can

be easily adopted as building blocks, and has delivered significant

offline accuracy and online business metrics gains across many

web-scale learning to rank systems at Google.


**1** **INTRODUCTION**


Learning to rank (LTR) [4, 27] has remained to be one of the most

important problems in modern-day machine learning and deep

learning. It has a wide range of applications in search, recommen
dation systems [17, 39, 41], and computational advertising [2, 3].

Among the crucial components of LTR models, learning effective

feature crosses continues to attract lots of attention from both

academia [26, 35, 46] and industry [1, 6, 13, 34, 50].

Effective feature crosses are crucial to the success of many mod
els. They provide additional interaction information beyond indi
vidual features. For example, the combination of “country” and
“language” is more informative than either one of them. In the era

of linear models, ML practitioners rely on manually identifying

such feature crosses [43] to increase model’s expressiveness. Un
fortunately, this involves a combinatorial search space, which is

large and sparse in web-scale applications where the data is mostly

categorical. Searching in such setting is exhaustive, often requires

domain expertise, and makes the model harder to generalize.

Later on, embedding techniques have been widely adopted to

project features from high-dimensional sparse vectors to much

lower-dimensional dense vectors. Factorization Machines (FMs)

[36, 37] leverage the embedding techniques and construct pairwise



feature interactions via the inner-product of two latent vectors.

Compared to those traditional feature crosses in linear models, FM

brings more generalization capabilities.

In the last decade, with more computing firepower and huge

scale of data, LTR models in industry have gradually migrated from

linear models and FM-based models to deep neural networks (DNN).

This has significantly improved model performance for search and

recommendation systems across the board [6, 13, 50]. People gen
erally consider DNNs as universal function approximators, that

could potentially learn all kinds of feature interactions [31, 47, 49].

However, recent studies [1, 50] found that DNNs are inefficient to

even approximately model 2nd or 3rd-order feature crosses.

To capture effective feature crosses more accurately, a common

remedy is to further increase model capacity through wider or

deeper networks. This naturally crafts a double edged sword that

we are improving model performance while making models much

slower to serve. In many production settings, these models are

handling extremely high QPS, thus have very strict latency require
ments for real-time inference. Possibly, the serving systems are

already pushed to a stretch that cannot afford even larger mod
els. Furthermore, deeper models often introduce trainability issues,

making models harder to train.

This has shed light on critical needs to design a model that

can efficiently and effectively learn predictive feature interactions,

especially in a resource-constraint environment that handles real
time traffic from billions of users. Many recent works [1, 6, 13, 26,

34, 35, 46, 50] tried to tackle this challenge. The common theme is to

leverage those _implicit_ high-order crosses learned from DNNs, with
_explicit_ and bounded-degree feature crosses which have been found
to be effective in linear models. _Implicit_ cross means the interaction

is learned through an end-to-end function without any explicit

formula modeling such cross. _Explicit_ cross, on the other hand, is

modeled by an explicit formula with controllable interaction order.

We defer a detailed discussion of these models in Section 2.

Among these, Deep & Cross Network (DCN) [50] is effective

and elegant, however, productionizing DCN in large-scale indus
try systems faces many challenges. The expressiveness of its cross

network is limited. The polynomial class reproduced by the cross

network is only characterized by _𝑂_ (input size) parameters, largely

limiting its flexibility in modeling random cross patterns. More
over, the allocated capacity between the cross network and DNN is

unbalanced. This gap significantly increases when applying DCN

to large-scale production data. An overwhelming portion of the

parameters will be used to learn implicit crosses in the DNN.

In this paper, we propose a new model _DCN-V2_ that improves

the original DCN model. We have already successfully deployed

DCN-V2 in quite a few learning to rank systems across Google with

significant gains in both offline model accuracy and online business


metrics. DCN-V2 first learns explicit feature interactions of the in
puts (typically the embedding layer) through cross layers, and then

combines with a deep network to learn complementary implicit

interactions. The core of DCN-V2 is the cross layers, which inherit

the simple structure of the cross network from DCN, however sig
nificantly more expressive at learning explicit and bounded-degree

cross features. The paper studies datasets with clicks as positive

labels, however DCN-V2 is label agnostic and can be applied to any

learning to rank systems. The main contributions of the paper are

five-fold:


- We propose a novel model—DCN-V2—to learn effective explicit

and implicit feature crosses. Compared to existing methods, our

model is more expressive yet remains efficient and simple.

- Observing the low-rank nature of the learned matrix in DCN
V2, we propose to leverage low-rank techniques to approximate

feature crosses in a subspace for better performance and latency

trade-offs. In addition, we propose a technique based on the

Mixture-of-Expert architecture [19, 45] to further decompose the

matrix into multiple smaller sub-spaces. These sub-spaces are

then aggregated through a gating mechanism.

- We conduct and provide an extensive study using synthetic

datasets, which demonstrates the inefficiency of traditional ReLU
based neural nets to learn high-order feature crosses.

- Through comprehensive experimental analysis, we demonstrate

that our proposed DCN-V2 models significantly outperform

SOTA algorithms on Criteo and MovieLen-1M benchmark datasets.

- We provide a case study and share lessons in productionizing

DCN-V2 in a large-scale industrial ranking system, which deliv
ered significant offline and online gains.


The paper is organized as follows. Section 2 summarizes related

work. Section 3 describes our proposed model architecture DCN-V2

along with its memory efficient version. Section 4 analyzes DCN
V2. Section 5 raises a few research questions, which are answered

through comprehensive experiments on both synthetic datasets in

Section 6 and public datasets in Section 7. Section 8 describes the

process of productionizing DCN-V2 in a web-scale recommender.


**2** **RELATED WORK**


The core idea of recent feature interaction learning work is to

leverage both explicit and implicit (from DNNs) feature crosses. To

model explicit crosses, most recent work introduces multiplicative

operations ( _𝑥_ 1 × _𝑥_ 2) which is inefficient in DNN, and designs a
function _𝑓_ (x1 _,_ x2) to efficiently and explicitly model the pairwise
interactions between features x1 and x2. We organize the work in

terms of how they combine the explicit and implicit components.

**Parallel Structure.** One line of work jointly trains two parallel

networks inspired from the wide and deep model [6], where the

wide component takes inputs as crosses of raw features; and the

deep component is a DNN model. However, selecting cross fea
tures for the wide component falls back to the feature engineering

problem for linear models. Nonetheless, the wide and deep model

has inspired many works to adopt this parallel architecture and

improve upon the wide component.

DeepFM [13] automates the feature interaction learning in the

wide component by adopting a FM model. DCN [50] introduces a

cross network, which learns explicit and bounded-degree feature



interactions automatically and efficiently. xDeepFM [26] increases

the expressiveness of DCN by generating multiple feature maps,

each encoding all the pairwise interactions between features at

current level and the input level. Besides, it also considers each

feature embedding x _𝑖_ as a unit instead of each element _𝑥𝑖_ as a unit.

Unfortunately, its computational cost is significantly high (10x of

#params), making it impractical for industrial-scale applications.

Moreover, both DeepFM and xDeepFM require all the feature em
beddings to be of equal size, yet another limitation when applying to

industrial data where the vocab sizes (sizes of categorical features)

vary from _𝑂_ (10) to millions. AutoInt [46] leverages the multi-head

self-attention mechanism with residual connections. InterHAt [25]

further employs Hierarchical Attentions.

**Stacked Structure.** Another line of work introduces an interac
tion layer—which creates explicit feature crosses—in between the

embedding layer and a DNN model. This interaction layer captures

feature interaction at an early stage, and facilitates the learning

of subsequent hidden layers. Product-based neural network (PNN)

[35] introduces inner (IPNN) and outer (OPNN) product layer as the

pairwise interaction layers. One downside of OPNN lies in its high

computational cost. Neural FM (NFM) [16] extends FM by replacing

the inner-product with a Hadamard product; DLRM [34] follows

FM to compute the feature crosses through inner products; These

models can only create up to 2nd-order explicit crosses. AFN [7]

transforms features into a log space and adaptively learns arbitrary
order feature interactions. Similar to DeepFM and xDeepFM, they

only accept embeddings of equal sizes.

Despite many advances made, our comprehensive experiments

(Section 7) demonstrate that DCN still remains to be a strong base
line. We attribute this to its simple structure that has facilitated the

optimization. However, as discussed, its limited expressiveness has

prevented it from learning more effective feature crosses in web
scale systems. In the following, we present a new architecture that

inherits DCN’s simple structure while increasing its expressiveness.


**3** **PROPOSED ARCHITECTURE: DCN-V2**


This section describes a novel model architecture — DCN-V2 — to

learn both explicit and implicit feature interactions. DCN-V2 starts

with an _embedding layer_, followed by a _cross network_ containing

multiple cross layers that models explicit feature interactions, and

then combines with a _deep_ _network_ that models implicit feature
interactions. The improvements made in DCN-V2 are **critical for**
**putting DCN into practice for highly-optimized production**
**systems** . DCN-V2 significantly improves the expressiveness of

DCN [50] in modeling complex explicit cross terms in web-scale

production data, while maintaining its elegant formula for easy

deployment. The function class modeled by DCN-V2 is a strict

superset of that modeled by DCN. The overall model architecture

is depicted in Fig. 1, with two ways to combine the cross network

with the deep network: (1) stacked and (2) parallel. In addition,

observing the low-rank nature of the cross layers, we propose to

leverage a mixture of low-rank cross layers to achieve healthier

trade-off between model performance and efficiency.



2


|Cross Network !""#$%"&'()*|Col2|
|---|---|
|…<br>**x1**<br>**xl1**<br>**x2**<br>_⊗_|**h1**<br>**hl2**<br>…<br>**h2**|



















**(b) Parallel**






|Col1|Col2|Col3|
|---|---|---|
|**h1**<br>**hl2**<br>!""#$%"&'()*<br>…|**h1**<br>**hl2**<br>!""#$%"&'()*<br>…|**h1**<br>**hl2**<br>!""#$%"&'()*<br>…|
||||
|…<br>**x1**<br>**xl1**<br>**x2**<br>Cross Network<br>_⊗_<br>|…<br>**x1**<br>**xl1**<br>**x2**<br>Cross Network<br>_⊗_<br>|…<br>**x1**<br>**xl1**<br>**x2**<br>Cross Network<br>_⊗_<br>|
|||_⊗_|
|**x0**<br>Embedding Layer<br>|**x0**<br>Embedding Layer<br>|**x0**<br>Embedding Layer<br>|



**(a) Stacked**



**Figure 1: Visualization of DCN-V2.** ⊗ **represents the cross op-**
**eration in Eq.** (1) **,** _**i.e.**_ **,** x _𝑙_ +1 = x0 ⊙( _𝑊𝑙_ x _𝑙_ + b _𝑙_ ) + x _𝑙_ **.**


**3.1** **Embedding Layer**


The embedding layer takes input as a combination of categorical

(sparse) and dense features, and outputs x0 ∈ R _[𝑑]_ . For the _𝑖_ -th

categorical feature, we project it from a high-dimensional sparse

space to a lower-dimensional dense space via xembed _,𝑖_ = _𝑊_ embed _,𝑖_ e _𝑖_,
where e _𝑖_ ∈{0 _,_ 1} _[𝑣][𝑖]_ ; _𝑊_ ∈ R _[𝑒][𝑖]_ [×] _[𝑣][𝑖]_ is a learned projection matrix;
xembed _,𝑖_ ∈ R _[𝑒][𝑖]_ is the dense embedded vector; _𝑣𝑖_ and _𝑒𝑖_ represents

vocab and embedding sizes respectively. For multivalent features,

we use the mean of the embedded vectors as the final vector.

The output is the concatenation of all the embedded vectors and
the normalized dense features: x0 = [xembed _,_ 1; _. . ._ ; xembed _,𝑛_ ; _𝑥_ dense].

Unlike many related works [13, 16, 26, 34, 35, 46] which requires

_𝑒𝑖_ = _𝑒_ _𝑗_ ∀ _𝑖, 𝑗_, our model accepts arbitrary embedding sizes. This

is particularly important for industrial recommenders where the
vocab size varies from _𝑂_ (10) to _𝑂_ (10 [5] ). Moreover, our model isn’t

limited to the above described embedding method; any other em
bedding techniques such as hashing could be adopted.


**3.2** **Cross Network**


The core of DCN-V2 lies in the cross layers that create explicit

feature crosses. Eq. (1) shows the ( _𝑙_ + 1) [th] cross layer.


x _𝑙_ +1 = x0 ⊙( _𝑊𝑙_ x _𝑙_ + b _𝑙_ ) + x _𝑙_ (1)


where x0 ∈ R _[𝑑]_ is the base layer that contains the original fea
tures of order 1, and is normally set as the embedding (input) layer.

x _𝑙_ _,_ x _𝑙_ +1 ∈ R _[𝑑]_, respectively, represents the input and output of the
( _𝑙_ + 1)-th cross layer. _𝑊𝑙_ ∈ R _[𝑑]_ [×] _[𝑑]_ and b _𝑙_ ∈ R _[𝑑]_ are the learned

weight matrix and bias vector. Figure 2 shows how an individual

cross layer functions.

For an _𝑙_ -layered cross network, the highest polynomial order

is _𝑙_ + 1 and the network contains all the feature crosses up to the

highest order. Please see Section 4.1 for a detailed analysis, both
from bitwise and feature-wise point of views. When _𝑊_ = 1 × w [⊤],
where 1 represents a vector of ones, DCN-V2 falls back to DCN.

The cross layers could only reproduce polynomial function classes

of bounded degree; any other complex function space could only



**Figure 2: Visualization of a cross layer.**


be approximated [1] . Hence, we introduce a deep network next to

complement the modeling of the inherent distribution in the data.


**3.3** **Deep Network**


The _𝑙_ [th] deep layer’s formula is given by h _𝑙_ +1 = _𝑓_ ( _𝑊𝑙_ h _𝑙_ + b _𝑙_ ), where
h _𝑙_ ∈ R _[𝑑][𝑙]_ _,_ h _𝑙_ +1 ∈ R _[𝑑][𝑙]_ [+][1], respectively, are the input and output of the
_𝑙_ -th deep layer; _𝑊𝑙_ ∈ R _[𝑑][𝑙]_ [×] _[𝑑][𝑙]_ [+][1] is the weight matrix and b _𝑙_ ∈ R _[𝑑][𝑙]_ [+][1]
is the bias vector; _𝑓_ (·) is an elementwise activation function and we

set it to be ReLU; any other activation functions are also suitable.


**3.4** **Deep and Cross Combination**


We seek structures to combine the cross network and deep network.

Recent literature adopted two structures: stacked and parallel. In

practice, we have found that which architecture works better is

data dependent. Hence, we present both structures:
**Stacked Structure (Figure 1a):** The input x0 is fed to the cross

network followed by the deep network, and the final layer is given
by xfinal = h _𝐿𝑑_ _,_ h0 = x _𝐿𝑐_, which models the data as _𝑓_ deep ◦ _𝑓_ cross.
**Parallel Structure (Figure 1b):** The input x0 is fed in parallel
to both the cross and deep networks; then, the outputs x _𝐿𝑐_ and h _𝐿𝑑_
are concatenated to create the final output layer xfinal = [x _𝐿𝑐_ ; h _𝐿𝑑_ ].
This structure models the data as _𝑓_ cross + _𝑓_ deep.
In the end, the prediction ^ _𝑦𝑖_ is computed as: ^ _𝑦𝑖_ = _𝜎_ (wlogit [⊤] [x][final][)][,]
where wlogit is the weight vector for the logit, and _𝜎_ ( _𝑥_ ) = 1/(1 +
exp(− _𝑥_ )). For the final loss, we use the Log Loss that is commonly

used for learning to rank systems especially with a binary label

(e.g., click). Note that DCN-V2 itself is both prediction-task and

loss-function agnostic.



∥ _𝑊𝑙_ ∥ [2] 2 _[,]_

_𝑙_



loss = − [1]

_𝑁_



_𝑁_
∑︁



∑︁ ∑︁

_𝑦𝑖_ log( _𝑦_ ^ _𝑖_ ) + (1 − _𝑦𝑖_ ) log(1 − _𝑦_ ^ _𝑖_ ) + _𝜆_

_𝑖_ =1 _𝑙_



where _𝑦_ ^ _𝑖_ ’s are predictions; _𝑦𝑖_ ’s are the true labels; _𝑁_ is the total

number of inputs; and _𝜆_ is the _𝐿_ 2 regularization parameter.


**3.5** **Cost-Effective Mixture of Low-Rank DCN**


In real production models, the model capacity is often constrained

by limited serving resources and strict latency requirements. It is

often the case that we have to seek methods to reduce cost while

maintaining the accuracy. Low-rank techniques [12] are widely

used [5, 9, 14, 20, 51, 52] to reduce the computational cost. It approximates a dense matrix _𝑀_ ∈ R _[𝑑]_ [×] _[𝑑]_ by two tall and skinny matrices
_𝑈,𝑉_ ∈ R _[𝑑]_ [×] _[𝑟]_ . When _𝑟_ ≤ _𝑑_ /2, the cost will be reduced. However,


1Any function with certain smoothness assumptions can be well-approximated by

polynomials. In fact, we’ve observed in our experiments that cross network alone was

able to achieve similar performance as traditional deep networks.



3


they are most effective when the matrix shows a large gap in sin
gular values or a fast spectrum decay. In many settings, we indeed

observe that the learned matrix is numerically low-rank in practice.

Fig. 3a shows the singular decay pattern of the learned matrix

_𝑊_ in DCN-V2 (see Eq. (1)) from a production model. Compared to

the initial matrix, the learned matrix shows a much faster spectrum

decay pattern. Let’s define the numerical rank _𝑅𝑇_ with tolerance
T to be argmin _𝑘_ ( _𝜎𝑘_ _<_ _𝑇_ - _𝜎_ 1), where _𝜎_ 1 ≥ _𝜎_ 2 ≥ _, . . .,_ ≥ _𝜎𝑛_ are

the singular values. Then, _𝑅𝑇_ means majority of the mass up to

tolerance _𝑇_, is preserved in the top _𝑘_ singular values. In the field

of machine learning and deep learning, a model could still work

surprisingly well with a reasonably high tolerance _𝑇_ [2] .








|Output<br>Gatings +<br>Gk(x) x<br>G1(x) x<br>Expert 1 Expert 2 … Expert k<br>E1(x) E2(x) Ek(x)<br>Input x|Col2|Col3|
|---|---|---|
|**Input x**<br>**Expert 1**<br>**E1**(**x**)<br>**Expert 2**<br>**Expert k**<br>**E2**(**x**)<br>**Ek**(**x**)<br>…<br>x<br>x<br>**G1**(**x**)<br>**Gk**(**x**)<br>+<br>**Output**<br>**Gatings**|**Input x**|**Input x**|
|**Input x**<br>**Expert 1**<br>**E1**(**x**)<br>**Expert 2**<br>**Expert k**<br>**E2**(**x**)<br>**Ek**(**x**)<br>…<br>x<br>x<br>**G1**(**x**)<br>**Gk**(**x**)<br>+<br>**Output**<br>**Gatings**|**Input x**||



**(a) Singular Values**



**(b) Mixture of Low-rank Experts**



where _𝐾_ is the number of experts; _𝐺𝑖_ (·) : R _[𝑑]_ ↦→ R is the gating
function, common sigmoid or softmax; _𝐸𝑖_ (·) : R _[𝑑]_ ↦→ R _[𝑑]_ is the _𝑖_ [th]

expert in learning feature crosses. _𝐺_ (·) dynamically weights each
expert for input x, and when _𝐺_ (·) ≡ 1, Eq (3) falls back to Eq (2).

Interpretation 2 inspires us to leverage the low-dimensional

nature of the projected space. Instead of immediately projecting
back from dimension _𝑑_ [′] to _𝑑_ ( _𝑑_ [′] ≪ _𝑑_ ), we further apply nonlinear

transformations in the projected space to refine the representation

[11].

               -                _𝐸𝑖_ (x _𝑙_ ) = x0 ⊙ _𝑈𝑙_ _[𝑖]_ [·] _[ 𝑔]_ [�] _[𝐶]_ _𝑙_ _[𝑖]_ [·] _[ 𝑔]_ [�] _[𝑉]_ _𝑙_ _[𝑖]_ [⊤] x _𝑙_ �� + b _𝑙_ (4)


where _𝑔_ (·) represents any nonlinear activation function.
**Discussions.** This section aims to make effective use of the fixed

memory/time budget to learn meaningful feature crosses. From

Eqs (1)–(4), each formula represents a strictly larger function class

assuming a fixed #params.

Different from many model compression techniques where the

compression is conducted post-training, our model imposes the

structure prior to training and jointly learn the associated param
eters with the rest of the parameters. Due to that, the cross layer

is an integral part of the nonlinear system _𝑓_ (x) = _𝑓𝑘_ ( _𝑊𝑘_ ) ◦· · · ◦

[�]
_𝑓_ 1 ( _𝑊_ 1) [�] (x), where ( _𝑓𝑖_ +1 ◦ _𝑓𝑖_ )(·) - _𝑓𝑖_ +1 ( _𝑓𝑖_ (·)). Hence, the training

dynamics of the overall system might be affected, and it would be

interesting to see how the global statistics, such as Jacobian and

Hession matrices of _𝑓_ (x), are affected. We leave such investigations

to future work.


**3.6** **Complexity Analysis**


Let _𝑑_ denote the embedding size, _𝐿𝑐_ denote the number of cross

layers, _𝐾_ denote the number of low-rank DCN experts. Further, for

simplicity, we assume each expert has the same smaller dimension

_𝑟_ (upper bound on the rank). The time and space complexity for
the cross network is _𝑂_ ( _𝑑_ [2] _𝐿𝑐_ ), and for mixture of low-rank DCN
(DCN-Mix) it’s efficient when _𝑟𝐾_ ≪ _𝑑_ with _𝑂_ (2 _𝑑𝑟𝐾𝐿𝑐_ ).


**4** **MODEL ANALYSIS**


This section analyzes DCN-V2 from polynomial approximation

point of view, and makes connections to related work. We adopt

the notations from [50].
**Notations.** Let the embedding vector x = [x1; x2; _. . ._ ; x _𝑘_ ] =

[ _𝑥_ 1 _,𝑥_ 2 _, . . .,𝑥𝑑_ ] ∈ R _[𝑑]_ be a column vector, where x _𝑖_ ∈ R _[𝑒][𝑖]_ represents

the _𝑖_ -th feature embedding, and _𝑥𝑖_ represents the _𝑖_ -th element in
x. Let multi-index _𝜶_ = [ _𝛼_ 1 _,_ - · · _, 𝛼𝑑_ ] ∈ N _[𝑑]_ and | _𝜶_ | = [�] _[𝑑]_ _𝑖_ =1 _[𝛼][𝑖]_ [.]
_𝐶𝑎_ _[𝑏]_ - �y ∈{1 _,_ - · · _,𝑎_ } _[𝑏]_ [��] ∀ _𝑖_ _<_ _𝑗,𝑦𝑖_ _> 𝑦_ _𝑗_ �. Let 1 be a vector of all

1’s, and _𝐼_ be an identity matrix. We use capital letters for matrices,

bold lower-case letters for vectors, and normal lower-case letters

for scalars.


**4.1** **Polynomial Approximation**


We analyze DCN-V2 from two perspectives of polynomial approxi
mation — 1) Considering each element (bit) _𝑥𝑖_ as a unit, and analyzes

interactions among the elements (Theorem 4.1); and 2) Consider
ing each feature embedding x _𝑖_ as a unit, and only analyzes the

feature-wise interactions (Theorem 4.2 ) (proofs in Appendix).


Theorem 4.1 (Bitwise). _Assume_ _the_ _input_ _to_ _an 𝑙-layer_ _cross_
_network be_ x ∈ R _[𝑑]_ _, the output be_ _𝑓𝑙_ (x) = 1 [⊤] x _[𝑙]_ _, and the 𝑖_ _[th]_ _layer_



**Figure** **3:** **Left:** **Singular** **value** **decay** **of** **the** **learned** **DCN-**
**V2** **weight** **matrix.** **The** **singular** **values** **are** **normalized** **and**
1 = _𝜎_ 1 ≥ _𝜎_ 2 ≥ _. . ._ ≥ _𝜎𝑘_ **.** + **represents the randomly initialized**
**truncated normal matrix;** × **represents the final learned ma-**
**trix. Right: Visualization of mixture of low-rank cross layer.**


Hence, it is well-motivated to impose a low-rank structure on

_𝑊_ . Eq (2) shows the resulting ( _𝑙_ + 1)-th low-rank cross layer


x _𝑙_ +1 = x0 ⊙       - _𝑈𝑙_       - _𝑉𝑙_ ⊤ [x] _[𝑖]_       - + b _𝑙_       - + x _𝑖_ (2)


where _𝑈𝑙_ _,𝑉𝑙_ ∈ R _[𝑑]_ [×] _[𝑟]_ and _𝑟_ ≪ _𝑑_ . Eq (2) has two _interpretations_ : 1)
we learn feature crosses in a subspace; 2) we project the input x

to lower-dimensional R _[𝑟]_, and then project it back to R _[𝑑]_ . The two

interpretations have inspired the following two model improve
ments.

Interpretation 1 inspires us to adopt the idea from Mixture-of
Experts (MoE) [10, 19, 30, 45]. MoE-based models consist of two

components: experts (typically a small network) and gating (a func
tion of inputs). In our case, instead of relying on one single expert

(Eq (2)) to learn feature crosses, we leverage multiple such experts,

each learning feature interactions in a different subspaces, and

adaptively combine the learned crosses using a gating mechanism

that depends on input x. The resulting mixture of low-rank cross

layer formulation is shown in Eq. (3) and depicted in Figure 3b.



∑︁ _𝐾_
x _𝑙_ +1 =



_𝑖_ =1 _[𝐺][𝑖]_ [(][x] _[𝑙]_ [)] _[𝐸][𝑖]_ [(][x] _[𝑙]_ [) +][ x] _[𝑙]_



(3)
_𝐸𝑖_ (x _𝑙_ ) = x0 ⊙ - _𝑈𝑙_ _[𝑖]_ - _𝑉𝑙𝑖_ ⊤x _𝑙_ - + b _𝑙_ 


2This is very different from the filed of scientific computing ( _e.g._, solving linear systems),

where the approximation accuracy need to be very high. For problems such as CTR

prediction, some errors could introduce regularization effect to the model.



4


_is_ _defined_ _as_ x _[𝑖]_ = x ⊙ _𝑊_ [(] _[𝑖]_ [−][1][)] x _[𝑖]_ [−][1] + x _[𝑖]_ [−][1] _._ _Then,_ _the_ _multivariate_
_polynomial 𝑓𝑙_ (x) _reproduces polynomials in the following class:_

�∑︁ - [(] [)] [(] _[𝑙]_ [)] [�] _[𝛼]_ _[𝛼]_ _[𝛼]_ _𝑑_ 


**xDeepFM.** The _ℎ_ -th feature map at the _𝑘_ -th layer is given by:



∑︁ _𝑚_

_𝑗_ =1 _[𝑤]_ _𝑖𝑗_ _[𝑘,ℎ]_ [(][x] _𝑖,_ _[𝑘]_ ∗ [−][1] ⊙ x _𝑗_ )



The _ℎ_ -th feature map at the 1st layer is equivalent to 1-layer DCN
V2 (Eq. (1) without residual term).


∑︁ _𝑘_
x _ℎ,_ [1] ∗ [=] [[] _[𝐼, 𝐼,]_ [ · · ·] _[, 𝐼]_ [] (][x][ ⊙(] _[𝑊]_ [x][))] [=] _𝑖_ =1 [x] _[𝑖]_ [⊙(] _[𝑊][𝑖,]_ [:][x][)]


where the ( _𝑖, 𝑗_ )-th block _𝑊𝑖,𝑗_ = _𝑤𝑖𝑗_ - _𝐼_, and _𝑊𝑖,_ : - [ _𝑊𝑖,_ 1 _, . . .,𝑊𝑖,𝑘_ ].
**AutoInt.** The interaction layer of AutoInt adopted the multi
head self-attention mechanism. For simplicity, we assume a single

head is used in AutoInt; multi-head case could be compared sum
marily using concatenated cross layers.

From a high-level view, the 1st layer of AutoInt outputs x =
                           
[�x1; �x2; _. . ._ ; �x _𝑘_ ], where �x _𝑖_ encodes all the 2nd-order feature interactions with the i-th feature. Then, x is fed to the 2nd layer to learn
                 higher-order interactions. This is the same as DCN-V2.

From a low-level view (ignoring the residual terms),



∑︁ _𝑘_ −1
x _ℎ,_ _[𝑘]_ ∗ [=] _𝑖_ =1




    _𝑐𝜶_ _𝑊_ [(][1][)] _, . . .,𝑊_ [(] _[𝑙]_ [)] [�] _𝑥_ 1 _[𝛼]_ [1] _[𝑥]_ 2 _[𝛼]_ [2] _[. . . 𝑥]_ _𝑑_ _[𝛼][𝑑]_
_𝜶_




           0 ≤| _𝜶_ | ≤ _𝑙_ +1 _, 𝜶_ ∈ N _𝑑_ _,_
����



_where_ _𝑐𝜶_ = [�] j∈ _𝐶𝑙_ [|] _[𝜶]_ [|−][1]



�i∈ _𝑃𝜶_ - _𝑘_ | _𝜶_ =1|−1 _𝑤𝑖_ [(] _𝑘_ _[𝑗]_ _𝑖_ _[𝑘]_ _𝑘_ [)] +1 _[,]_ _[𝑤]_ _𝑖𝑗_ [(] _[𝑘]_ [)] _is_ _the_ ( _𝑖, 𝑗_ ) _[th]_



_element of matrix 𝑊_ [(] _[𝑘]_ [)] _, and 𝑃𝜶_ = _Permutations_ (∪ _𝑖_ { _𝑖, . . .,𝑖_

**�** **�**
����
_𝛼𝑖_ _times_

0}) _._



| _𝛼𝑖_ ≠



Theorem 4.2 (feature-wise). _With the same setting as in Theo-_
_rem 4.1, we further assume input_ x = [x1; _. . ._ ; x _𝑘_ ] _contains 𝑘_ _feature_
_embeddings and consider each_ x _𝑖_ _as a unit. Then, the output_ x _[𝑙]_ _of an_
_𝑙-layer cross network creates all the feature interactions up to order_
_𝑙_ + 1 _. Specifically, for features with their (repeated) indices in 𝐼_ _, let_
_𝑃𝐼_ = _𝑃𝑒𝑟𝑚𝑢𝑡𝑎𝑡𝑖𝑜𝑛𝑠_ ( _𝐼_ ) _, then their order-𝑝_ _interaction is given by:_

∑︁ ∑︁   - [(] _[𝑗]_ [)]   - [(] _[𝑗][𝑘]_ [)] ��



∑︁




- _𝑗_ [exp][ �] [⟨] _[𝑊]_ q [x] _𝑖_ _[,𝑊]_ k [x] _𝑗_ [⟩][�] [(] _[𝑊]_ [v][x] _[𝑗]_ [)]








    -    - ��
x _𝑖_ 1 ⊙ _𝑊𝑖_ [(] 1 _[𝑗]_ _,𝑖_ [1] 2 [)] [x] _[𝑖]_ [2] [⊙] _[. . .]_ [ ⊙] _𝑊𝑖𝑘_ [(] _[𝑗]_ _,𝑖_ _[𝑘]_ _𝑘_ [)] +1 [x] _[𝑖][𝑙]_ [+][1]



x _𝑖_ = _𝑅𝑒𝐿𝑈_




i∈ _𝑃𝐼_



j∈ _𝐶𝑝_ _[𝑝]_ [−][1]



�∑︁ _𝑘_



exp [�] ⟨ _𝑊_ qx _𝑖,𝑊_ kx _𝑗_ ⟩ [�]
_𝑗_ =1 - _[𝑊]_ _[,𝑊]_



From both bitwise and feature-wise perspectives, the cross net
work is able to create all the feature interactions up to order _𝑙_ + 1

for an _𝑙_ -layered cross network. Compared to DCN-V, DCN-V2 char
acterizes the same polynomial class with more parameters and is

more expressive. Moreover, the feature interactions in DCN-V2 is

more expressive and can be viewed both bitwise and feature-wise,

whereas in DCN it is only bitwise [26, 46, 50].


**4.2** **Connections to Related Work**


We study the connections between DCN-V2 and other SOTA fea
ture interaction learning methods; we only focus on the feature

interaction component of each model and ignore the DNN compo
nent. For comparison purposes, we assume the feature embeddings

are of equal size _𝑒_ .

**DCN.** Our proposed model was largely inspired from DCN [50].
Let’s take the efficient projection view of DCN [50], _i.e._, it implicitly

generates all the pairwise crosses and then projects it to a lower
dimensional space; DCN-V2 is similar with a different projection

structure.



= _𝑅𝑒𝐿𝑈_ [�∑︁] _[𝑘]_ _𝑗_ =1 [softmax][(][x] _𝑖_ [⊤] _𝑊_ [�] x _𝑗_ ) _𝑊_ vx _𝑗_ 










w1 0 _..._ 0
0 w2 _..._ 0
_..._ _..._ _..._ _..._
0 0 _..._ w _𝑑_







x [⊤] DCN [=][ x][pairs]




- w 0 _..._ 0
0 w _..._ 0
_..._ _..._ _..._ _..._
0 0 _..._ w



_,_ x [⊤] DCN-V2 [=][ x][pairs]



where xpairs = [ _𝑥𝑖𝑥_ ˜ _𝑗_ ] ∀ _𝑖,𝑗_ contains all the _𝑑_ [2] pairwise interactions
between x0 and ˜x; w ∈ R _[𝑑]_ is the weight vector in DCN-V; w _𝑖_ ∈ R _[𝑑]_

is the _𝑖_ [th] column of the weight matrix in DCN-V2 (Eq.(1)).

**DLRM and DeepFM.** Both are essentially 2nd-order FM with
out the DNN component (ignoring small differences). Hence, we

simplify our analysis and compare with FM which has formula
x [⊤] _𝜷_ + [�] _𝑖<_ _𝑗_ _[𝑤]_ _𝑖𝑗_ [⟨][x] _𝑖_ _[,]_ [ x] _𝑗_ [⟩][. This is equivalent to 1-layer DCN-V2 (Eq.]
(1) without residual term) with a structured weight matrix.



where ⟨· _,_ ·⟩ represents inner (dot) product, and _𝑊_ [�] = _𝑊_ q _𝑊_ k. While
in DCN-V2,


∑︁ _𝑘_
x _𝑖_ = [=][ x] _[𝑖]_ [⊙(] _[𝑊][𝑖,]_ [:][x][)] (5)

    - _𝑗_ =1 [x] _[𝑖]_ [⊙(] _[𝑊][𝑖,𝑗]_ [x] _[𝑗]_ [)]


where _𝑊𝑖,𝑗_ represents the ( _𝑖, 𝑗_ )-th block of _𝑊_ . It is clear that the

difference lies in how we model the feature interactions. AutoInt

claims the non-linearity was from ReLU(·); we consider each summation term to also contribute. Differently, DCN-V2 used x _𝑖_ ⊙
_𝑊𝑖,𝑗_ x _𝑗_ .
**PNN.** The inner-product version (IPNN) is similar to FM. For

the outer-product version (OPNN), it first explicitly creates all the
_𝑑_ [2] pairwise interactions, and then projects them to a lower dimensional space _𝑑_ [′] using a _𝑑_ [′] by _𝑑_ [2] dense matrix. Differently, DCN-V2

implicitly creates the interactions using a structured matrix.


**5** **RESEARCH QUESTIONS**


We are interested to seek answers for these following research

questions:


**RQ1** When would feature interaction learning methods become

more efficient than ReLU-based DNNs?

**RQ2** How does the feature-interaction component of each baseline

perform without integrating with DNN?

**RQ3** How does the proposed mDCN approaches compare to the

baselines? Could we achieve healthier trade-off between

model accuracy and cost through mDCN and the mixture of

low-rank DCN?

**RQ4** How does the settings in mDCN affect model quality?
**RQ5** Is mDCN capturing important feature crosses? Does the

model provide good understandability?


Throughout the paper, “CrossNet" or “CN" represents the cross

network; suffix “Mix" denotes the mixture of low-rank version.







⊙ ���

 






+








_𝜷_ 1
_𝜷_ 2
_..._
_𝜷𝑘_



���




0 _𝑤_ 12 _𝐼_ ··· _𝑤_ 1 _𝑘_ _𝐼_
0 0 ··· _𝑤_ 2 _𝑘_ _𝐼_
_..._ _..._ _..._ _..._
0 0 ··· 0




- xx12
_..._
x _𝑘_







1 [⊤] [��]

  
  



- xx12
_..._
x _𝑘_







���




5


**6** **EMPIRICAL UNDERSTANDING OF**
**FEATURE CROSSING TECHNIQUES (RQ1)**


Many recent works [1, 6, 13, 26, 34, 35, 50] proposed to model

explicit feature crosses that couldn’t be learned efficiently from tra
ditional neural networks. However, most works only studied public

datasets with unknown cross patterns and noisy data; few work has

studied in a clean setting with known ground-truth models. Hence,

it’s important to understand : 1) in which cases would traditional

neural nets become inefficient; 2) the role of each component in the

cross network of DCN-V2.

We use the cross network in DCN models to represent those fea
ture cross methods and compare with ReLUs, which are commonly

used in industrial recommender systems. To simplify experiments

and ease understanding, we assume each feature _𝑥𝑖_ is of dimension
one, and monomial _𝑥_ 1 _[𝛼]_ [1] _[𝑥]_ 2 _[𝛼]_ [2] [· · ·] _[𝑥]_ _𝑑_ _[𝛼][𝑑]_ represents a | _𝜶_ |-order interac
tion between features.

**Performance with increasing difficulty.** Consider only 2ndorder feature crosses and let the ground-truth model be _𝑓_ (x) =
�| _𝜶_ |=2 _[𝑤]_ _𝜶_ _[𝑥]_ 1 _[𝛼]_ [1] _[𝑥]_ 2 _[𝛼]_ [2] _[. . . 𝑥]_ _𝑑_ _[𝛼][𝑑]_ [. Then, the difficulty of learning] _[ 𝑓]_ [(][x][)] [de-]
pends on: 1) sparsity ( _𝑤𝜶_ = 0), the number of crosses, and 2) similarity of the cross patterns (characterized by Var( _𝑤𝜶_ )), meaning

a change in one feature would simultaneously affect most feature

crosses by similar amount. We create synthetic datasets with in
creasing difficulty in Eq. (6).


_𝑓_ 1 (x) = _𝑥_ 1 [2] [+] _[ 𝑥]_ [1] _[𝑥]_ [2][ +] _[ 𝑥]_ [3] _[𝑥]_ [1][ +] _[ 𝑥]_ [4] _[𝑥]_ [1]



_𝑓_ 2 (x) = _𝑥_ 1 [2] [+][ 0] _[.]_ [1] _[𝑥]_ [1] _[𝑥]_ [2][ +] _[ 𝑥]_ [2] _[𝑥]_ [3][ +][ 0] _[.]_ [1] _[𝑥]_ 3 [2]



(6)



layers, and stabilizes the model when redundant crosses are intro
duced. This is particularly important for real-world applications

with unknown cross patterns.

Fig. 4 also reveals the limited expressiveness of DCN in modeling

complicated cross patterns.


**Figure** **4:** **Homogeneous** **polynomial** **fitting** **of** **order** **3** **and**
**4.** _𝑥_ **-axis represents the number of layers used;** _𝑦_ **-axis repre-**
**sents** **RMSE** **(the** **lower** **the** **better).** **In** **the** **legend,** **the** **top** **3**
**models are DCN-V2 with different component(s) included.**


**Performance** **with** **increasing** **layer** **depth.** We now study

scenarios closer to real-world settings, where the cross terms are

of a combined order.


∑︁
_𝑓_ (x) =x [⊤] w + _𝑤𝜶_ _𝑥_ 1 _[𝛼]_ [1] _[𝑥]_ 2 _[𝛼]_ [2]  - · · _𝑥𝑑_ _[𝛼][𝑑]_ + 0 _._ 1 sin(2x [⊤] w _𝑠_ + 0 _._ 1) + 0 _._ 01 _𝜖_

_𝜶_ ∈ _𝑆_


where the randomly chosen set _𝑆_ = _𝑆_ 2 ∪ _𝑆_ 3 ∪ _𝑆_ 4, | _𝑆_ 2| = 20 _,_ | _𝑆_ 3| =
10 _,_ | _𝑆_ 4| = 5, and ∀ _𝜶_ ∈ _𝑆𝑖,_ | _𝜶_ | = _𝑖_ ; sine introduces perturbations

and _𝜖_ represents Gaussian noises.

Table 2 reports the mean RMSE out of 5 runs. With the increase of

layer depth, CN-M was able to capture higher-order feature crosses

in the data, resulting in improved performance. Thanks to the bias

and residual terms, the performance didn’t degrade beyond layer 3,

where redundant feature interactions were introduced.


**Table 2: Combined-order (1 - 4) Polynomial Fitting.**

|#Layers|1 2 3 4 5|
|---|---|
|DCN-V2<br>DNN|1.43E-01<br>2.89E-02<br>**9.82E-03**<br>9.87E-03<br>9.92E-03<br>1.32E-01<br>1.03E-01<br>1.03E-01<br>1.09E-01<br>1.05E-01|



To summarize, ReLUs are inefficient in capturing explicit feature

crosses (multiplicative relations) even with a deeper and larger net
work. This is well aligned with previous studies [1]. The accuracy

considerably degrades when the cross patterns become more com
plicated. DCN accurately captures simple cross patterns but fails

at more complicated ones. DCN-V2, on the other hand, remains

accurate and efficient for complicated cross patterns.


**7** **EXPERIMENTAL RESULTS (RQ2 - RQ5)**


This section empirically verifies the effectiveness of DCN-V2 in

feature interaction learning across 3 datasets and 2 platforms, com
pared with SOTA. In light of recent concerns about poor repro
ducibility of published results [8, 33, 38], we conducted a fair and

comprehensive experimental study with extensive hyper-parameter

search to properly tune all the baselines and proposed approaches.

In addition, for each optimal setup, we train 5 models with different

random initialization, and report the mean and standard deviation.



∑︁
_𝑓_ 3 (x) =




[x][ ∈] [R][100] _[,]_ [ |] _[𝑆]_ [|] [=][ 100]
( _𝑖,𝑗_ ) ∈ _𝑆_ _[𝑤][𝑖𝑗]_ _[𝑥][𝑖][𝑥]_ _[𝑗]_ _[,]_



where set _𝑆_ and weights _𝑤𝑖𝑗_ are randomly assigned, and _𝑥𝑖_ ’s are

uniformly sampled from interval [-1, 1].

Table 1 reports mean RMSE out of 5 runs and the model size.

When the cross patterns are simple ( _𝑓_ 1), both DCN-V2 and DCN are

efficient. When the patterns become more complicated ( _𝑓_ 3), DCN
V2 remains accurate while DCN degrades. DNN’s performance

remains poor even with a wider and deeper structure (layer sizes

[200, 200] for _𝑓_ 1 and _𝑓_ 2, [1024, 512, 256] for _𝑓_ 3). This suggests the

inefficiency of DNN in modeling monomial patterns.


**Table 1: RMSE and Model Size (# Parameters) for Polynomial**
**Fitting of Increasing Difficulty.**

|Col1|DCN (1Layer)<br>RMSE Size|DCN-V2 (1Layer)<br>RMSE Size|DNN (1Layer)<br>RMSE Size|DNN (large)<br>RMSE Size|
|---|---|---|---|---|
|_𝑓_1<br>_𝑓_2<br>_𝑓_3|8.9E-13<br>12<br>1.0E-01<br>9<br>2.6E+00<br>300|**5.1E-13**<br>24<br>**4.5E-15**<br>15<br>**6.7E-07**<br>10K|2.7E-2<br>24<br>3.0E-2<br>15<br>2.7E-1<br>10K|4.7E-3<br>41K<br>1.4E-3<br>41K<br>7.8E-2<br>758K|



**Role of each component.** We also conducted ablation studies

on homogeneous polynomials of order 3 and 4, respectively. For
each order, we randomly selected 20 cross terms from x ∈ R [50] .

Figure 4 shows the change in mean RMSE with layer depth.

Clearly, x0 ⊙( _𝑊_ x _𝑖_ ) models order- _𝑑_ crosses at layer _𝑑_ -1, which

is verified by that the best performance for order-3 polynomial is

achieved at layer 2 (similar for order-4). At other layers, however,

the performance significantly degrades. This is where the bias and

residual terms are helpful — they create and maintain all the crosses

up to the highest order. This reduces the performance gap between



6


Section 7.2 studies the performance of the feature-cross learning

components ( **RQ2** ) between baselines _without_ integrating with

DNN ReLU layers (similar to [26, 46]); only sparse features are

considered for a clean comparison. Section 7.3 compares DCN-V2

with all the baselines comprehensively ( **RQ3** ). Section 7.5 evaluates

the influence of hyper-parameters on the performance of DCN
V2 ( **RQ4** ). Section 7.6 focuses on model understanding ( **RQ5** ) of

whether we are indeed discovering meaningful feature crosses with

DCN-V2.


**7.1** **Experiment Setup**


This section describes the experiment setup, including training

datasets, baseline approaches, and details of the hyper-parameter

search and training process.


_7.1.1_ _Datasets._ Table 3 lists the statistics of each dataset:

|Col1|Table 3: Datasets.|
|---|---|
|**Data**|# Examples<br># Features<br>Vocab Size|
|Criteo<br>45M<br>39<br>2.3M<br>MovieLen-1M<br>740k<br>7<br>3.5k<br>Production<br>_>_ 100B<br>NA<br>NA|Criteo<br>45M<br>39<br>2.3M<br>MovieLen-1M<br>740k<br>7<br>3.5k<br>Production<br>_>_ 100B<br>NA<br>NA|



**Criteo** [3] **.** The most popular click-through-rate (CTR) prediction

benchmark dataset contains user logs over a period of 7 days. We

follow [46, 50] and use first 6 days for training, and randomly split

the last day’s data into validation and test set equally. We log
normalize (log( _𝑥_ + 4) for feature-2 and log( _𝑥_ + 1) for others) the

13 continuous features and embed the remaining 26 categorical

features.

**MovieLen-1M** [4] **.** The most popular dataset for recommendation
systems research. Each training example includes a ⟨user-features,

movie-features, rating⟩ triplet. Similar to AutoInt [46], we formal
ize the task as a regression problem. All the ratings for 1s and 2s are

normalized to be 0s; 4s and 5s to be 1s; and rating 3s are removed.

6 non-multivalent categorical features are used and embedded. The

data is randomly split into 80% for training, 10% for validation and

10% for testing.


_7.1.2_ _Baselines._ We compare our proposed approaches with 6

SOTA feature interaction learning algorithms. A brief comparison

between the approaches is highlighted in Table 4.


_7.1.3_ _Implementation Details._ All the baselines and our approaches

are implemented in TensorFlow v1. For a fair comparison, all the

implementations were identical across all the models except for the

feature interaction component [5] .

**Embeddings.** All the baselines require each feature’s embedding

size to be the same except for DNN and DCN. Hence, we fixed it to

1
be Avg [��] vocab [6][ · (][vocab cardinality][)] 4 [�] (39 for Criteo and 30 for
Movielen-1M) for all the models [6] .


3http://labs.criteo.com/2014/02/kaggle-display-advertising-challenge-dataset

4https://grouplens.org/datasets/movielens

[5We adopted implementation from https://github.com/Leavingseason/xDeepFM, https:](https://github.com/Leavingseason/xDeepFM)

[//github.com/facebookresearch/dlrm and https://github.com/shenweichen/DeepCTR](https://github.com/facebookresearch/dlrm)

6This formula is a rule-of-thumb number that is widely used [50], also see [https:](https://developers.googleblog.com/2017/11/introducing-tensorflow-feature-columns.html)

[//developers.googleblog.com/2017/11/introducing-tensorflow-feature-columns.html](https://developers.googleblog.com/2017/11/introducing-tensorflow-feature-columns.html)



**Table 4: High-level comparison between models. Assuming**
**the** **input** x0 = [v1; _. . ._ ; v _𝑘_ ] **contains** _𝑘_ **feature** **embeddings**
**that** **each** **represented** **as** v _𝑖_ **.** ⊕ **denotes** **concatenation;** ⊗ **de-**
**notes outer-product;** ⊙ **denotes Hadamard-product.** _𝑓𝑖_ (·) **rep-**
**resents implicit feature interactions,** _**i.e.,**_ **ReLU layers. In the**
**last column, the ‘+’ sign is on the logit level.**

|Model Explicit Interactions (𝑓𝑒) Final<br>Objective<br>Order (Simplified) Key Formula|Explicit Interactions (𝑓𝑒)|Col3|
|---|---|---|
|**Model**<br>Explicit Interactions (_𝑓𝑒_)<br>Final<br>Objective<br>Order<br>(Simplifed) Key Formula|Order<br>(Simplifed) Key Formula|Order<br>(Simplifed) Key Formula|
|PNN [35]<br>DeepFM [13]<br>DLRM [34]<br>DCN [50]<br>xDeepFM [26]<br>AutoInt [46]|2<br>x_𝑜_= [v⊤<br>_𝑖_v_𝑗_| ∀_𝑖, 𝑗_] (IPNN)<br>x_𝑜_= [vec(v_𝑖_⊗v_𝑗_) | ∀_𝑖, 𝑗_] (OPNN)<br>2<br>x_𝑜_= [v⊤<br>_𝑖_v_𝑗_| ∀_𝑖, 𝑗_]<br>2<br>x_𝑜_= [v⊤<br>_𝑖_v_𝑗_| ∀_𝑖, 𝑗_]<br>≥2<br>x_𝑖_+1 = x0 ⊗x_𝑖_w_𝑖_<br>≥2<br>v_𝑘_<br>_ℎ_= Í<br>_𝑖,𝑗𝑤𝑘ℎ_<br>_𝑖𝑗_(v_𝑘_−1<br>_𝑖_<br>⊙v_𝑗_)<br>NA<br>ev_𝑖_=_ 𝑔_<br> Í<br>_𝑗_exp(⟨_𝑊𝑞_v_𝑖,𝑊𝑘_v_𝑗_⟩)_𝑊𝑣_v_𝑗_<br>Í<br>_𝑗_exp(⟨_𝑊𝑞_v_𝑖,𝑊𝑘_v_𝑗_⟩)<br>)<br>|_𝑓𝑖_◦_𝑓𝑒_<br>_𝑓𝑖_+_ 𝑓𝑒_<br>_𝑓𝑖_◦_𝑓𝑒_<br>_𝑓𝑖_+_ 𝑓𝑒_<br>_𝑓𝑖_+_ 𝑓𝑒_<br>_𝑓𝑖_+_ 𝑓𝑒_|
|DCN-V2 (ours)|≥2<br>x_𝑖_= x0 ⊙(_𝑊𝑖_x_𝑖_)|_𝑓𝑖_◦_𝑓𝑒_<br>_𝑓𝑖_+_ 𝑓𝑒_|



**Optimization.** We used Adam [22] with a batch size of 512 (128

for MovieLen). The kernels were initialized with He Normal [15],

and biases to 0; the gradient clipping norm was 10; an exponen
tial moving average with decay 0.9999 to trained parameters was

applied.

**Reproducibility and fair comparisons: hyper-parameters**
**tuning and results reporting.** For all the baselines, we conducted

a coarse-level (larger-range) grid search over the hyper-parameters,

followed by a finer-level (smaller-range) search. To ensure repro
ducibility and mitigate model variance, for each approach and

dataset, we report the mean and stddev out of 5 independent runs

for the best configuration. We describe detailed settings below for

Criteo; and follow a similar process for MovieLens with different

ranges.

We first describe the hyper-parameters shared across the baselines. The learning rate was tuned from 10 [−][4] to 10 [−][1] on a log scale
and then narrowed down to 10 [−][4] to 5 × 10 [−][4] on a linear scale. The

training steps were searched over {150k, 160k, 200k, 250k, 300k}.

The number of hidden layers ranged in {1, 2, 3, 4} with their layer

sizes in {562, 768, 1024}. And the regularization parameter _𝜆_ was in
{0, 3 × 10 [−][5], 10 [−][4] }.

We then describe each model’s own hyper-parameters, where

the search space is designed based on reported setting. For DCN, the

number of cross layers ranged from 1 to 4. For AutoInt, the number

of attention layers was from 2 to 4; the attention embedding size

was in {20, 32, 40}; the number of attention head was from 2 to 3;

and the residual connection was either on or off. For xDeepFM, the

CIN layer size was in {100, 200}, depth in {2, 3, 4}, activation was

identity, computation was either direct or indirect. For DLRM, the

bottom MLP layer sizes and numbers was in {(512,256,64), (256,64)}.

For PNN, we ran for IPNN, OPNN and PNN*, and for the latter two,

the kernel type ranged in {full matrix, vector, number}. For all the
models, the total number of parameters was capped at 1024 [2] × 5

to limit the search space and avoid overly expensive computations.



7


**7.2** **Performance of Feature Interaction**
**Component Alone (RQ2)**


We consider the feature interaction component alone of each model

**without their DNN component** . Moreover, we only consider the

categorical features, as the dense features were processed differently

among baselines. Table 5 shows the results on Criteo dataset. Each

baseline was tuned similarly as in Section 7.1.3. There are two major

observations. 1). Higher-order methods demonstrate a superior

performance over 2nd-order methods. This suggests high-order

crosses are meaningful in this dataset. 2). Among the high-order

methods, cross network achieved the best performance and was

on-par or slightly better compared to DNN.


**Table** **5:** **LogLoss** **(test)** **of** **feature** **interaction** **component** **of**
**each** **model** **(no** **DNN).** **Only** **categorical** **features** **were** **used.**
**In the ‘Setting’ column,** _𝑙_ **stands for number of layers.**






|Col1|Model|LogLoss Best Setting|
|---|---|---|
|2nd|PNN [35]<br>FM|0.4715 ± 4.430e-04<br>OPNN, kernel=matrix<br>0.4736 ± 3.04E-04<br>–|
|_>_2|CIN [26]<br>AutoInt [46]<br>DNN|0.4719 ± 9.41E-04<br>l=3, cinLayerSize=100<br>0.4711 ± 1.62E-04<br>l=2, head=3, attEmbed=40<br>0.4704 ± 1.57E-04<br>l=2, size=1024|
|_>_2|CrossNet<br>CrossNet-Mix|0.4702 ± 3.80E-04<br>l=2<br>**0.4694** ±** 4.35E-04**<br>l=5, expert=4, gate=<br>1<br>1+_𝑒_~~−~~_𝑥_|



**7.3** **Performance of Baselines (RQ3)**


This section compares the performance between DCN-V2 approaches

and the baselines in an end-to-end fashion. Note that the best setting

reported for each model was searched over a **wide-ranged model**
**capacity** **and** **hyper-parameter** **space** including the baselines.
And if two settings performed on-par, we report the **lower-cost**

one. Table 6 shows the best LogLoss and AUC (Area Under the ROC

Curve) on testset for Criteo and MovieLen. For Criteo, a **0.001-level**
**improvement** is considered significant (see [13, 46, 50]). We see

that DCN-V2 consistently outperformed the baselines (including

DNN) and achieved a healthy quality/cost trade-off. It’s also worth

mentioning that the baselines’ performances reported in Table 6

were improved over the numbers reported by previous papers (see

Table 9 in Appendix); however, when integrated with DNN, their

performance gaps are closing up (compared to Table 5) with their

performances on-par and sometimes worse than the ReLU-based

DNN with fine-granular model tuning.

**Best** **Settings.** The optimal hyper-parameters are in Table 6.

For DCN-V2 models, both the ‘stacked’ and ‘parallel’ structures

outperformed all the baselines, while ‘stacked’ worked better on

Criteo and ‘parallel’ worked better on Movielen-1M. On Criteo,

the setting was gate as constant, hard_tanh activation for DCN
Mix; gate as softmax and identity activation for CrossNet. The best

training steps was 150k for all the baselines; learning rate varies

for all the models.

**Model Quality — Comparisons among baselines.** When in
tegrating the feature cross learning component with a DNN, the ad
vantage of higher-order methods is less pronounced, and the perfor
mance gap among all the models are closing up on Criteo (compared



to Table 5). **This suggests the importance of implicit feature**
**interactions and the power of a well-tuned DNN model.**

For 2nd-order methods, DLRM performed inferiorly to DeepFM

although they are both derived from FM. This might be due to

DLRM’s omission of the 1st-order sparse features after the dot
product layer. PNN models 2nd-order crosses more expressively and

delivered better performance on MovieLen-1M; however on Criteo,

its mean LogLoss was driven up by its high standard deviation.

For higher-order methods, xDeepFM, AutoInt and DCN behaved

similarly on Criteo, while on MovieLens xDeepFm showed a high

variance.

DCN-V2 achieved the best performance (0.001 considered to be

significant on Criteo [26, 46, 50]) by explicitly modeling up to 3rd
order crosses beyond those implicit ones from DNN. DCN-Mix, the

mixture of low-rank DCN, efficiently utilized the memory and re
duced the cost by 30% while maintaining the accuracy. Interestingly,

CrossNet alone outperformed DNN on both datasets; we defer more

discussions to Section 7.4.

**Model Quality — Comparisons with DNN.** DNNs are univer
sal approximators and are tough-to-beat baselines when highly
optimized. Hence, we finely tuned DNN along with all the baselines,

and used a larger layer size than those used in literature ( _e.g._, 200 400 in [26, 46]). **To our surprise, DNN performed neck to neck**
**with most baselines and even outperformed certain models.**

Our hypothesis is that those explicit feature crosses from base
lines were not modeled in an **expressive** and **easy-to-optimize**

manner. The former makes its performanc easy to be matched by a

DNN with large capacity. The latter would easily lead to trainability

issues, making the model unstable, hard to identify a good local

optima or to generalize. Hence, when integrated with DNN, the

overall performance is dominated by the DNN component. This

becomes especially true with a large-capacity DNN, which could

already approximate some simple cross patterns.

In terms of expressiveness, consider the 2nd-order methods. PNN

models crosses more expressively than DeepFM and DLRM, which

resulted in its superior performance on MovieLen-1M. This also

explains the inferior performance of DCN compared to DCN-V2.

In terms of trainability, certain models might be inherently more

difficult to train and resulted in unsatisfying performance. Consider

PNN. On MoiveLen-1M, it outperformed DNN, suggesting the ef
fectiveness of those 2nd-order crosses. On Criteo, however, PNN’s

advantage has diminished and the averaged performance was on
par with DNN. This was caused by the instability of PNN. Although

its best run was better than DNN, its high stddev from multiple

trials has driven up the mean loss. xDeepFM also suffers from train
ability issue (see its high stddev on MovieLens). In xDeepFM, each

feature map encodes all the pair-wise crosses while only relies on

a single variable to learn the importance of each cross. In practice,

a single variable is difficult to be learned when jointly trained with

magnitudes more parameters. Then, an improperly learned variable

would lead to noises.

DCN-V2, on the other hand, consistently outperforms DNN. It

successfully leveraged both the explicit and implicit feature inter
actions. We attribute this to the balanced number of parameters

between the cross network and the deep network ( **expressive** ),

as well as the simple structure of cross net which eased the opti
mization ( **easy-to-optimize** ). It’s worth noting that the high-level



8


structure of DCN-V2 shares a similar spirit of the self-attention

mechanism adopted in AutoInt, where each feature embedding at
tends to a weighed combination of other features. The difference is

that during the attention, higher-order interactions were modeled

explicitly in DCN-V2 but implicitly in AutoInt.

**Model Efficiency.** Table 6 also provides details for model size
and FLOPS [7] . The reported setting was properly tuned over the

hyper-parameters of each model and the DNN component. For

most models, the FLOPS is roughly 2x of the #params; for xDeepFM,

however, the FLOPS is one magnitude higher, making it impractical

in industrial-scale applications (also observed in [46]). Note that

for DeepFM and DLRM, we’ve also searched over larger-capacity

models; however, they didn’t deliver better quality. Among all the

methods, DCN-V2 delivers the best performance while remaining

relatively efficient; DCN-Mix further reduced the cost, achieving a

better trade-off between model efficiency and quality.


**7.4** **Can Cross Layers Replace ReLU layers?**


The solid performance of DCN-V2 approaches has inspired us to fur
ther study the efficiency of their cross layers (CrossNet) in learning

explicit high-order feature crosses.

In a realistic setting with resource constraints, we often have to

limit model capacity. Hence, we fixed the model capacity (memory /

# of parameters) at different levels, and compared the performance

between a model with only cross layers (Cross Net), and a ReLU

based DNN. Table 7 reports the best test LogLoss for different

memory constraints. The memory was controlled by varying the

number of cross layers and its rank ({128, 256}), the number of

hidden layers and their sizes. The best performance was achieved

by the cross network (5-layer), suggesting the ground-truth model

could be well-approximated by polynomials. Moreover, the best

performance per memory limit was also achieved by the cross

network, indicating both solid effectiveness and efficiency.

It is well known that ReLU layers are the backbone for various

Neural Nets models including DNN, Recurrent Neural Net (RNN)

[18, 32, 40] and Convolutional Neural Net (CNN) [23, 24, 42]. It is

quite surprising and encouraging to us that we may potentially re
place ReLU layers by Cross Layers entirely for certain applications.

Obviously we need significant more analysis and experiments to

verify the hypothesis. Nonetheless, this is a very interesting pre
liminary study and sheds light for our future explorations on cross

layers.


**7.5** **How the Choice of Hyper-parameters**
**Affect DCN-V2 Model Performance (RQ4)**


This section examines the model performance as a function of

hyper-parameters that include 1) depth of cross layers; 2) matrix

rank of DCN-Mix; 3) number of experts in DCN-Mix.

**Depth** **of** **Cross** **Layers.** By design, the highest feature cross

order captured by the cross net increases with layer depth. Hence,

we constrain ourselves to the full-rank cross layers, and evaluate

the performance change with layer depth

Figure 5a shows the test LogLoss and AUC while increasing layer

depth on the Criteo dataset. We see a steady quality improvement

with a deeper cross network, indicating that it’s able to capture more


7FLOPS is a close estimation of run time, which is subjective to implementation details.



meaningful crosses. The rate of improvement, however, slowed

down when more layers were used. This suggests the contribution

from that of higher-order crosses is less significant than those from

lower-order crosses. We also used a same-sized DNN as a reference.

When there were ≤ 2 layers, DNN outperformed the cross network;

when more layers became available, the cross network started to

close the performance gap and even outperformed DNN. In the

small-layer regime, the cross network could only approximate very

low-order crosses ( _e.g.,_ 1 ∼ 2); in the large-layer regime, those low
order crosses were characterized with more parameters, and those

high-order interactions were started to be captured.


**(a) Layer depth** **(b) Matrix rank**


**Figure 5: Logloss and AUC (test) v.s. depth & matrix rank.**


**Rank of Matrix.** The rank of the weight matrix controls the

number of parameters as well as the portion of low-frequency sig
nals passing through the cross layers. Hence, we study its influence

on model quality. The model is based on a well-performed set
ting with 3 cross layers followed by 3 hidden layers of size 512.
We approximate the dense matrix _𝑊_ in each cross layer by _𝑈𝑉_ [⊤]

where _𝑈,𝑉_ ∈ R _[𝑑]_ [×] _[𝑟]_, and we vary _𝑟_ . We loosely consider the smaller

dimension _𝑟_ to be the rank.

Figure 5b shows the test LogLoss and AUC v.s. matrix’s rank

_𝑟_ on Criteo. When _𝑟_ was as small as 4, the performance was on
par with other baselines. When _𝑟_ was increased from 4 to 64, the

LogLoss decreased almost linearly with _𝑟_ ( _i.e._, model’s improving).

When _𝑟_ was further increased from 64 to full, the improvement

on LogLoss slowed down. We refer to 64 as the _threshold_ _rank_ .

The significant slow down from 64 suggests that the important

signals characterizing feature crosses could be captured in the top
64 singular values.

Our hypothesis for the value of this _threshold rank_ is _𝑂_ ( _𝑘_ ) where
_𝑘_ represents # features (39 for Criteo). Consider the ( _𝑖, 𝑗_ )-th block
of matrix _𝑊_, we can view _𝑊𝑖,𝑗_ = _𝑊𝑖,𝑗_ _[𝐿]_ [+] _[ 𝑊]_ _𝑖,𝑗_ _[𝐻]_ [,] [where] _[ 𝑊]_ _𝑖,𝑗_ _[𝐿]_ [stores]


the dominant signal (low-frequency) and _𝑊_ _[𝐻]_
_𝑖,𝑗_ [stores the rest (high-]

frequency). In the simplest case where _𝑊_ _[𝐿]_ _[𝑐][𝑖𝑗]_ [11][⊤][, the entire]
_𝑖,𝑗_ [=]


matrix _𝑊_ _[𝐿]_ will be of rank _𝑘_ . The effectiveness of this hypothesis

remains to be verified across multiple datasets.

**Number of Experts.** We study how the number of low-rank

experts affects the quality. We’ve observed that 1) best-performed

setting (#expert, gate, matrix activation type) was subjective to

datasets and model architectures; 2) the best-performed model of



9


**Table 6: LogLoss and AUC (test) on Criteo and Movielen-1M. The metrics were averaged over 5 independent runs with their**
**stddev in the parenthesis. In the ‘Best Setting’ column, the left reports DNN setting and the right reports model-specific setting.**
_𝑙_ **denotes layer depth;** _𝑛_ **denotes CIN layer size;** _ℎ_ **and** _𝑒_ **, respectively, denotes #heads and att-embed-size;** _𝐾_ **denotes #experts**
**and** _𝑟_ **denotes total rank.**

|Baseline|Criteo<br>Logloss AUC Params FLOPS Best Setting|MovieLens-1M<br>Logloss AUC Params FLOPS|
|---|---|---|
|PNN<br>DeepFm<br>DLRM<br>xDeepFm<br>AutoInt+<br>DCN<br>DNN|0.4421 (5.8E-4)<br>0.8099 (6.1E-4)<br>3.1M<br>6.1M<br>(3, 1024)<br>OPNN<br>0.4420 (1.4E-4)<br>0.8099 (1.5E-4)<br>1.4M<br>2.8M<br>(2, 768)<br>–<br>0.4427 (3.1E-4)<br>0.8092 (3.1E-4)<br>1.1M<br>2.2M<br>(2, 768)<br>[512,256,64]<br>0.4421 (1.6E-4)<br>0.8099 (1.8E-4)<br>3.7M<br>32M<br>(3, 1024)<br>_𝑙_=2,_ 𝑛_=100<br>0.4420 (5.7E-5)<br>0.8101 (2.6E-5)<br>4.2M<br>8.7M<br>(4, 1024)<br>_𝑙_=2,_ ℎ_=2,_ 𝑒_=40<br>0.4420 (1.6E-4)<br>0.8099 (1.7E-4)<br>2.1M<br>4.2M<br>(2, 1024)<br>_𝑙_=4<br>0.4421 (6.5E-5)<br>0.8098 (5.9E-5)<br>3.2M<br>6.3M<br>(3, 1024)<br>–|0.3182 (1.4E-3)<br>0.8955 (3.3E-4)<br>54K<br>110K<br>0.3202 (1.0E-3)<br>0.8932 (7.7E-4)<br>46K<br>93K<br>0.3245 (1.1E-3)<br>0.8890 (1.1E-3)<br>7.7K<br>16K<br>0.3251 (4.3E-3)<br>0.8923 (8.6E-4)<br>160K<br>990K<br>0.3204 (4.4E-4)<br>0.8928 (3.9E-4)<br>260K<br>500K<br>0.3197 (1.9E-4)<br>0.8935 (2.1E-4)<br>110K<br>220K<br>0.3201 (4.1E-4)<br>0.8929 (2.3E-4)<br>46K<br>92K|



**Ours**
DCN-V2 **0.4406 (6.2E-5)** **0.8115 (7.1E-5)** 3.5M 7.0M (2, 768) _𝑙_ =2 0.3170 (3.6E-4) 0.8950 (2.7E-4) 110K 220K
DCN-Mix 0.4408 (1.0E-4) 0.8112 (9.8E-5) 2.4M 4.8M (2, 512) _𝑙_ =3, _𝐾_ =4, _𝑟_ =258 **0.3160 (4.9E-4)** **0.8964 (2.9E-4)** 110K 210K

CrossNet 0.4413 (2.5E-4) 0.8107 (2.4E-4) 2.1M 4.2M  - _𝑙_ =4, _𝐾_ =4, _𝑟_ =258 0.3185 (3.0E-4) 0.8937 (2.7E-4) 65K 130K


**Table 7: Logloss and AUC (test) with a fixed memory budget.**



|#Params|7.9E+05 1.3E+06 2.1E+06 2.6E+06|
|---|---|
|LogLoss<br>CrossNet<br>DNN|**0.4424**<br>**0.4417**<br>**0.4416**<br>**0.4415**<br>0.4427<br>0.4426<br>0.4423<br>0.4423|
|AUC<br>CrossNet<br>DNN|**0.8096**<br>**0.8104**<br>**0.8105**<br>**0.8106**<br>0.8091<br>0.8094<br>0.8096<br>0.80961|


each setting yielded similar results. For example, for a 2-layered

cross net with total rank 256 on Criteo, the LogLoss for 1, 4, 8, 16,

and 32 experts, respectively, was 0.4418, 0.4416, 0.4416, 0.4422, and

0.4420. The fact that more lower-ranked experts wasn’t performing

better than a single higher-ranked expert might be caused by the

naïve gating functions and optimizations adopted. We believe more

sophisticated gating [21, 28, 29] and optimization techniques ( _e.g._,

alternative training, special initialization, temperature adjustment)

would leverage more from a mixture of experts. This, however, is

beyond the scope of this paper and we leave it to future work.


**7.6** **Model Understanding (RQ5)**


One key research question is whether the proposed approaches are

indeed learning meaningful feature crosses. A good understanding

about the learned feature crosses helps improve model understand
ability, and is especially crucial to fields like ML fairness and ML

for health. Fortunately, the weight matrix _𝑊_ in DCN-V2 exactly

reveals what feature crosses the model has learned to be important.

Specifically, we assume that each input x = [x1; x2; _. . ._ ; x _𝑘_ ] contains _𝑘_ features with each represented by an embedding x _𝑖_ . Then,

the block-wise view of the feature crossing component (ignoring

the bias) in Eq. (7) shows that the importance of feature interaction

between _𝑖_ -th and _𝑗_ -th feature is characterized by the ( _𝑖, 𝑗_ )-th block

_𝑊𝑖,𝑗_ .











⊙





- xx12
_..._
x _𝑘_







_𝑊_ 1 _,_ 1 _𝑊_ 1 _,_ 2 ··· _𝑊_ 1 _,𝑘_
_𝑊_ 2 _,_ 1 _𝑊_ 2 _,_ 2 ··· _𝑊_ 2 _,𝑘_
_..._ _..._ _..._ _..._
_𝑊𝑘,_ 1 _𝑊𝑘,_ 2 ··· _𝑊𝑘,𝑘_



x ⊙ _𝑊_ x =




- xx12
_..._
x _𝑘_



(7)



Figure 6 shows the learned weight matrix _𝑊_ in the first cross

layer. Subplot (a) shows the entire matrix with orange boxes high
lighting some notable feature crosses. The off-diagonal block cor
responds to crosses that are known to be important, suggesting

the effectiveness of DCN-V2. The diagonal block represents selfinteraction ( _𝑥_ [2] ’s). Subplot (b) shows each block’s Frobenius norm

and indicates some strong interactions learned, _e.g._, Gender × UserId,
MovieId × UserId.


**(a) Production data** **(b) Movielen-1M**


**Figure 6: Visualization of learned weight matrix in DCN-V2.**
**Rows and columns represents real features. For (a), feature**
**names were not shown for proprietary reasons; darker pixel**
**represents** **larger** **weight** **in** **its** **absolute** **value.** **For** **(b),** **each**
**block represents the Frobenius norm of each matrix block.**


**8** **PRODUCTIONIZING DCN-V2 AT GOOGLE**


This section provides a case study to share our experience produc
tionizing DCN-V2 in a large-scale recommender system in Google.

We’ve achieved significant gains through DCN-V2 in both offline

model accuracy, and online key business metrics.

**The Ranking Problem:** Given a user and a large set of candi
dates, our problem is to return the top- _𝑘_ items the user is most likely
to engage with. Let’s denote the training data to be {(x _𝑖,𝑦𝑖_ )} _𝑖_ _[𝑁]_ =1 [,]
where x _𝑖_ ’s represents features of multiple modalities, such as user’s

interests, an item’s metadata and contextual features; _𝑦𝑖_ ’s are labels representing a user’s action ( _e.g._, a click). The goal is to learn



10


a function _𝑓_ : R _[𝑑]_ ↦→ R that predicts the probability _𝑃_ ( _𝑦_ |x), the
user’s action _𝑦_ given features x.
**Production Data and Model:** The production data are sampled

user logs consisting of hundreds of billions of training examples.

The vocabulary sizes of sparse features vary from 2 to millions. The

baseline model is a fully-connected multi-layer perceptron (MLP)

with ReLU activations.

**Comparisons with Production Models:** When compared with

production model, DCN-V2 yielded 0.6% AUCLoss (1 - AUC) im
provement. For this particular model, a gain of 0.1% on AUCLoss is

considered a significant improvement. We also observed significant

online performance gains on key metrics. Table 8 further verifies

the amount of gain from DCN-V2 by replacing cross layers with

same-sized ReLU layers.


**Table 8: Relative AUCLoss of DCN-V2 v.s. same-sized ReLUs**


1layer ReLU 2layer ReLU 1layer DCN-V2 2layer DCN-V2


0% -0.15% -0.19% -0.45%


**Practical Learnings.** We share some practical lessons we have

learned through productionizing DCN-V2.


- It’s better to insert the cross layers in between the input and the

hidden layers of DNN (also observed in [44]). Our hypothesis is

that the physical meaning of feature representations and their

interactions becomes weaker as it goes farther away from the

input layer.

- We saw consistent accuracy gains by stacking or concatenating 1

 - 2 cross layers. Beyond 2 cross layers, the gains start to plateau.

- We observed that both stacking cross layers and concatenat
ing cross layers work well. Stacking layers learns higher-order

feature interactions, while concatenating layers (similar to multi
head mechanism [48]) captures complimentary interactions.

- We observed that using low-rank DCN with rank (input size)/4

consistently preserved the accuracy of a full-rank DCN-V2.


**9** **CONCLUSIONS AND FUTURE WORK**


In this paper, we propose a new model—DCN-V2—to model ex
plicit crosses in an expressive yet simple manner. Observing the

low-rank nature of the weight matrix in the cross network, we also

propose a mixture of low-rank DCN (DCN-Mix) to achieve a health
ier trade-off between model performance and latency. DCN-V2 has

been successfully deployed in multiple web-scale learning to rank

systems with significant offline model accuracy and online busi
ness metric gains. Our experimental results also have demonstrated

DCN-V2’s effectiveness over SOTA methods.

For future work, we are interested in advancing our understand
ing of 1). the interactions between DCN-V2 and optimization al
gorithms such as second-order methods; 2). the relation between

embedding, DCN-V2 and its rank of matrix. Further, we would like

to improve the gating mechanism in DCN-Mix. Moreover, observ
ing that cross layers in DCN-V2 may serve as potential alternatives

to ReLU layers in DNNs, we are very interested to verify this obser
vation across more complex model architectures ( _e.g._, RNN, CNN).


**Acknowledgement.** We would like to thank Bin Fu, Gang (Thomas)

Fu, and Mingliang Wang for their early contributions of DCN-V2;


11



Tianshuo Deng, Wenjing Ma, Yayang Tian, Shuying Zhang, Jie

(Jerry) Zhang, Evan Ettinger, Samuel Ieong and many others for

their efforts and supports in productionizing DCN-V2; Ting Chen

for his initial idea of mixture of low-rank; and Jiaxi Tang for his

valuable comments.


**REFERENCES**


[1] Alex Beutel, Paul Covington, Sagar Jain, Can Xu, Jia Li, Vince Gatto, and Ed H

Chi. 2018. Latent cross: Making use of context in recurrent recommender systems.
In _Proceedings of the Eleventh ACM International Conference on Web Search and_
_Data Mining_ . 46–54.

[2] Léon Bottou, Jonas Peters, Joaquin Quiñonero-Candela, Denis X Charles, D Max

Chickering, Elon Portugaly, Dipankar Ray, Patrice Simard, and Ed Snelson. 2013.

Counterfactual reasoning and learning systems: The example of computational
advertising. _The Journal of Machine Learning Research_ 14, 1 (2013), 3207–3260.

[3] Andrei Z Broder. 2008. Computational advertising and recommender systems. In
_Proceedings of the 2008 ACM conference on Recommender systems_ . 1–2.

[4] Zhe Cao, Tao Qin, Tie-Yan Liu, Ming-Feng Tsai, and Hang Li. 2007. Learning
to rank: from pairwise approach to listwise approach. In _Proceedings of the 24th_
_international conference on Machine learning_ . 129–136.

[5] Ting Chen, Ji Lin, Tian Lin, Song Han, Chong Wang, and Denny Zhou. 2018.

Adaptive mixture of low-rank factorizations for compact neural modeling. (2018).

[6] Heng-Tze Cheng, Levent Koc, Jeremiah Harmsen, Tal Shaked, Tushar Chandra,

Hrishi Aradhye, Glen Anderson, Greg Corrado, Wei Chai, Mustafa Ispir, et al. 2016.
Wide & Deep Learning for Recommender Systems. _arXiv preprint arXiv:1606.07792_

(2016).

[7] Weiyu Cheng, Yanyan Shen, and Linpeng Huang. 2019. Adaptive Factorization Network: Learning Adaptive-Order Feature Interactions. _arXiv_ _preprint_
_arXiv:1909.03276_ (2019).

[8] Maurizio Ferrari Dacrema, Paolo Cremonesi, and Dietmar Jannach. 2019. Are we

really making much progress? A worrying analysis of recent neural recommendation approaches. In _Proceedings of the 13th ACM Conference on Recommender_
_Systems_ . 101–109.

[9] Petros Drineas and Michael W Mahoney. 2005. On the Nyström method for
approximating a Gram matrix for improved kernel-based learning. _journal of_
_machine learning research_ 6, Dec (2005), 2153–2175.

[10] David Eigen, Marc’Aurelio Ranzato, and Ilya Sutskever. 2013. Learning factored
representations in a deep mixture of experts. _arXiv_ _preprint_ _arXiv:1312.4314_

(2013).

[11] Yuwei Fan, Jordi Feliu-Faba, Lin Lin, Lexing Ying, and Leonardo Zepeda-Núnez.
2019. A multiscale neural network based on hierarchical nested bases. _Research_
_in the Mathematical Sciences_ 6, 2 (2019), 21.

[12] Gene H Golub and Charles F Van Loan. 1996. Matrix Computations Johns Hopkins
University Press. _Baltimore and London_ (1996).

[13] Huifeng Guo, Ruiming Tang, Yunming Ye, Zhenguo Li, and Xiuqiang He. 2017.
DeepFM: a factorization-machine based neural network for CTR prediction. _arXiv_
_preprint arXiv:1703.04247_ (2017).

[14] Nathan Halko, Per-Gunnar Martinsson, and Joel A Tropp. 2011. Finding structure

with randomness: Probabilistic algorithms for constructing approximate matrix
decompositions. _SIAM review_ 53, 2 (2011), 217–288.

[15] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2015. Delving deep

into rectifiers: Surpassing human-level performance on imagenet classification.
In _Proceedings of the IEEE international conference on computer vision_ . 1026–1034.

[16] Xiangnan He and Tat-Seng Chua. 2017. Neural factorization machines for sparse
predictive analytics. In _Proceedings of the 40th International ACM SIGIR conference_
_on Research and Development in Information Retrieval_ . 355–364.

[17] Jonathan L Herlocker, Joseph A Konstan, Loren G Terveen, and John T Riedl.
2004. Evaluating collaborative filtering recommender systems. _ACM Transactions_
_on Information Systems (TOIS)_ 22, 1 (2004), 5–53.

[18] Sepp Hochreiter and Jürgen Schmidhuber. 1997. Long short-term memory. _Neural_
_computation_ 9, 8 (1997), 1735–1780.

[19] Robert A Jacobs, Michael I Jordan, Steven J Nowlan, and Geoffrey E Hinton. 1991.
Adaptive mixtures of local experts. _Neural computation_ 3, 1 (1991), 79–87.

[20] Max Jaderberg, Andrea Vedaldi, and Andrew Zisserman. 2014. Speeding up convolutional neural networks with low rank expansions. _arXiv preprint arXiv:1405.3866_

(2014).

[21] Eric Jang, Shixiang Gu, and Ben Poole. 2016. Categorical reparameterization
with gumbel-softmax. _arXiv preprint arXiv:1611.01144_ (2016).

[22] Diederik Kingma and Jimmy Ba. 2014. Adam: A method for stochastic optimization. _arXiv preprint arXiv:1412.6980_ (2014).

[23] Steve Lawrence, C Lee Giles, Ah Chung Tsoi, and Andrew D Back. 1997. Face
recognition: A convolutional neural-network approach. _IEEE_ _transactions_ _on_
_neural networks_ 8, 1 (1997), 98–113.

[24] Yann LeCun, Bernhard Boser, John S Denker, Donnie Henderson, Richard E

Howard, Wayne Hubbard, and Lawrence D Jackel. 1989. Backpropagation applied


to handwritten zip code recognition. _Neural computation_ 1, 4 (1989), 541–551.

[25] Zeyu Li, Wei Cheng, Yang Chen, Haifeng Chen, and Wei Wang. 2020. Interpretable
Click-Through Rate Prediction through Hierarchical Attention. In _Proceedings of_
_the 13th International Conference on Web Search and Data Mining_ . 313–321.

[26] Jianxun Lian, Xiaohuan Zhou, Fuzheng Zhang, Zhongxia Chen, Xing Xie, and

Guangzhong Sun. 2018. xdeepfm: Combining explicit and implicit feature interactions for recommender systems. In _Proceedings of the 24th ACM SIGKDD_
_International Conference on Knowledge Discovery & Data Mining_ . 1754–1763.

[27] Tie-Yan Liu. 2011. _Learning to rank for information retrieval_ . Springer Science &

Business Media.

[28] Christos Louizos, Max Welling, and Diederik P Kingma. 2017. Learning Sparse
Neural Networks through _𝐿_ _0 Regularization. _arXiv preprint arXiv:1712.01312_

(2017).

[29] Jiaqi Ma, Zhe Zhao, Jilin Chen, Ang Li, Lichan Hong, and Ed H Chi. 2019. Snr:

Sub-network routing for flexible parameter sharing in multi-task learning. In
_Proceedings of the AAAI Conference on Artificial Intelligence_, Vol. 33. 216–223.

[30] Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, and Ed H Chi. 2018.

Modeling task relationships in multi-task learning with multi-gate mixture-ofexperts. In _Proceedings_ _of_ _the_ _24th_ _ACM_ _SIGKDD_ _International_ _Conference_ _on_
_Knowledge Discovery & Data Mining_ . 1930–1939.

[31] Hrushikesh N Mhaskar. 1996. Neural networks for optimal approximation of
smooth and analytic functions. _Neural computation_ 8, 1 (1996), 164–177.

[32] Tomáš Mikolov, Stefan Kombrink, Lukáš Burget, Jan Černocky,` and Sanjeev

Khudanpur. 2011. Extensions of recurrent neural network language model.
In _2011 IEEE international conference on acoustics, speech and signal processing_
_(ICASSP)_ . IEEE, 5528–5531.

[33] Kevin Musgrave, Serge Belongie, and Ser-Nam Lim. 2020. A metric learning
reality check. _arXiv preprint arXiv:2003.08505_ (2020).

[34] Maxim Naumov, Dheevatsa Mudigere, Hao-Jun Michael Shi, Jianyu Huang,

Narayanan Sundaraman, Jongsoo Park, Xiaodong Wang, Udit Gupta, Carole
Jean Wu, Alisson G Azzolini, et al. 2019. Deep learning recommendation model
for personalization and recommendation systems. _arXiv preprint arXiv:1906.00091_

(2019).

[35] Yanru Qu, Han Cai, Kan Ren, Weinan Zhang, Yong Yu, Ying Wen, and Jun Wang.
2016. Product-based neural networks for user response prediction. In _2016 IEEE_
_16th International Conference on Data Mining (ICDM)_ . IEEE, 1149–1154.

[36] Steffen Rendle. 2010. Factorization machines. In _2010 IEEE International Confer-_
_ence on Data Mining_ . IEEE, 995–1000.

[37] Steffen Rendle. 2012. Factorization Machines with libFM. _ACM Trans. Intell. Syst._
_Technol._ 3, 3, Article 57 (May 2012), 22 pages.

[38] Steffen Rendle, Walid Krichene, Li Zhang, and John Anderson. 2020. Neural Collaborative Filtering vs. Matrix Factorization Revisited. _arXiv_ _preprint_
_arXiv:2005.09683_ (2020).

[39] Paul Resnick and Hal R Varian. 1997. Recommender systems. _Commun. ACM_ 40,

3 (1997), 56–58.

[40] David E Rumelhart, Geoffrey E Hinton, and Ronald J Williams. 1985. _Learning_
_internal representations by error propagation_ . Technical Report. California Univ

San Diego La Jolla Inst for Cognitive Science.

[41] J Ben Schafer, Joseph Konstan, and John Riedl. 1999. Recommender systems in
e-commerce. In _Proceedings of the 1st ACM conference on Electronic commerce_ .

158–166.

[42] Jürgen Schmidhuber. 2015. Deep learning in neural networks: An overview.
_Neural networks_ 61 (2015), 85–117.

[43] Frank Seide, Gang Li, Xie Chen, and Dong Yu. 2011. Feature engineering in

context-dependent deep neural networks for conversational speech transcription.
In _2011 IEEE Workshop on Automatic Speech Recognition & Understanding_ . IEEE,

24–29.

[44] Ying Shan, T Ryan Hoens, Jian Jiao, Haijing Wang, Dong Yu, and JC Mao. 2016.

Deep Crossing: Web-Scale Modeling without Manually Crafted Combinatorial
Features. In _Proceedings of the 22nd ACM SIGKDD International Conference on_
_Knowledge Discovery and Data Mining_ . ACM, 255–262.

[45] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le,

Geoffrey Hinton, and Jeff Dean. 2017. Outrageously large neural networks: The
sparsely-gated mixture-of-experts layer. _arXiv preprint arXiv:1701.06538_ (2017).

[46] Weiping Song, Chence Shi, Zhiping Xiao, Zhijian Duan, Yewen Xu, Ming Zhang,

and Jian Tang. 2019. Autoint: Automatic feature interaction learning via selfattentive neural networks. In _Proceedings of the 28th ACM International Conference_
_on Information and Knowledge Management_ . 1161–1170.

[47] Gregory Valiant. 2014. Learning polynomials with neural networks. (2014).

[48] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones,

Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all
you need. In _Advances in neural information processing systems_ . 5998–6008.

[49] Andreas Veit, Michael J Wilber, and Serge Belongie. 2016. Residual Networks
Behave Like Ensembles of Relatively Shallow Networks. In _Advances in Neural_
_Information Processing Systems 29_, D. D. Lee, M. Sugiyama, U. V. Luxburg, I. Guyon,

and R. Garnett (Eds.). Curran Associates, Inc., 550–558.




[50] Ruoxi Wang, Bin Fu, Gang Fu, and Mingliang Wang. 2017. Deep & Cross Network
for Ad Click Predictions. In _Proceedings of the ADKDD’17_ . 1–7.

[51] Ruoxi Wang, Yingzhou Li, Michael W Mahoney, and Eric Darve. 2019. Block
Basis Factorization for Scalable Kernel Evaluation. _SIAM J. Matrix Anal. Appl._ 40,

4 (2019), 1497–1526.

[52] Xiyu Yu, Tongliang Liu, Xinchao Wang, and Dacheng Tao. 2017. On compressing
deep models by low rank and sparse decomposition. In _Proceedings of the IEEE_
_Conference on Computer Vision and Pattern Recognition_ . 7370–7379.



12


∑︁ ∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_ _𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ [−][1]



**Appendix**


**10** **BASELINE PERFORMANCE REPORTED IN**
**PAPERS**


Tab. 9 lists the quoted Logloss and AUC metrics reported in papers

for each baseline.


**11** **THEOREM PROOFS**

**11.1** **Proofs for Theorem 4.2**


Proof. We start with notations; then prove by induction.


**Notations.** Let [ _𝑘_ ] := {1 _, . . .,𝑘_ }. Let’s denote the embedding as
x = [x1; x2; _. . ._ ; x _𝑐_ ], the output from the _𝑙_ -th cross layer to be
x _[𝑙]_ = [x _[𝑙]_ 1 [; x] _[𝑙]_ 2 [;] _[ . . .]_ [ ; x] _[𝑙𝑐]_ []] [where][ x] _[𝑖][,]_ [ x] _[𝑙]_ _𝑖_ [∈] [R] _[𝑒][𝑖]_ [and] _[ 𝑒][𝑖]_ [is the embedding]

size for the _𝑖_ -th feature. To simplify the notations, let’s also define

the feature interaction between features in an ordered set _𝐼_ ( _e.g.,_
( _𝑖_ 1 _,𝑖_ 3 _,𝑖_ 4)) with weights characterized by an ordered set _𝐽_ as

               -                - ��
_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) = x _𝑖_ 1 ⊙ _𝑊𝑖_ _[𝑗]_ 1 [1] _,𝑖_ 2 [x] _[𝑖]_ [2] [⊙] _[. . .]_ [ ⊙] _𝑊𝑖𝑘_ _[𝑗][𝑘]_ _,𝑖𝑘_ +1 [x] _[𝑖][𝑙]_ [+][1] (8)

where weights _𝑊𝑖𝑎_ _[𝑗]_ _,𝑖𝑏_ [represents the] [(] _[𝑖][𝑎][,𝑖][𝑏]_ [)][-th block in weight] _[ 𝑊]_ _[𝑗]_


at the _𝑗_ -th cross layer, and it serves as two purposes: align the

dimensions between features and increase the impressiveness of

the feature cross representations. Note that given the order of x _𝑖_ ’s,

the subscripts of matrix _𝑊_ ’s are uniquely determined.

**Proposition.** We first proof by induction that x _[𝑙]_ _𝑖_ [has the following]

formula:



=


=



_𝑐_
∑︁

x _𝑖_ ⊙ _𝑊𝑖,𝑞_ _[𝑘]_ [+][1][x] _[𝑞]_ [+]
_𝑞_ =1



_𝑘_ +1
∑︁


_𝑝_ =2



_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + x _𝑖_



_𝑘_ +1
∑︁

=


_𝑝_ =2


∑︁


_𝑝_ =2


_𝑘_ +1
∑︁

=


_𝑝_ =2


∑︁


_𝑝_ =2



∑︁


_𝐽_ = _𝑘_ +1



∑︁


_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ [−][1]



_𝑐_
∑︁ ∑︁


_𝑞_ =1 _𝐼_ ∈ _𝑆𝑝_ _[𝑞]_




   -    x _𝑖_ ⊙ _𝑊𝑖,𝑞_ _[𝑘]_ [+][1] _[𝑔]_ [(] _[𝐼, 𝐽]_ [; x] _[,𝑊]_ [)] +



∑︁


_𝐽_ = _𝑘_ +1



∑︁


_𝐼_ ∈ _𝑆_ 2 _[𝑖]_



_𝑘_ +1
∑︁


_𝑝_ =2



_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) +



∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



∑︁


_𝐽_ ∈ _𝑘_ +1⊕ _𝐶𝑘_ _[𝑝]_ [−][1]



∑︁

_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ )+


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_ +1



∑︁


_𝐼_ ∈ _𝑆_ 2 _[𝑖]_



_𝑘_ +1
∑︁


_𝑝_ =2



∑︁


_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ [−][1]


∑︁


_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ [−][1]



_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + x _𝑖_


_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + x _𝑖_



_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) +



_𝑘_ +2
∑︁

= ��� _𝑝_ =3

 


∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



∑︁


_𝐽_ ∈ _𝑘_ +1⊕ _𝐶𝑘_ _[𝑝]_ [−][2]



∑︁

+


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



_𝑘_ +1
∑︁


_𝑝_ =3



∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_


∑︁



_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ [−][1]



��� _𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ )+




∑︁


_𝑝_ =2



∑︁


_𝐼_ ∈ _𝑆_ 2 _[𝑖]_


∑︁



∑︁ ∑︁

_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) +

_𝐽_ ∈ _𝐶𝑘_ [1] _𝑝_ =2



∑︁


_𝐽_ = _𝑘_ +1



_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + x _𝑖_



∑︁


_𝐼_ ∈ _𝑆_ 2 _[𝑖]_



��� _𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + x _𝑖_




���




∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



∑︁


_𝐽_ = _𝐶𝑘_ _[𝑝]_ + [−] 1 [1]



∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



∑︁
_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) +


_𝑝_ =2


_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + x _𝑖_



_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ + [−] 1 [1]



∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



∑︁


_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ + [−] 1 [1]



_𝑙_ +1
∑︁

x _[𝑙]_ _𝑖_ [=]

_𝑝_ =2



∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



∑︁


_𝐽_ ∈ _𝐶𝑙_ _[𝑝]_ [−][1]



_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + x _𝑖_ (9)



_𝑘_ +2
∑︁


_𝑝_ =3


_𝑘_ +2
∑︁


_𝑝_ =2



where _𝑆𝑝_ _[𝑖]_ is a set which represents all the combinations of choosing
_𝑝_ elements from [ _𝑐_ ] with replacement, and with first element fixed
to be _𝑖_ : _𝑆𝑝_ _[𝑖]_ =: �y ∈[ _𝑐_ ] _[𝑝]_ [��] _𝑦_ 1 = _𝑖_ - _,_ ∀ _𝐼_ ∈ _𝑆𝑝,_ _𝐼_ = ( _𝑖_ 1 _, . . .,𝑖𝑝_ ); and

_𝐶𝑙_ _[𝑝]_ [−][1] is a set that represents choosing a combination of _𝑝_ −1 indices

out of integers [ _𝑙_ ] at a time: _𝐶𝑙_ _[𝑝]_ [−][1] := �y ∈[ _𝑙_ ] _[𝑝]_ [−][1] [��] ∀ _𝑖_ _<_ _𝑗,𝑦𝑖_ _> 𝑦_ _𝑗_ - _._
**Base case.** When _𝑙_ = 1, x _𝑖_ [1] [=][ �] _𝑗_ _[𝑊]_ _𝑖,𝑗_ [1] [x] _[𝑗]_ [+][ x] _[𝑖]_ [.]
**Induction step.** Let’s assume that when _𝑙_ = _𝑘_,



where ⊕ denotes adding index _𝑘_ + 1 to each element in the set
of _𝐶𝑘_ _[𝑝]_ [−][1] . The first 5 equalities are are straightforward. For the 6 [th]

equality, we first interchanged variable _𝑝_ [′] = _𝑝_ + 1 for the first term,
and separated the third term into cases of _𝑝_ = 2 and _𝑝_ _>_ 2. Then,
we group the terms into two cases: _𝑝_ = 2 and _𝑝_ _>_ 2. For the second

to the last equality, we combined the summations over _𝐽_ . Consider

the set of choosing a combination of _𝑝_ −1 indices from _𝑘_ +1 integers,
it could be separated into two sets, with index _𝑘_ + 1 and without.




              -              Hence, _𝐶𝑘_ _[𝑝]_ + [−] 1 [1] [=] _[ 𝐶]_ _𝑘_ _[𝑝]_ [−][1] ∪ ( _𝑘_ + 1) ⊕ _𝐶𝑘_ _[𝑝]_ [−][2] .

**Conclusion.** Since both the base case and the induction step hold,
we conclude that ∀ _𝑙_ ≥ 1, Eq (9) holds. This completes the proof.

In such case, the _𝑙_ -th cross layer contains all the feature interactions

(feature-wise) of order up to _𝑙_ +1. The interactions between different

feature set is parameterized differently, specifically, the interactions

between features in set _𝐼_ (feature’s can be repeated) of order _𝑝_ is
∑︁ ∑︁ - - _[𝑗]_ - _[𝑗][𝑘]_ ���




              Hence, _𝐶𝑘_ _[𝑝]_ + [−] 1 [1] [=] _[ 𝐶]_ _𝑘_ _[𝑝]_ [−][1] ∪ ( _𝑘_ + 1) ⊕ _𝐶𝑘_ _[𝑝]_ [−][2]



_𝑘_ +1
∑︁

x _[𝑘]_ _𝑖_ [=]

_𝑝_ =2



∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



∑︁


_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ [−][1]



_𝑔𝐽_ (x; _𝐼_ ) + x _𝑖_



Then, for _𝑙_ = _𝑘_ + 1, we have



_𝑐_
∑︁

x _[𝑘]_ _𝑖_ [+][1] = x _𝑖_ ⊙ _𝑊𝑖,𝑞_ _[𝑘]_ [+][1][x] _𝑞_ _[𝑘]_ [+][ x] _[𝑘]_ _𝑖_

_𝑞_ =1



∑︁



∑︁


_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ [−][1]



_𝑘_ +1
∑︁


_𝑝_ =2



+



_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + x _𝑞_ ���

        


∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑞]_




- - - ���
_𝑔_ (i _,_ j; x _,𝑊_ ) = x _𝑖_ 1 ⊙ _𝑊𝑖_ _[𝑗]_ 1 [1] _,𝑖_ 2 [x] _[𝑖]_ [2] [⊙] _[. . .]_ [ ⊙] _𝑊𝑖𝑘_ _[𝑗][𝑘]_ _,𝑖𝑘_ +1 [x] _[𝑖][𝑙]_ [+][1]



where _𝐼_ [′] contains all the permutations of elements in _𝐼_ .

                     

**11.2** **Proofs for Theorem 4.1**


Proof. Instead of treating each feature embedding as a unit, we

treat each element _𝑥𝑖_ in input embedding x = [ _𝑥_ 1 _,𝑥_ 2 _, . . .,𝑥𝑑_ ] as

a unit. This is a special case of Theorem 4.2 where all the feature



= x _𝑖_ ⊙



_𝑐_
∑︁



∑︁

_𝑊𝑖,𝑞_ _[𝑘]_ [+][1]
_𝑞_ =1 ���

     


i∈ _𝐼_ [′] j∈ _𝐶𝑝_ _[𝑝]_ [−][1]



_𝑘_ +1
∑︁


_𝑝_ =2


_𝑐_
∑︁

=


_𝑞_ =1



_𝑝_ =2



∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑖]_


_𝑘_ +1
∑︁



∑︁


_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ [−][1]



_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + x _𝑖_



∑︁ - 
x _𝑖_ ⊙ _𝑊𝑖,𝑞_ _[𝑘]_ [+][1] _[𝑔]_ [(] _[𝐼, 𝐽]_ [; x] _[,𝑊]_ [)] +

_𝐽_ ∈ _𝐶𝑘_ _[𝑝]_ [−][1]



∑︁


_𝐼_ ∈ _𝑆𝑝_ _[𝑞]_



13


**Table 9: Baseline performance reported in papers. The metrics (Logloss, AUC) are quoted from papers. Each row represents a**
**baseline, each column represents the paper where the metrics are being reported. The best metric for each baseline is marked**
**in bold.**




- · · _𝑑_ - · · _𝑑_

����

_𝛼𝑑_ times



),



embedding sizes are 1. In such case, all the computations are in
terchangeable. Hence, we adopt the notations and also the result

of Equation 9, that is, the _𝑖_ -th element in the _𝑙_ -th layer of cross

network x _[𝑙]_ has the following formula:



where _𝑃𝜶_ is the set of all the permutations of ( 1 · · · 1
����

_𝛼_ 1 times



∑︁


_𝐽_ ∈ _𝐶𝑙_ _[𝑝]_ [−][1]



x _[𝑙]_ _𝑖_ [=]



_𝑙_ +1
∑︁ ∑︁


_𝑝_ =2 _𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



_𝑔_ ( _𝐼, 𝐽_ ; x _,𝑊_ ) + _𝑥𝑖_ (10)



To ease the proof and simplify the final formula, we assume the
final logit for a _𝑙_ -layer cross network is 1 [⊤] x _[𝑙]_, then



∑︁


_𝐽_ ∈ _𝐶𝑙_ _[𝑝]_ [−][1]



_𝑙_ +1
∑︁ ∑︁


_𝑝_ =2 _𝐼_ ∈ _𝑆𝑝_ _[𝑖]_



| _𝜶_ |= _𝑝_


∑︁



_𝐶𝑙_ [|] _[𝜶]_ [|−][1] is a set that represents choosing a combination of | _𝜶_ | − 1
indices out of integers {1 _,_ - · · _,𝑙_ } at a time, specifically,
_𝐶𝑙_ [|] _[𝜶]_ [|−][1] - �y ∈[ _𝑙_ ] [|] _[𝜶]_ [|−][1] [��] ( _𝑦𝑖_ ≠ _𝑦_ _𝑗_ ) ∧( _𝑦_ _𝑗_ 1 _> 𝑦_ _𝑗_ 2 _>_ _. . ._ _> 𝑦_ _𝑗_ | _𝜶_ |−1 )� _._

The second equality combined the first and the third summations

into a single one summing over a new set _𝑆𝑝_ _[𝑐]_ := [ _𝑐_ ] _[𝑝]_ . The third

equality re-represented the cross terms (monomials) using multi
index _𝜶_, and modified the index for weights _𝑤_ ’s accordingly. The

last equality combined the first two summations. Thus the proof. _𝑖_

                     


_𝑑_
∑︁



_𝑥𝑖_

_𝑖_ =1




    -    - ��
_𝑥𝑖_ 1 ⊙ _𝑤𝑖_ [(] 1 _[𝑗]_ _𝑖_ [1] 2 [)] _[𝑥][𝑖]_ [2] [⊙] _[. . .]_ [ ⊙] _𝑤𝑖_ [(] _𝑘_ _[𝑗]_ _𝑖_ _[𝑘]_ _𝑘_ [)] +1 _[𝑥][𝑖][𝑙]_ [+][1] +



1 [⊤] x _[𝑙]_ =


=


=



_𝑑_
∑︁


_𝑖_ =1


_𝑙_ +1
∑︁


_𝑝_ =2


_𝑙_ +1
∑︁


_𝑝_ =2



_𝑑_
∑︁

_𝑥𝑖_

_𝑖_ =1



∑︁


_𝐼_ ∈ _𝑆𝑝_


∑︁



∑︁


_𝐽_ ∈ _𝐶𝑙_ _[𝑝]_ [−][1]


∑︁



_𝑤𝑖_ [(] 1 _[𝑗]_ _𝑖_ [1] 2 [)] _[. . .𝑤]_ _𝑖_ [(] _𝑘_ _[𝑗]_ _𝑖_ _[𝑘]_ _𝑘_ [)] +1 _[𝑥][𝑖]_ [1] _[𝑥][𝑖]_ [2] _[. . . 𝑥][𝑖][𝑙]_ [+][1] [+]



| _𝜶_ |−1


_𝑤𝑖_ [(] _𝑘_ _[𝑗]_ _𝑖_ _[𝑘]_ _𝑘_ [)] +1 _[𝑥]_ 1 _[𝛼]_ [1] _[𝑥]_ 2 _[𝛼]_ [2] [· · ·] _[𝑥]_ _𝑑_ _[𝛼][𝑑]_ +
_𝑘_ =1



_𝑑_
∑︁

_𝑥𝑖_

_𝑖_ =1



∑︁


i∈ _𝑃𝜶_



_𝐽_ ∈ _𝐶𝑙_ _[𝑝]_ [−][1]


∑︁



∑︁
=

_𝜶_



j∈ _𝐶𝑙_ [|] _[𝜶]_ [|−][1]



| _𝜶_ |−1


_𝑤𝑖_ [(] _𝑘_ _[𝑗]_ _𝑖_ _[𝑘]_ _𝑘_ [)] +1 _[𝑥]_ 1 _[𝛼]_ [1] _[𝑥]_ 2 _[𝛼]_ [2] [· · ·] _[𝑥]_ _𝑑_ _[𝛼][𝑑]_ +
_𝑘_ =1



_𝑑_
∑︁

_𝑥𝑖_

_𝑖_ =1



i∈ _𝑃𝜶_



14


