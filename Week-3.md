
# Contrastive Learning with Adversarial Examples

Contrastive learning (CL) is a popular technique for self-supervised learning (SSL) of visual representations.It uses pairs of augmentations of unlabeled training examples to define a classification task for pretext learning of a deep embedding.

We have seen the impact of self-supervised learning in the Natural Language Processing field where recent developments (Word2Vec, Glove, ELMO, BERT) have embraced self-supervision and achieved state of the art results.

There are also fields such as the medical field where getting enough data is a challenge itself. Thus, a major bottleneck in current supervised learning paradigm is the label generation part.

In self-supervised learning, we replace the human annotation block by creatively exploiting some property of data to set up a pseudo-supervised task.

![self-supervised-workflow](https://user-images.githubusercontent.com/23438455/99179576-248bfe80-2730-11eb-864f-ed3d9e5f029e.png)

We could rotate them by 0/90/180/270 degrees and train a model to predict rotation. We can generate virtually unlimited training data from millions of images we have freely available on the internet.

Once we learn representations from these millions of images, we can use transfer learning to fine-tune it on some supervised task like image classification of cats vs dogs with very few examples.

# The Illustrated SimCLR Framework

In recent years, [numerous self-supervised learning methods](https://amitness.com/2020/02/illustrated-self-supervised-learning/) have been proposed for learning image representations, each getting better than the previous. But, their performance was still below the supervised counterparts.

This changed when  **Chen et. al**  proposed a new framework in their research paper &quot;[SimCLR: A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709)&quot;. The SimCLR paper not only improves upon the previous state-of-the-art self-supervised learning methods but also beats the supervised learning method on ImageNet classification when scaling up the architecture.

![simclr-contrastive-learning](https://user-images.githubusercontent.com/23438455/99179578-25249500-2730-11eb-849f-b2bdb89a8acd.png)

**Contrastive Learning**. It attempts to teach machines to distinguish between similar and dissimilar things.

![contrastive-find-a-pair](https://user-images.githubusercontent.com/23438455/99179564-1ccc5a00-2730-11eb-9fb0-a4a473894166.png)
![contrastive-puzzle](https://user-images.githubusercontent.com/23438455/99179565-1d64f080-2730-11eb-953c-cb35980cf38b.gif)
![contrastive-supervised-approach](https://user-images.githubusercontent.com/23438455/99179570-20f87780-2730-11eb-9241-c264d3c53fb4.png)
![contrastive-self-supervised-approach](https://user-images.githubusercontent.com/23438455/99179569-20f87780-2730-11eb-81e3-61a55f24a8a5.png)
![simclr-batch-data-preparation](https://user-images.githubusercontent.com/23438455/99179577-248bfe80-2730-11eb-9466-29771d28c49e.png)

An image is taken and random transformations are applied to it to get a pair of two augmented images xixi and xjxj. Each image in that pair is passed through an encoder to get representations.(In the paper, the authors used [ResNet-50](https://arxiv.org/abs/1512.03385) architecture as the ConvNet encoder. The output is a 2048-dimensional vector h.)

![simclr-general-architecture](https://user-images.githubusercontent.com/23438455/99179580-25bd2b80-2730-11eb-9133-309837847511.png)

Then a non-linear fully connected layer is applied to get representations z. The task is to maximize the similarity between these two representations zizi and zjzj for the same image.

The representations hihi and hjhj of the two augmented images are then passed through a series of non-linear  **Dense - Relu - Dense**  layers to apply non-linear transformation and project it into a representation zizi and zjzj. This is denoted by g(.)g(.) in the paper and called projection head.

![simclr-projection-vectors](https://user-images.githubusercontent.com/23438455/99179581-25bd2b80-2730-11eb-8037-a654be23fe7e.png)

Thus, for each augmented image in the batch, we get embedding vectors z for it.

From these embedding, we calculate the loss in following steps:

<img width="949" alt="Screen Shot 2020-11-12 at 22 24 09" src="https://user-images.githubusercontent.com/23438455/99179574-22c23b00-2730-11eb-9b13-bf48b17c415b.png">

<img width="943" alt="Screen Shot 2020-11-12 at 22 27 07" src="https://user-images.githubusercontent.com/23438455/99179575-235ad180-2730-11eb-9d00-2950c990beb1.png">

This softmax calculation is equivalent to getting the probability of the second augmented cat image being the most similar to the first cat image in the pair. Here, all remaining images in the batch are sampled as a dissimilar image (negative pair).

![simclr-downstream](https://user-images.githubusercontent.com/23438455/99179579-25249500-2730-11eb-9166-74e3b7372dd4.png)

Once the SimCLR model is trained on the contrastive learning task, it can be used for transfer learning. For this, the representations from the encoder are used instead of representations obtained from the projection head. These representations can be used for downstream tasks like ImageNet Classification.

_ **--------Paper ----** _

Despite extensive works in augmentation procedures, prior works do not address the selection of challenging negative pairs, as images within a sampled batch are treated independently.

This paper addresses the problem, by introducing a new family of adversarial examples for constrastive learning and using these examples to define a new adversarial training algorithm for SSL, denoted as CLAE.
 
The optimal perturbation for x in supervised setting is usually found by maximizing the cross-entropy loss, i.e

<img width="737" alt="Screen Shot 2020-11-14 at 21 45 42" src="https://user-images.githubusercontent.com/23438455/99180211-5f446580-2735-11eb-8570-0540889cc19a.png">

<img width="937" alt="Screen Shot 2020-11-14 at 21 09 11" src="https://user-images.githubusercontent.com/23438455/99180210-5eabcf00-2735-11eb-8541-671029bfbe8c.png">

CL seeks to learn an invariant representation of image xi by minimizing the risk defined by the loss

<img width="929" alt="1" src="https://user-images.githubusercontent.com/23438455/99179562-1a6a0000-2730-11eb-9965-026decc4c923.png">

the choice of T has a critical role on SSL performance, most prior works do not give much consideration to the individual choice of pi and qi , which are simply uniformly sampled over T . In this work, we seek to go beyond this and select optimal transformations for each image xi . More precisely, we seek augmentations that maximize the risk defined by the loss of (5), i.e.

![Picture1](https://user-images.githubusercontent.com/23438455/99180303-2d7fce80-2736-11eb-8d99-38514765e0b3.png)
![Picture2](https://user-images.githubusercontent.com/23438455/99180317-32dd1900-2736-11eb-934f-41b8d73f783c.png)
![Picture3](https://user-images.githubusercontent.com/23438455/99180310-31135580-2736-11eb-9758-b5feb243d465.png)
![Picture4](https://user-images.githubusercontent.com/23438455/99180311-31abec00-2736-11eb-9645-f22b258b67ba.png)
![Picture5](https://user-images.githubusercontent.com/23438455/99180312-31abec00-2736-11eb-9ab3-03b60ea8295e.png)
![Picture6](https://user-images.githubusercontent.com/23438455/99180313-32448280-2736-11eb-8d11-40eeb474461c.png)
![Picture7](https://user-images.githubusercontent.com/23438455/99180306-2eb0fb80-2736-11eb-80f0-fa340dc2a087.png)



**FSGM attacks for unsupervised learning**

For supervised learning, an untargeted FGSM attack consists of

![Picture8](https://user-images.githubusercontent.com/23438455/99180316-32dd1900-2736-11eb-9bf5-d6e491fb5e96.png)
![Picture9](https://user-images.githubusercontent.com/23438455/99180307-2fe22880-2736-11eb-8f2a-784eabc8b37b.png)

**Adversarial training with contrastive loss**

To perform adversarial training, we adopt the training scheme of AdvProp [75], which uses two separate batch normalization (BN) layers for clean and adversarial examples. Unlike [75, 77], we set the momentum for the two BN layers differently.

The momentum of the BN layer associated with clean examples is fixed to the value used by the original CL algorithm, while a larger momentum is used empirically for the BN layer associated with adversarial examples.

The overall loss function is obtained by combining (10) and (15),

![Picture10](https://user-images.githubusercontent.com/23438455/99180315-32448280-2736-11eb-8100-189938aad295.png)
![Picture11](https://user-images.githubusercontent.com/23438455/99180309-307abf00-2736-11eb-8580-a7572fe1b38b.png)

**Generalization to other contrastive learning approaches**

To generalize Algorithm 1 to these approaches, it suffices to replace the plain contrastive loss with the loss functions on which they are based.

setting.

**Comparison to contrastive learning baselines**
<img width="956" alt="Screen Shot 2020-11-14 at 22 20 09" src="https://user-images.githubusercontent.com/23438455/99180204-5b184800-2735-11eb-9b45-75f349e90bda.png">

Table 1 shows the downstream classification accuracy for the two classifiers and three CL methods considered in these experiments. Note that adversarial training reduces to these methods when e = 0, in which case no adversarial examples are used. It can be seen that adversarial training improves the performance of all CL algorithms on all datasets, with a gain that is consistent across downstream classifiers. While best performance is achieved by using e = 0.03 in (15), e = 0.07 still beats the baseline in most cases.


<img width="935" alt="Screen Shot 2020-11-14 at 22 22 04" src="https://user-images.githubusercontent.com/23438455/99180208-5e133880-2735-11eb-8620-ef22b07ec306.png">


_ **-------------------** _

_ **Frame Order Verification** _ _**(maybe similar logic for time series?)**_

_ **To solve this pre-text task, ** _[_ **Misra et al.** _](https://arxiv.org/pdf/1711.09082.pdf)_ ** propose an architecture where video frames are passed through weight-shared ConvNets and the model has to figure out whether the frames are in the correct order or not. In doing so, the model learns not just spatial features but also takes into account temporal features.** _

**Papers** :

- [Shuffle and Learn: Unsupervised Learning using Temporal Order Verification](https://arxiv.org/abs/1603.08561)
- [Self-Supervised Video Representation Learning With Odd-One-Out Networks](https://arxiv.org/abs/1611.06646)

References:

https://towardsdatascience.com/cross-entropy-loss-function-f38c4ec8643e

https://arxiv.org/pdf/2010.12050.pdf

https://amitness.com/2020/03/illustrated-simclr/

https://amitness.com/2020/02/illustrated-self-supervised-learning/#1-frame-order-verification











