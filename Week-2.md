Completed chapter 2 in hands-on tutorial and done subtasks. 

[Chapter 2  - Linear models](https://adversarial-ml-tutorial.org/linear_models/)

#### Chapter 2 Parts:
Before diving into the discussion of adversarial attacks and defenses on deep networks, it is worthwhile considering the situation that arises when the hypothesis class is linear.

That is, for the multi-class setting <img width="118" alt="Screen Shot 2020-11-07 at 23 55 35" src="https://user-images.githubusercontent.com/23438455/98451317-9f17b580-2155-11eb-8d95-8d34260590da.png">
, we consider a classifier of the form
 <img width="150" alt="Screen Shot 2020-11-07 at 23 55 41" src="https://user-images.githubusercontent.com/23438455/98451342-c3739200-2155-11eb-94ba-fb6fad9539a0.png"> 

where : 
<img width="210" alt="Screen Shot 2020-11-07 at 23 55 50" src="https://user-images.githubusercontent.com/23438455/98451346-c66e8280-2155-11eb-9a24-707836f172eb.png"> 

we arrive at the mix-max problem: 

<img width="400" alt="Screen Shot 2020-11-08 at 00 10 31" src="https://user-images.githubusercontent.com/23438455/98451476-d470d300-2156-11eb-84fa-a14244c3ba00.png">

We can achieve the globally optimal robust classifier at least for the case of binary classification in constrast to the deep network case.

However, understanding the linear case provides important insights into the theory and practice of adversarial robustness, and also provides connections to more commonly-studied methods in machine learning such as support vector machines.

##### Binary classification:
We considered the case k=2 in the multi-class setting we describe above for label y described as <img width="110" alt="Screen Shot 2020-11-08 at 00 25 48" src="https://user-images.githubusercontent.com/23438455/98451670-f703eb80-2158-11eb-833f-a13c99d54a7b.png">. 
In this case, rather than use multi-class cross entropy loss, we’ll be using the binary cross entropy, or logistic loss.

##### Solving the inner maximization problem:
Considering the inner maximization problem :

<img width="505" alt="Screen Shot 2020-11-08 at 00 29 05" src="https://user-images.githubusercontent.com/23438455/98451707-6aa5f880-2159-11eb-8f42-64874a758712.png"> 

Showed that it is actually possible to solve this inner maximization problem exactly.

##### Illustration of binary classification setting:
* Build a simple linear classifier in PyTorch. 
* Took one failed example and get actual perturbation.
* Tried perturbations of it in the test set to see accuracy.So allowing perturbations within the ℓ∞ ball of size ϵ=0.2, the classifier we go from essentially zero error to 84.5% error. 

##### Training robust linear models:
* Showed that training with the robust optimization problem, we’re able to train a model such that for ϵ=0.2, no adversarial attack can lead to more then 2.5% error on the test set. Quite an improvement from the ~85% that the standard training had.
* Got understanding of fundamental tradeoff between clean accuracy and robust accuracy, and doing better on the robust error leads to higher clean error. 
* Found the image of the optimal perturbation for this robust model.

[Supplementary material](https://www.youtube.com/watch?v=CIfsB_EYsVI)

[Chapter 3 - Adversarial examples, solving the inner maximization](https://adversarial-ml-tutorial.org/adversarial_examples/)

#### Chapter 3 Parts:

##### Moving to neural networks:
* Defined n layer network model
* Showed loss surface graph in PyTorch
* Explained that we can move a small distance in input space (i.e., have a small perturbation), which leads to a big increase in loss. Put another way, neural networks, by the nature of their loss surfaces, are especially prone to adversarial examples.
* Explained why we cannot solve the true robust optimization problem in this case. (Danskin's Theorem no longer holds)

##### Strategies for the inner maximization:
* Finding a lower bound on the optimization objective. Because any feasible δ will give us a lower bound, this is equivalent to just “trying to empirically solve the optimization problem.
* Attempt to solve the optimization problem exactly.(it is possible to construct exact solutions to the inner maximization problem in some cases.)
* Finding an upper bound for the optimization objective via relaxation of the network structure.
##### Some example networks:
* Built three different architectures here: a two-layer or four-layer fully-connected network, and a network with four convolutional layers plus one fully-connected layer in PyTorch to be able to investigate different methods for solving the inner maximization problem.
##### Lower bounding the inner maximization (i.e., adversarial attacks):

The task of maximizing 
<img width="225" alt="Screen Shot 2020-11-08 at 22 33 04" src="https://user-images.githubusercontent.com/23438455/98482434-5ffb6a00-2212-11eb-96cc-1e6aaf3c850e.png">

* Examined the The Fast Gradient Sign Method
* Showed what The Fast Gradient Sign Method looks like in PyTorch.

#### Sections where I have trouble:
Interpretation below in Chapter 2: 

<img width="796" alt="Screen Shot 2020-11-08 at 01 01 56" src="https://user-images.githubusercontent.com/23438455/98452182-00dc1d80-215e-11eb-994d-9014974d5906.png">


### Next Week:
I will try to complete whole tutorial and get a baseline knowledge for further research about the topic. 