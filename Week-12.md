* Completed integration of ResNet50 with adversarial part and Keras layers. 
* Completed implementation of adversarial examples, loss part according to [RoCL](https://arxiv.org/pdf/2006.07589.pdf).
* Solved problems about the adversarial gradient part, Model is ready to run with ResNet50 architecture. 
* Changed necessary parts to implement PGD attack.
* Source code is available at [dev](https://github.com/sadiuysal/Cmpe491-sadiuysal/tree/dev) branch.


Links:
* https://github.com/cleverhans-lab/cleverhans
* https://www.tensorflow.org/tutorials/generative/adversarial_fgsm
* https://github.com/Kim-Minseon/RoCL/blob/master/src/attack_lib.py
* https://github.com/Kim-Minseon/RoCL/blob/master/src/loss.py
* https://github.com/Kim-Minseon/RoCL/blob/master/src/rocl_train.py