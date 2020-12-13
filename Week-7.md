Started implementation of data augmentation and contrastive loss part according to [RoCL](https://arxiv.org/pdf/2006.07589.pdf).
* Integrated data_utils from [SimCLR](https://github.com/google-research/simclr/blob/master/tf2/data_util.py) implementation
* Completed Tensorflow 2 quick start [tutorial](https://www.tensorflow.org/tutorials/quickstart/beginner) 
* Integrated CNN from tutorial and redesigned layers according to dataset.
* Implemented stochastic image augmentation
* Implemented contrastive loss but could not feed CNN (Not completed, could not solve errors)
* Created [colab](https://colab.research.google.com/drive/1hBEadsqYeLp39Q_2HARvj5JkWckEHx2d?usp=sharing) for development and integrated Github
* Source code is available at [dev](https://github.com/sadiuysal/Cmpe491-sadiuysal/tree/dev) branch.

Next Week :
* I will try to feed the CNN with augmented images and solve contrastive loss function errors 

Links:
* https://www.tensorflow.org/tutorials/images/data_augmentation
* https://github.com/google-research/simclr/blob/master/tf2/data_util.py
* https://www.tensorflow.org/tutorials/quickstart/beginner