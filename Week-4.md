I studied below SimCLR implementation and explanation links, since the proposed "Contrastive Learning with Adversarial Examples" algorithm looks similar to me. I thought, I can use simCLR as a baseline for CLAE. Implementations are based on PyTorch and Tensorflow. I examined both implementations to get insights about the code part. 
But since I hadn't dealt with PyTorch and Tensorflow before, they seemed equally difficult and complicated. Documentation and comments are not very revealing either. I cloned this [simCLR repo](https://github.com/google-research/simclr) and started to examine it. As I examined the code more, I was able to see which parts to change and I wrote out them as TODO comments. I pushed the code with comments into CLAE branch. I also tried to setup necessary environment to run simCLR but I failed. I may need to use google cloud computing or something like that. I also need to be familiar with Tensorflow documentation more.    

Studied Links and Helpful Material:
* https://joaolage.com/notes-simclr-framework
* https://towardsdatascience.com/exploring-simclr-a-simple-framework-for-contrastive-learning-of-visual-representations-158c30601e7e
* https://medium.com/analytics-vidhya/understanding-simclr-a-simple-framework-for-contrastive-learning-of-visual-representations-d544a9003f3c
* https://github.com/sthalles/SimCLR
* https://github.com/Spijkervet/SimCLR

Simclr2 >> https://arxiv.org/pdf/2006.10029.pdf

official >> https://github.com/google-research/simclr

other implementations >> https://paperswithcode.com/paper/a-simple-framework-for-contrastive-learning