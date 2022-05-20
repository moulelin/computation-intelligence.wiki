# **[Multi-Scale U-Shape MLP for Hyperspectral Image Classification](https://ieeexplore.ieee.org/abstract/document/9674858)**
## 1.Abstract
&emsp;&ensp;Hyperspectral images have significant applications in various domains, since they register numerous semantic and spatial information in the spectral band with spatial variability of spectral signatures. Two critical challenges in identifying pixels of the hyperspectral image are respectively representing the correlated information among the local and global, as well as the abundant parameters of the model. To tackle this chal- lenge, we propose a Multi-Scale U-shape Multi-Layer Perceptron (MUMLP) a model consisting of the designed MSC (Multi-Scale Channel) block and the UMLP (U-shape Multi-Layer Perceptron) structure. MSC transforms the channel dimension and mixes spectral band feature to embed the deep-level representation adequately. UMLP is designed by the encoder-decoder structure with multi-layer perceptron layers, which is capable of com- pressing the large-scale parameters. Extensive experiments are conducted to demonstrate our model can outperform state-of- the-art methods across-the-board on three wide-adopted public datasets, namely Pavia University, Houston 2013 and Houston 2018.
> Key words : Hyperspectral Image (HSI), Multi-Scale Shape, Multi-Layer Perceptron, Compression Model.
## 2.Relevent work
### 2.1. Deep learning for classification
Deep Learning for Hyperspectral Image Analysis and classification. 
Basically, the paper is about the field of hyper spectral image processing, this is why I choose this name for my work. Specifically,this file is not an explanation or illustration of the paper. It is more like a exploration about hyper spectral image classification using deep learning techniques. This is version one, and if this can make the retake status pass, there would not be a version two. If not, please provide some feedback and I will make changes and modifications carefully based on the feedback. Last but not least, I am so grateful that I was offered this retake chance and also with a kind deadline. This work is based on the book《Deep Learning for Hyperspectral Image Analysis and classification》

### Introduction to Hyperspectral Images

Now imagine a normal <u>three-channel RGB</u> picture, it is a combination of <u>Red Green Blue</u>. Black is at the origin and white is at the corner furthest from the origin.The different colors in this model are points on or inside the cube,and are defined by vectors extending from the origin.

All the values of R,G and B are assumed to be in the range [0,1]. The <u>reflectance_wavelength</u> of a normal RGB image is like a <u>discrete</u> function with only three points which is exactly corresponding to red green blue value.

<center class="third">
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220518223413909.png" alt="image-20220518223413909" style="zoom:10%;width=50%" />
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220518223606399.png" alt="image-20220518223606399" style="zoom:10%;width=50%" />
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220518223819253.png" alt="image-20220518223819253" style="zoom:20%;width=50%" />
</center>


 **what is a Hyper spectral Image?** Well, a normal RGB image has three channels while <u>a hyper spectral image can have hundreds of channels</u>.The <u>reflectance_wavelength</u> of a normal hyper spectral image is like a <u>"continuous"</u> function.

<center class="third">
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220518224540856.png" alt="image-20220518224540856" style="zoom:10%;width=50%" />
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220518224616401.png" alt="image-20220518224616401" style="zoom:10%;width=50%" />
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220518224651545.png" alt="image-20220518224651545" style="zoom:10%;width=50%" />
</center>


I think everyone agrees here that hyper spectral image provides us with more information than a normal RGB image does. <u>More colors, more information.</u> Just think about that an x-ray image can provide information which is beyond what we see, becuase <u>human eyes can only sense visible wavelength</u>. A hyper spectral image is able to capture a <u>wider range</u> of wavelength.

<center class="third">
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220518225620202.png" alt="image-20220518225620202" style="zoom:18%;" />
</center>


**Then what kind of information does HSI provide us? How can we do with it?**

HSI have been widely used in analyzing the earth’s surface due to its <u>high distinctive capability to classify and discriminate different materials</u>, which in turn has opened new doors for a vast range of applications such as <u>mineral detection, precision farming, urban planning, environmental monitoring and management, and surveillance.</u> For example,<u>remote sensing scene</u> can also be seen as a pile of scenes taken in <u>diverse wavelengths</u> (spectral channels), which results in a <u>hyperspectral image</u>. Specifically, each spectral channel of the hyperspectral data cube represents a gray-level image as presented in below. The size of the 3D data cube is *L*1 × *L*2 × *S* where *L*1 × *L*2 is the size of each spectral channel while *S* is the total count of spectral bands. More specifically, hyperspectral scene is divided into spectral and spatial characteristics.

<center class="third">
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220518231340206.png" alt="image-20220518231340206" style="zoom:25%;width:50%" />
</center>

### Challenges in Hyperspectral Image Classification

1. <u>Effect of noise and other atmospheric factors</u>. Atmospheric factors can affect light, and light can affect the final imaging results, which may result in the same object having different spectral features when illuminated by different light sources.
2. <u>Curse of dimensionality</u>. Huge model parameters and difficulties when preparing traning dataset come together with the high dimensions.
3. <u>Integration of spectral-spatial information</u>.Spatial and spectral domains are entirely different, each carries distinctive characteristics and properties, how to merge the spectral and spatial information for effective classification is still a challenge.
4. Classification of Diverse Classes in the Presence of <u>Limited Training data.</u>

### Deep Learning Based HSI Classification Techniques

Based on the challenges mentioned before,researchers have developed multiple deep learning based classification methods for HSI. All the challenges are hard challenges,but <u>integrating spatial information along with spectral channels in the HSI classification process</u> is of paramount importance. Focus on this challenge, deep learning techniques can be split into two major groups established on the integration of spatial information and nature of network:

**Integration of spatial information prior to classification**

- Stacked auto-encoder based HSI classification
- Deep Belief Network based HSI classification
- PCANet based HSI classification

**Integration of spatial information after classification**

- Stacked auto-encoder and Hidden Markov Random field based HSI classification
- Deep Belief Network based HSI classification
- segmented DBN based HSI classification

### General framework

It comprises <u>three main phases</u>, preprocessed input data, hierarchical multi-layer core deep model, and the extracted output features and classification. In the first phase, the input vector comprises of either spectral feature vector, spatial feature vector, or spectral-spatial feature vector combined.



<center class="third">
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220518233549168.png" alt="image-20220518233549168" style="zoom:5%;;width=30%" />
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220519004942484.png" alt="image-20220519004942484" style="zoom:15%;" />
</center>


#### Noise Detection and Removal

<u>Noise</u> in HSI can be grouped into <u>two</u> main classes [19]: random noise and fixed-pattern noise.

<u>Existing noise-estimation methods</u> can mainly be classified into <u>three</u> types: block- based, filter-based, and their combination.

The hyperspectral image consists of <u>hundreds</u> of spectral channels with a <u>significant amount of redundancy and noise</u> that not only makes the subsequent analysis of HSI, really <u>challenging and difficult</u> but also degrades the performance of subsequent classification algorithms.Channels with dissimilar possessions and features are required for different applications. From these classified channels on the <u>basis of characteristics</u>, it is possible to select the <u>subsets</u> of channels. <u>As an example, the channels with dissimilar features are required for object detection, classification, denoising, noise estimation, and channel selection.</u> On the basis of the movement of boundary movement or boundary adjustment trifactor criteria with the utilization of local structural regularity and self-similarity, the suggested approach, allows the classification of bands based on the level of information contained in each channel. For the consequent applications, issues can also be solved with efficient channel characterization. <u>In a word, it is possible to do a clustering based on the characteristics of channels to filter the useful channels for HSI classification.</u>

#### Hyperspectral Image Spatial Feature Extraction via Segmentation

**The Automatic Segmentation process** completely and effectively <u>explores both spectral and spatial characteristics and spectral relation in neighboring channels.</u> Furthermore, it keeps the dimensional of the HSI data intact that results in exploiting each and every channel for useful correlation and spatial dependencies.It is established on the HSI object edge detection/movement characteristics. Each spectral channel in HSI contains a unique signature for each earth surface material.<u>Dividing the hyperspectral image into $N$ grouped channels</u> and apply the assessment procedure on each group of channels autonomously. Weighted criteria (which is developed on many edge movement factors) is developed and used to extract valuable information enclosed in each channel for segmentation purpose.

More specifically, the automatic segmentation process can be conceptually divided into the following main steps:

1. <u>Divide initial hyperspectral $M$ channel image into $\frac{M}{N}$ N-channel groups.</u> 
2. For each Group of channels, perform the following steps:

Place m initial seeds for m classes in the image.

Based on the seeds, divide the <u>region</u> into m initial hexagonal segments/<u>clusters</u>.

Repeat over the subsequent elementary stages till no additional development is conceivable, i.e., no pixel going to a diverse segment.

- Compute the <u>class centroid</u> of each initial divided segment/cluster.
- Compute the <u>gradient</u> of current boundary pixels of each segment/cluster.
- Compute the <u>straightness factor</u> for each cluster boundary.
- Based on the equation, compute the <u>measurement of similarity</u>, i.e., the force of attraction/repulsion between each class centroid and its edge parts.

3. For each channel cluster,allocate weight to every edge pixel conferring to convinced criteria, to assign pixels which reflects an actual edge.

4. <u>Merge $N$ channel to obtain a weighted segmentation of HSI.</u>

#### Deep Learning Based HSI Classification methods

##### Stacked auto-encoder

<u>Auto-encoder</u> is unsupervised deep learning architecture that perform regeneration of the <u>representation</u> that it receives as an input with compression. <u>Input and output layers in auto-encoder have the same size.</u> The purpose of an auto-encoder is to acquire a compressed distributed depiction for the given input, typically for the purpose of dimensionality reduction and feature extraction. <u>Stacked Auto-Encoder (SAE)</u> is the extension of auto-encoder procedure.It learns a hidden feature from input. For instance, <u>if we use the hidden layer that is much smaller than the input layer</u>, it means auto-encoder is going to <u>compress</u> the information, <u>ignore</u> the part of input that is <u>not useful</u> for reconstructing it and <u>focuses on</u> the part of the input that is more important to extract from it, for subsequent reconstruction. Therefore, it could be used to <u>extract meaning full feature for classification.</u>

<center class="third">
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220519023253583.png" alt="image-20220519023253583" style="zoom:10%;" />
</center>


 A <u>general flowchart</u> of the framework is presented in below, which consists of <u>three</u> main phases: <u>first,</u> boundary adjustment based channel selection approach is utilized to select the most discriminative and informative channels. <u>Secondly,</u> adaptive boundary movement based segment approach is employed to partition the scene into spatially similar regions. <u>Thirdly,</u> the resulted segmented boundaries are used as adaptive windows for computing SAE-based shallow and deep features. <u>Next,</u> learned spectral-spatial features are fed into multinomial logistic regression (MLR) for classification. 

<center class="third">
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220519022612901.png" alt="image-20220519022612901" style="zoom:15%;" />
</center>


##### Deep Belief Network

**A Deep Belief Network** can be observed from a perspective of layers of neural network which is generative in nature. Each part consists of Restricted Boltzmann Machine (RBM). It comprises a layer for data input and a hidden layer. <u>Hidden layer learn parameters to characterize data that detect higher order relationship between the received information</u> shown in below.

<center class="third">
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220519025118152.png" alt="image-20220519025118152" style="zoom:10%;" />
</center>

The entire procedure can be explained in steps as

1. Given data is utilized to make the train the individual layer of DBN. In order to train the particular layer, Contrastive Divergence (CD) is exploited.
2. Utilize the yield of the primary layer as a contribution for a second consecutive layer. Train the next layer in a similar manner.
3. Apply reiteration to 1 and 2 for a numerous number of layers as per requirement.
4. All resulted parameters should be fine tuned with the aid of available training data. Any classifier can be exploited for the given problem. We utilized Logistic Regression (LR) as a classifier.

This framework represents a distinguishing contextually modified deep belief net(SDBN) that effectually <u>employs contextual characteristics</u> inside spectrally matching adjacent pixels <u>for hyperspectral scene classification.</u> In the developed framework, scene is initially partitioned into flexible edge regulation rooted contextually comparable areas that possess the same spectral characteristics, succeeding a structural feature mining and classification is commenced utilizing Deep Belief Network (DBN) rooted outcome merging technique <u>that joins contextually partitioned contextual and spectral data into a DBN network for improved spectral-spatial hyperspectral scene classification.</u> 

<center class="third">
<img src="https://github.com/moulelin/computation-intelligence/blob/master/pics/image-20220519024853299.png" alt="image-20220519024853299" style="zoom:15%;" />
</center>


### Dataset

1. Indian Pine: AVIRIS Dataset
2. Pavia University: ROSIS Dataset
3. Houston Image: AVIRIS Dataset
4. Salinas Valley: AVIRIS Dataset
5. Moffett Image: AVIRIS Dataset
6. Washington DC Mall Hyperspectral Dataset

### Classification Evaluation Measures

1. Overall accuracy (OA): OA is the percentage of pixels correctly classified.
2. Average accuracy (AA): AA is the mean of all the class-specific accuracies over the total number for classes for the specific image.
3. Kappa Coefficient (k): Kappa (k) is a degree of agreement between predicted class accuracy and reality. Generally, it is considered more robust than OA and AA.
### 2.2. Machine learning for classification
Machine learning is a field of study and is concerned with algorithms that learn from examples.
A common job of machine learning algorithms is to recognize objects and being able to separate them into categories. This process is called classification, and it helps us segregate vast quantities of data into discrete values, i.e. :distinct, like 0/1, True/False, or a pre-defined output label class.

#### What is Supervised Learning?
Before we dive into _Classification_, let’s take a look at what _Supervised Learning_ is. Suppose you are trying to learn a new concept in maths and after solving a problem, you may refer to the solutions to see if you were right or not. Once you are confident in your ability to solve a particular type of problem, you will stop referring to the answers and solve the questions put before you by yourself.

This is also how Supervised Learning works with machine learning models. In Supervised Learning, the model learns by example. Along with our input variable, we also give our model the corresponding correct labels. While training, the model gets to look at which label corresponds to our data and hence can find patterns between our data and those labels.

Some examples of Supervised Learning include:

* It classifies spam Detection by teaching a model of what mail is spam and not spam.
* Speech recognition where you teach a machine to recognize your voice.
* Object Recognition by showing a machine what an object looks like and having it pick that object from among other objects.

We can further divide Supervised Learning into the following:

![SL subdivision](https://www.simplilearn.com/ice9/free_resources_article_thumb/supervised.JPG)


#### What is Classification?
Classification is defined as the process of recognition, understanding, and grouping of objects and ideas into preset categories a.k.a “sub-populations.” With the help of these pre-categorized training datasets, classification in machine learning programs leverage a wide range of algorithms to classify future datasets into respective and relevant categories.Classification algorithms used in machine learning utilize input training data for the purpose of predicting the likelihood or probability that the data that follows will fall into one of the predetermined categories. One of the most common applications of classification is for filtering emails into “spam” or “non-spam”, as used by today’s top email service providers.

![](https://www.simplilearn.com/ice9/free_resources_article_thumb/classification.JPG) 

In short, classification is a form of “pattern recognition,”. There are many different types of classification algorithms for modeling classification predictive modeling problems. We will look learn about them too in next sections. However let's first check 4 different types of classification problems. They are:
* **Binary Classification**
* **Multi-Class Classification**
* **Multi-Label Classification**
* **Imbalanced Classification**

#### Binary Classification

Binary classification refers to those classification tasks that have two class labels.

![](https://machinelearningmastery.com/wp-content/uploads/2020/01/Scatter-Plot-of-Binary-Classification-Dataset.png)

For example:

* Email spam detection (spam or not).
* Churn prediction (churn or not).
* Conversion prediction (buy or not).
Typically, binary classification tasks involve one class that is the normal state and another class that is the abnormal state.

For example “not spam” is the normal state and “spam” is the abnormal state. Another example is “cancer not detected” is the normal state of a task that involves a medical test and “cancer detected” is the abnormal state.

The class for the normal state is assigned the class label 0 and the class with the abnormal state is assigned the class label 1.

It is common to model a binary classification task with a model that predicts a _Bernoulli probability distribution_ for each example.

The Bernoulli distribution is a discrete probability distribution that covers a case where an event will have a binary outcome as either a 0 or 1. For classification, this means that the model predicts a probability of an example belonging to class 1, or the abnormal state.

Popular algorithms that can be used for binary classification include:

* Logistic Regression
* k-Nearest Neighbors
* Decision Trees
* Support Vector Machine
* Naive Bayes

Some algorithms are specifically designed for binary classification and do not natively support more than two classes; examples include Logistic Regression and Support Vector Machines.

#### Multi-Class Classification

Multi-class classification refers to those classification tasks that have more than two class labels.
![](https://miro.medium.com/max/1506/1*JAXmOAImcf683aXaBDPPVg.jpeg)

For example:

* Face classification.
* Plant species classification.
* Optical character recognition.

Unlike binary classification, multi-class classification does not have the notion of normal and abnormal outcomes. Instead, examples are classified as belonging to one among a range of known classes.

The number of class labels may be very large on some problems. For example, a model may predict a photo as belonging to one among thousands or tens of thousands of faces in a face recognition system.

Problems that involve predicting a sequence of words, such as text translation models, may also be considered a special type of multi-class classification. Each word in the sequence of words to be predicted involves a multi-class classification where the size of the vocabulary defines the number of possible classes that may be predicted and could be tens or hundreds of thousands of words in size.

It is common to model a multi-class classification task with a model that predicts a _Multinoulli probability distribution_ for each example.

The Multinoulli distribution is a discrete probability distribution that covers a case where an event will have a categorical outcome, e.g. K in {1, 2, 3, …, K}. For classification, this means that the model predicts the probability of an example belonging to each class label.

Many algorithms used for binary classification can be used for multi-class classification.

Popular algorithms that can be used for multi-class classification include:

* k-Nearest Neighbors.
* Decision Trees.
* Naive Bayes.
* Random Forest.
* Gradient Boosting.
Algorithms that are designed for binary classification can be adapted for use for multi-class problems.

#### Multi-Label Classification
Multi-label classification refers to those classification tasks that have two or more class labels, where one or more class labels may be predicted for each example.

![](https://miro.medium.com/max/1400/1*KwoCU9zbIAu530NAZQQQaw.jpeg)

Consider the example of photo classification, where a given photo may have multiple objects in the scene and a model may predict the presence of multiple known objects in the photo, such as “bicycle,” “apple,” “person,” etc.

This is unlike binary classification and multi-class classification, where a single class label is predicted for each example.

It is common to model multi-label classification tasks with a model that predicts multiple outputs, with each output taking predicted as a Bernoulli probability distribution. This is essentially a model that makes multiple binary classification predictions for each example.

Classification algorithms used for binary or multi-class classification cannot be used directly for multi-label classification. Specialized versions of standard classification algorithms can be used, so-called multi-label versions of the algorithms, including:

* Multi-label Decision Trees
* Multi-label Random Forests
* Multi-label Gradient Boosting
Another approach is to use a separate classification algorithm to predict the labels for each class.

#### Imbalanced Classification
Imbalanced classification refers to classification tasks where the number of examples in each class is unequally distributed.
![](https://machinelearningmastery.com/wp-content/uploads/2019/11/Scatter-Plots-of-an-Imbalanced-Classification-Dataset-with-Different-Numbers-of-Clusters.png)

Typically, imbalanced classification tasks are binary classification tasks where the majority of examples in the training dataset belong to the normal class and a minority of examples belong to the abnormal class.

For example:

* Fraud detection.
* Outlier detection.
* Medical diagnostic tests.
These problems are modeled as binary classification tasks, although may require specialized techniques.

#### Classification Terminologies In Machine Learning

**Classifier** – It is an algorithm that is used to map the input data to a specific category.

**Classification Model** – The model predicts or draws a conclusion to the input data given for training, it will predict the class or category for the data.

**Feature** – A feature is an individual measurable property of the phenomenon being observed.

**Binary  Classification** – It is a type of classification with two outcomes, for eg – either true or false.

**Multi-Class Classification** – The classification with more than two classes, in multi-class classification each sample is assigned to one and only one label or target.

**Multi-label Classification** – This is a type of classification where each sample is assigned to a set of labels or targets.

**Initialize** – It is to assign the classifier to be used for the

**Train the Classifier** – Each classifier in sci-kit learn uses the fit(X, y) method to fit the model for training the train X and train label y.

**Predict the Target** – For an unlabeled observation X, the predict(X) method returns predicted label y.

**Evaluate** – This basically means the evaluation of the model i.e classification report, accuracy score, etc.

#### Top 6 Machine Learning Algorithms for Classification
#### 1. Logistic Regression

_Logistic regressio_n is a calculation used to predict a binary outcome: either something happens, or does not. This can be exhibited as Yes/No, Pass/Fail, Alive/Dead, etc. 

Independent variables are analyzed to determine the binary outcome with the results falling into one of two categories. The independent variables can be categorical or numeric, but the dependent variable is always categorical. Written like this:

`P(Y=1|X) or P(Y=0|X)`

It calculates the probability of dependent variable Y, given independent variable X. 

This can be used to calculate the probability of a word having a positive or negative connotation (0, 1, or on a scale between). Or it can be used to determine the object contained in a photo (tree, flower, grass, etc.), with each object given a probability between 0 and 1.
 
![](https://miro.medium.com/max/587/1*25whI_Jt8LQIHhF6ds-j6Q.png)


#### 2. Naive Bayes
_Naive Bayes_ calculates the possibility of whether a data point belongs within a certain category or does not. In text analysis, it can be used to categorize words or phrases as belonging to a preset “tag” (classification) or not. For example:

![](https://monkeylearn.com/static/2272681807936c3b76f89e3c257e4fd9/68911/table.webp)

To decide whether or not a phrase should be tagged as “sports,” you need to calculate:

![](https://monkeylearn.com/static/9d54d63a43976955f315419a1d8efb48/8b94e/formula.webp)

Or… the probability of A, if B is true, is equal to the probability of B, if A is true, times the probability of A being true, divided by the probability of B being true.

#### 3. K-nearest Neighbors
_K-nearest neighbors (k-NN)_ is a pattern recognition algorithm that uses training datasets to find the k closest relatives in future examples. 

![](https://miro.medium.com/max/585/1*-IOhINAS4oEFJnutXGHJDA.png)

When k-NN is used in classification, you calculate to place data within the category of its nearest neighbor. If k = 1, then it would be placed in the class nearest 1. K is classified by a plurality poll of its neighbors.

#### 4. Decision Tree
_A decision tree_ is a supervised learning algorithm that is perfect for classification problems, as it’s able to order classes on a precise level. It works like a flow chart, separating data points into two similar categories at a time from the “tree trunk” to “branches,” to “leaves,” where the categories become more finitely similar. This creates categories within categories, allowing for organic classification with limited human supervision.

To continue with the sports example, this is how the decision tree works:

![](https://monkeylearn.com/static/b42ef5448b11ec2f2ec20ca7f97cbb3c/3a471/decision-tree-sports.webp)


#### 5. Random Forest
_The random forest_ algorithm is an expansion of decision tree, in that you first construct a multitude of decision trees with training data, then fit your new data within one of the trees as a “random forest.”

![](https://miro.medium.com/max/665/1*fsy57DtqUR_UDOTQKtghkw.png)

It, essentially, averages your data to connect it to the nearest tree on the data scale. Random forest models are helpful as they remedy for the decision tree’s problem of “forcing” data points within a category unnecessarily. 
`

#### 6. Support Vector Machines
_A support vector machine (SVM)_ uses algorithms to train and classify data within degrees of polarity, taking it to a degree beyond X/Y prediction. 

For a simple visual explanation, we’ll use two tags: red and blue, with two data features: X and Y, then train our classifier to output an X/Y coordinate as either red or blue.

![](https://monkeylearn.com/static/93a102a9b7b96d9047212e15b627724b/d8712/svm-example-1.webp)



**Sources that I used while making this tutorial**:
1. https://www.edureka.co/blog/classification-in-machine-learning/#:~:text=MNIST%20Digit%20Classification-,What%20is%20Classification%20In%20Machine%20Learning,as%20target%2C%20label%20or%20categories.
2. https://www.simplilearn.com/tutorials/machine-learning-tutorial/classification-in-machine-learning
3. https://machinelearningmastery.com/types-of-classification-in-machine-learning/
4. https://monkeylearn.com/blog/classification-algorithms/
5. https://towardsdatascience.com/top-machine-learning-algorithms-for-classification-2197870ff501
6. https://machinelearningmastery.com/imbalanced-classification-is-hard/
7. https://medium.com/@saugata.paul1010/a-detailed-case-study-on-multi-label-classification-with-machine-learning-algorithms-and-72031742c9aa
8. https://www.sunhotsell.com/?category_id=4126026
## 3. Proposed
&emsp;&ensp;We transformed the segmentation into a classification task in the proposed method, working on pixel-wise classification instead of patch segmentation. It outputs each pixel of hyperspectral will form an image-like patch. Each row represents a different feature expression of each pixel generated by convolution, hereinafter reference as: Pixel-C. Each column represents the generalization of the original pixel channel value, hereinafter reference as: Gen-C. MSC mainly contains two parts: one with MSC applied to extract the features of Pixel-C, similar with pooling operation, and one with MSC employed to mix Gen-C information. For hyperspectral image, its size is ˜I H×W×C. C is the number of spectral bands, H and W are the image height and width respectively. The random method shuffled all the pixels and excluded background, adopted to sample each pixel randomly. It is described as follows:
<br>
&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;&ensp;&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;&emsp;&ensp;<img src="http://chart.googleapis.com/chart?cht=tx&chl=\Large {{\mathbf{I}}^{\mathbf{B}\times 1\times \mathbf{C}}}={{\mathbf{S}}_{\mathbf{k}}}\left( {{{\tilde{\mathbf{I}}}}^{\mathbf{B}\times \mathbf{H}\times \mathbf{W}\times \mathbf{C}}} \right)" style="border:none;">
<br>
S is a random function, and B represents the batch size. k denotes the sampling range, which determines whether it is the training or test set. On the whole, the input data is a pixel point rather than a patch.  
&emsp;&ensp;The Gen-C of pixels features U∗,j,∗ relies on the number of pixel classes cls. The size of the convolution kernel is 1 × 1. We adopted a convolutional layer with a small parameter to generalize each pixel into a deeper semantic level.   
&emsp;&ensp;For UMLP block, it is composed of MixerBlock, U-shape interpret and skip connection modules, respectively. Stacking the 
&emsp;&ensp;MSC layer to get a higher receptive field, the input (U∗,j,∗) has global feature information on both the PixelC dimension and Gen-C. The MixerBlock module mixes semantic information in two directions through two MLP layers and then extracts Pixel-C dimension features through one MLP (reduced dimension).  
For U-shape interpret module, the value of i is halved with one layer of the encoder, and we employed a three-layer to extract more features for each pixel. Then we also have decoder operation with skip connection to mix spatial position with encoder features  
&emsp;&ensp;The Pixel-C dimension only embeds one feature of pixels. We employ, therefore, convolution operation with 1 × 1 size of the kernel, which extracts more semantic features in which embedded various information to generalize each pixels channel and named Gen-C.
## 4.Conclusion
 - According to the idea of our model. MUMLP is constituted of MSC (Multi-scale channel) block and UMLP (U-shape’s Multi-Layer Perceptron) block. And the main contributions of our work in this letter is that its parameter scale is only 0.817M. What’s more, to enhance each pixels feature expression, we proposed the MSC block that transforms the channel dimension to 2 n (n is an integer) to unify the channel data of different datasets. The 1×1 convolution operation can easily excavate deeper, was adopted to expands the representation of various features of the pixel to obtain the distribution of multiple dimensions. stacking MSC-2 to get deeper receptive fields of module employed for Gen-C channels is a tack strategy for features extracted of entirety model, which solves the bottleneck of crucial information loss without causing parameter explosion.
 - In addition, MUMLP solves the drawback of MLPMixer’s poor expressive ability according to an encoderdecoder structure to effectively increase the model’s embedding ability for deep semantic information. MultiLayer perceptron is a simple, but efficient when variant features contain in the previous phase to next, which does not involve complex multiplication, and its size is only 0.817M. Unlikely normal U-Net, each step existed one process only, this component designate three different steps, including one rotation and two MLP operations. The skip connection combines deeply semantic information and spatial information. The U-block will improve the discriminant performance of different features types and for each class. 


## 5.Presentation
<img width="658" alt="image" src="https://user-images.githubusercontent.com/59194373/168040822-c6ab8c65-4154-48e7-b403-b7d766caea5b.png">
<img width="671" alt="image" src="https://user-images.githubusercontent.com/59194373/168040715-f9926869-9be5-4729-bc41-3dc92ee7fe92.png">
<img width="699" alt="image" src="https://user-images.githubusercontent.com/59194373/168040897-fc25e260-9487-41e0-a51c-31bf3a7cb6c7.png">
<img width="674" alt="image" src="https://user-images.githubusercontent.com/59194373/168040942-c00ee604-9e54-4cc5-bb67-464408038a3a.png">
<img width="749" alt="image" src="https://user-images.githubusercontent.com/59194373/168040972-23d14218-aaaf-4b49-b4d4-0303037407a0.png">
<img width="788" alt="image" src="https://user-images.githubusercontent.com/59194373/168041011-1c5f0348-ba92-49d5-b505-6de04b1b9a10.png">
<img width="615" alt="image" src="https://user-images.githubusercontent.com/59194373/168041040-9f7e8619-06c1-4a1c-82c1-0609c069c3da.png">
<img width="624" alt="image" src="https://user-images.githubusercontent.com/59194373/168041059-5f4057f1-307e-4a6f-98fe-a7af9b6b4247.png">
<img width="679" alt="image" src="https://user-images.githubusercontent.com/59194373/168041089-fac63e59-b704-42c7-be00-99b9811d6812.png">
<img width="874" alt="image" src="https://user-images.githubusercontent.com/59194373/168041109-1fc87d34-7a93-46ac-8c8b-4b1865de02cf.png">
<img width="656" alt="image" src="https://user-images.githubusercontent.com/59194373/168041124-300e13e7-996d-4029-bb92-480192b941ee.png">
<img width="865" alt="image" src="https://user-images.githubusercontent.com/59194373/168041150-c86445f4-6c65-4d7e-90f8-3bcc5ac5cd4f.png">
<img width="718" alt="image" src="https://user-images.githubusercontent.com/59194373/168041175-786a5e25-780b-4b9b-8c35-684192ba5a6f.png">
<img width="654" alt="image" src="https://user-images.githubusercontent.com/59194373/168041199-8ad9803d-3454-43eb-a9bc-ee37dd77fc7d.png">
<img width="665" alt="image" src="https://user-images.githubusercontent.com/59194373/168041219-e9ca35b7-6ee0-4008-98ec-180a93bf831d.png">
<img width="654" alt="image" src="https://user-images.githubusercontent.com/59194373/168041242-f1afe0e0-5bfa-4418-a8ca-eb5f4f5ebd25.png">
<img width="678" alt="image" src="https://user-images.githubusercontent.com/59194373/168041277-b9379b9c-f63e-4c4f-90bc-43d63fac32d6.png">
<img width="442" alt="image" src="https://user-images.githubusercontent.com/59194373/168041343-5e6c93df-7072-44c4-a6c4-4ccd014d3ed8.png">
<img width="591" alt="image" src="https://user-images.githubusercontent.com/59194373/168041369-e0e6a05e-3d59-4a0a-bbdb-e2b5a1c08d8f.png">
<img width="378" alt="image" src="https://user-images.githubusercontent.com/59194373/168041388-503ff71d-88c1-4e82-b15f-f14000cc07d4.png">
<img width="472" alt="image" src="https://user-images.githubusercontent.com/59194373/168041410-13513d35-d996-47dc-9701-30dbe3760963.png">
<img width="685" alt="image" src="https://user-images.githubusercontent.com/59194373/168041430-fd6dd348-17fb-4cd4-bc87-959e5102c90a.png">
<img width="592" alt="image" src="https://user-images.githubusercontent.com/59194373/168041447-edab1337-62db-4b17-b4b9-3798ece53639.png">
<img width="747" alt="image" src="https://user-images.githubusercontent.com/59194373/168041457-26ff2531-151e-4571-bb12-45dcbafc1976.png">
<img width="654" alt="image" src="https://user-images.githubusercontent.com/59194373/168041481-b3db39f5-f6c5-4aa0-b175-44eede89bfce.png">


