# Introduction
**Name**: Farid Ibrahimli

**Purpose**: This is my task for the retake of the assignment for _Computational Intelligence_ class. I created this tutorial for beginners to understand the basics of Classification tasks in Machine Learning.

# What is Machine Learning?
_Machine learning_ is a field of study and is concerned with algorithms that learn from examples.
A common job of machine learning algorithms is to recognize objects and being able to separate them into categories. This process is called classification, and it helps us segregate vast quantities of data into discrete values, i.e. :distinct, like 0/1, True/False, or a pre-defined output label class.

# What is Supervised Learning?
Before we dive into _Classification_, let’s take a look at what _Supervised Learning_ is. Suppose you are trying to learn a new concept in maths and after solving a problem, you may refer to the solutions to see if you were right or not. Once you are confident in your ability to solve a particular type of problem, you will stop referring to the answers and solve the questions put before you by yourself.

This is also how Supervised Learning works with machine learning models. In Supervised Learning, the model learns by example. Along with our input variable, we also give our model the corresponding correct labels. While training, the model gets to look at which label corresponds to our data and hence can find patterns between our data and those labels.

Some examples of Supervised Learning include:

* It classifies spam Detection by teaching a model of what mail is spam and not spam.
* Speech recognition where you teach a machine to recognize your voice.
* Object Recognition by showing a machine what an object looks like and having it pick that object from among other objects.

We can further divide Supervised Learning into the following:

![SL subdivision](https://www.simplilearn.com/ice9/free_resources_article_thumb/supervised.JPG)


# What is Classification?
Classification is defined as the process of recognition, understanding, and grouping of objects and ideas into preset categories a.k.a “sub-populations.” With the help of these pre-categorized training datasets, classification in machine learning programs leverage a wide range of algorithms to classify future datasets into respective and relevant categories.Classification algorithms used in machine learning utilize input training data for the purpose of predicting the likelihood or probability that the data that follows will fall into one of the predetermined categories. One of the most common applications of classification is for filtering emails into “spam” or “non-spam”, as used by today’s top email service providers.

![](https://www.simplilearn.com/ice9/free_resources_article_thumb/classification.JPG) 

In short, classification is a form of “pattern recognition,”. There are many different types of classification algorithms for modeling classification predictive modeling problems. We will look learn about them too in next sections. However let's first check 4 different types of classification problems. They are:
* **Binary Classification**
* **Multi-Class Classification**
* **Multi-Label Classification**
* **Imbalanced Classification**

## Binary Classification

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

## Multi-Class Classification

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

## Multi-Label Classification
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

## Imbalanced Classification
Imbalanced classification refers to classification tasks where the number of examples in each class is unequally distributed.
![](https://machinelearningmastery.com/wp-content/uploads/2019/11/Scatter-Plots-of-an-Imbalanced-Classification-Dataset-with-Different-Numbers-of-Clusters.png)

Typically, imbalanced classification tasks are binary classification tasks where the majority of examples in the training dataset belong to the normal class and a minority of examples belong to the abnormal class.

For example:

* Fraud detection.
* Outlier detection.
* Medical diagnostic tests.
These problems are modeled as binary classification tasks, although may require specialized techniques.

# Classification Terminologies In Machine Learning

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

# Top 6 Machine Learning Algorithms for Classification
### 1. Logistic Regression

_Logistic regressio_n is a calculation used to predict a binary outcome: either something happens, or does not. This can be exhibited as Yes/No, Pass/Fail, Alive/Dead, etc. 

Independent variables are analyzed to determine the binary outcome with the results falling into one of two categories. The independent variables can be categorical or numeric, but the dependent variable is always categorical. Written like this:

`P(Y=1|X) or P(Y=0|X)`

It calculates the probability of dependent variable Y, given independent variable X. 

This can be used to calculate the probability of a word having a positive or negative connotation (0, 1, or on a scale between). Or it can be used to determine the object contained in a photo (tree, flower, grass, etc.), with each object given a probability between 0 and 1.
 
![](https://miro.medium.com/max/587/1*25whI_Jt8LQIHhF6ds-j6Q.png)


### 2. Naive Bayes
_Naive Bayes_ calculates the possibility of whether a data point belongs within a certain category or does not. In text analysis, it can be used to categorize words or phrases as belonging to a preset “tag” (classification) or not. For example:

![](https://monkeylearn.com/static/2272681807936c3b76f89e3c257e4fd9/68911/table.webp)

To decide whether or not a phrase should be tagged as “sports,” you need to calculate:

![](https://monkeylearn.com/static/9d54d63a43976955f315419a1d8efb48/8b94e/formula.webp)

Or… the probability of A, if B is true, is equal to the probability of B, if A is true, times the probability of A being true, divided by the probability of B being true.

### 3. K-nearest Neighbors
_K-nearest neighbors (k-NN)_ is a pattern recognition algorithm that uses training datasets to find the k closest relatives in future examples. 

![](https://miro.medium.com/max/585/1*-IOhINAS4oEFJnutXGHJDA.png)

When k-NN is used in classification, you calculate to place data within the category of its nearest neighbor. If k = 1, then it would be placed in the class nearest 1. K is classified by a plurality poll of its neighbors.

### 4. Decision Tree
_A decision tree_ is a supervised learning algorithm that is perfect for classification problems, as it’s able to order classes on a precise level. It works like a flow chart, separating data points into two similar categories at a time from the “tree trunk” to “branches,” to “leaves,” where the categories become more finitely similar. This creates categories within categories, allowing for organic classification with limited human supervision.

To continue with the sports example, this is how the decision tree works:

![](https://monkeylearn.com/static/b42ef5448b11ec2f2ec20ca7f97cbb3c/3a471/decision-tree-sports.webp)


### 5. Random Forest
_The random forest_ algorithm is an expansion of decision tree, in that you first construct a multitude of decision trees with training data, then fit your new data within one of the trees as a “random forest.”

![](https://miro.medium.com/max/665/1*fsy57DtqUR_UDOTQKtghkw.png)

It, essentially, averages your data to connect it to the nearest tree on the data scale. Random forest models are helpful as they remedy for the decision tree’s problem of “forcing” data points within a category unnecessarily. 
`

### 6. Support Vector Machines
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


