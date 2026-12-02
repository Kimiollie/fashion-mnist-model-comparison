# Fashion-MNIST: comparing classic machine learning models

I classify Fashion-MNIST clothing images into 10 categories with three classic machine learning models: logistic regression, random forest and a support vector classifier (SVC). I tune each model, compare them on a validation set, and test only the best one on the test set. Then I use PCA to check how much faster the training gets when the images are made smaller.

![Example images](images/sample_images.png)

## Results

| Model | Validation accuracy | Training time |
|---|---|---|
| Logistic regression | 84.1% | 3.5 s |
| Random forest | 88.1% | 23.8 s |
| **SVC (RBF kernel)** | **90.2%** | 131.9 s |

The best model, **SVC**, reaches **89.2% accuracy on the test set**. This matches the official Fashion-MNIST benchmark for these models.

![Model comparison](images/model_comparison.png)

*Training times were measured on a 2-core machine. They will be different on yours.*

## Where the model makes mistakes

![Confusion matrix](images/confusion_matrix_svc.png)

- Trousers, bags and shoes are easy: about 96–98% correct, because their shapes are very different.
- **Shirt is the hardest class** (69% recall). It is mixed up with T-shirt, Pullover and Coat. They all have similar outlines, and at 28×28 pixels small details like buttons or collars are barely visible.
- Shoes are only confused with other shoes, almost never with clothing.

## Making training faster with PCA

I reduced the 784 pixels with PCA and trained the random forest again:

| Explained variance | Components | Validation accuracy | Training time |
|---|---|---|---|
| 0.6 | 5 | 75.3% | 4.0 s |
| **0.8** | **24** | **86.0%** | **8.2 s** |
| 0.9 | 84 | 86.6% | 18.3 s |
| 0.95 | 187 | 86.2% | 29.1 s |
| All pixels | 784 | 88.1% | 23.8 s |

**24 components keep most of the accuracy at about a third of the training time.** With only 5 components the images become blurry, and the details that separate similar clothes are lost:

![PCA reconstruction](images/pca_reconstruction.png)

## Method

- **Data:** 70,000 images of 28×28 pixels. The first 60,000 are for development, split 70/30 into training and validation. The last 10,000 are the test set.
- **Scaling:** StandardScaler, fit on development data only, so nothing from the test set leaks into training.
- **Tuning:** GridSearchCV with 3-fold cross-validation. Logistic regression and SVC are tuned on a 5,000-image subset because they are slow, then retrained on the full training set.
- **Model choice:** the model with the best validation accuracy is tested once on the test set.

## How to run

```bash
git clone https://github.com/Kimiollie/fashion-mnist-model-comparison.git
cd fashion-mnist-model-comparison
pip install -r requirements.txt
jupyter notebook notebooks/fashion_mnist_comparison.ipynb
```

The dataset is downloaded automatically from OpenML the first time. The full notebook takes about 15–20 minutes to run, mostly because of the SVC.

## Next step

Train a small convolutional neural network (CNN). The classic models treat each image as a flat list of 784 numbers and ignore which pixels are next to each other. A CNN uses this, and CNNs usually reach 93% or more on Fashion-MNIST.

## Tools

Python, scikit-learn, NumPy, Matplotlib, Jupyter
