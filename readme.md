# multitask Transformer-based Sequence(CNN) Prediction Model

## 1. Project Overview

**This project aims to predict a sequence of 14 geometric segments based on a large input data array and a set of summary statistics.**

**The model have been build by chose the CNN to transfer the data to better shape for the transforemr, for the statisitice the have been include by inseration by add them as linner lear to be compain with the CNN model and latter feed to the Transformer**

**This document details the final model architecture, the setup instructions, and, most importantly, the extensive debugging and refinement process that led to the current working version. The journey involved solving critical issues ranging from training loop bugs to fundamental architectural flaws and advanced loss function design.**

## 2. preprocessing and Data loader

### The target data

The data contained a lot of duplicated segments, which will cause the model to perform badly which i have deleted in the cleaning.ipynb, which can affect the model's performance

another creticl thing is that the task was not predicting the helical weld seamor the dark line that is caused from rotating coil, it rather to mimmic the algarither that have been used to labelled the data this because the uncontincity in labelled,  where we can find some line labelled with one line and in other file the same line may be labelled with two line which make AI suffer in try to learn something just not conssist

from our analysis, we find that as the cylinder circumference gets large, the segment number gets small so we have sort from the small segments to the large one to make the model learn efficiently

we also padding the short segment with zero so we can have equle shape target latter on we use mask to evel the loss in the multi-lossmodel

### The array[dim,5000]  data

after intense analysis to separate the outlier from the normal data, we find that some files are

And we also created a spread data set for the statistics, like the mean  and standard deviation and also the length of the data

we also feature engineering the wasserstein distance, which plays the role to collect the data with a similar shape and sort them against a well-known distribution, which makes the data have category characteristics. This comes as a powerful tool to make statements whether a certain data type belongs to which circumference size

    ![1758968369364](image/readme/1758968369364.png)

### Data loader

 in this, we carry the early start of training the model in the simple data set with a large circumference size at first and later on in the other batch we go to a much smaller circumference size, which make the model learn from easy to hard

**note** in the main file, the datalader is set as shuffle=True just for the test and eval the model in the production stage, this should be set as False

## 3. Model Architecture

**The final model is a multi-component network designed to capture both spatial features from the input data and contextual information from summary statistics.**

* **CNN Feature Extractor** **: I have stack three layers of Conv2 to make the model translate the information to small dim easy to handle by the transformer. This approch is more align with the circular boundary padding we have performed in the processor
* **Statistics Projection** **: A small Multi-Layer Perceptron (MLP) processes the summary statistics vector (**`<span class="selected">[B, 4]</span>`), projecting it into a higher-dimensional feature space.
* **Feature Fusion** **: The features from the CNN and the statistics are concatenated to form a single, feature vector for each of the 14 steps in the output sequence.**
* **Normalization & Positional Encoding** **:	normalization have been performed to solve the issue with the dead neuron and position encoding was needed to boost the performance of the model
* **Transformer Encoder** **: The core of the model. A multi-layer, multi-head Transformer Encoder processes the sequence of feature vectors, using its self-attention mechanism to learn the complex relationships between the different steps in the sequence.**
* **Final Decoder** **: A final linear layer maps the output of the Transformer to the desired output shape of **`<span class="selected">[B, 14, 4]</span>`.

## 4. The Debugging Journey: From a Failing Model to a Learning One

**The path to a working model involved identifying and solving a series of fundamental deep learning challenges. This section serves as a log of that process and a guide for troubleshooting similar issues.**

### Problem 1: The Loss Function Was Incomplete

* **Symptom** **: The initial model predictions that were geometrically Right (e.g., parallel lines) but in the wrong magnitude and also wrong location
  while the other hand the normal loss nn.MSELoss  was lack of geometric information .**
* **Diagnosis** **: when ues both the model get distracted and can't catch both of them at the same time make the learning noise and don't conveearge as should be  **.**
* **Solution** **: We implemented ** **Uncertainty Weighting****. This is a principled method where the model itself learns the optimal weight for each loss term during training. It does this by adding a learnable parameter for each loss, representing the model's confidence or "uncertainty" in that task. This provides stable, automatically balanced training.**
* **however: this in the end was not use due to relative  small epoch number (100) and the small data set but still recommended**

**The final loss function is:
**`<span class="selected">final_loss = (torch.exp(-log_var_pos) * loss_position + log_var_pos) + (torch.exp(-log_var_geom) * geometry_error + log_var_geom)</span>`

### Problem 2: Extreme Training Instability & The Model Stopped Learning (Loss Plateau)

* **Symptom** **: the learing was stop and the model was constracted right with the loss been calcuated right to find the reason for such bug i have use only one sample
  and run over 200 to see if the model can overfitt or not which the model did not overfit this mean that we have bug in the archtucture of the model or the loss not been update right .**
* **Diagnosis &**Solution** ** **: A critical bugs was found in the training loop.
  **A**- **nefficient Gradient Updates:** Initially, the model's weights were being updated after every  **single sample** . This created a very noisy training process that conflicted with our approach of sorting data from easy to hard. We resolved this by switching to updates once per  **batch** , which makes the gradient descent more stable and helps the model converge better.
  B - **Incorrect Tensor Shapes:** We discovered bugs where the shape of tensors being passed into the model was incorrect. This was causing a significant loss of information during the forward pass
  **C-Vanishing Gradients: The model was suffering from vanishing gradients, where the error signal would die out as it propagated backward through the network. As a result, the early layers were not receiving any meaningful signal to learn from.**
  **D-** Conflicting Loss Functions: Using multiple loss components on a small number of samples caused the model to struggle with competing objectives. We simplified the process by focusing on a single loss to provide a clearer learning signal during these initial tests.
  E- **Dying Neurons:** The `ReLU` activation function was causing the "dying ReLU" problem, where neurons would become inactive and stop learning. We replaced it with `LeakyReLU` to ensure a more consistent gradient flow

## 5. The result

the task was very complex in term of the number of the data segment and the uncontincity of data laplled but our model have learn to make good result for 250 sample point (image) and few relative number of epoch 100 the train loss log seem very promassing to scale the project up on large GPU or and make data agumentation inside the loop of the traning with argument that if the loss don't go down for this batch do it again with some noise been added to the array which coduld not be done due to setup(only core i3 12gen & less than 8 RAM)

### This is the train loss, which shows decent decay with a smooth line going down as wanted

    ![1758969889786](image/readme/1758969889786.png)

### This the plot for test data show the model have semilearn how to lapelled the data

![1758969967932](image/readme/1758969967932.png)

## 6. How to Use

### Prerequisites

* **Python 3.x**
* **PyTorch**
* **Scikit-learn**
* **Joblib**
* **(Add any other libraries like pandas, numpy, etc.)**

### Installation

```
pip install -r requirements.txt

```

### Running the Training

**To start the training process, run the main script from the terminal:**

```
python main.py

```

**Make sure your data files and scalers (**`<span class="selected">arr_scaler.joblib</span>`, `<span class="selected">target_scaler.joblib</span>`) are in the correct directory.

### Project Structure

```
.
├── model.py              # Contains the Transformer model architecture and PositionalEncoding
├── main.py               # The main script to run the training loop
├── helpers.py            # Helper functions like F_error
├── plot.py               # Plotting utilities
├── data/                 # (Recommended) Directory for your data files
├── README.md             # This file
├── traning_method        # this contain the way the traning was evel and how the batch been feed to the model pipe line for the model
├── inference.py	  # for eval the model
├── preprocessing.py      # the result of the data analysis 
└── DataLoaders.py        # shape the data for the model pipe line 

```

## 7. Key Takeaways & Future Work

* **Data Agumentation** **: I plan to do this once the training finishes on the large data set. If we don't achieve the result we want, we may build if statement inside the training loop a function that has the task to add some noise to the data, in the hope that the loss goes down, but this requires a larger setup.**
* **Overfitting is a Sanity Check** **: The ability of a model to achieve near-zero loss on a single batch is the most reliable test to confirm that the architecture is sound and gradients are flowing.**
* **Shuffle Your Data** **: `shuffle= true` for the production stage
* > **Future Work** **:
  > To improve  **training stability** , we must preprocess the label files by filtering the annotations. The objective is to consolidate multiple labels for the same helical weld seaminto a single, representative line segment. This normalization provides the model with a  **clear and consistent learning signal** , preventing it from being penalized by ambiguous or conflicting ground-truth data.
  >
  > Another observation is that the model can capture the curvature in the line, which suggests that this region has experienced some form of stress. This stress may cause the helical weld seam to bend. A possible next step is to replace the segmented line with the actual continuous line that extends along this region, and then build a new model whose task is to predict the points lying on this line within the range [1,5000][1, 5000]**[**1**,**5000**]**.
  >

---

* **Train the final, corrected model on the full dataset. **
* **Perform a hyperparameter search  and find the best parameter for the model .
* **Experiment with more advanced custom loss functions that better capture the visual "correctness" of the output.**
