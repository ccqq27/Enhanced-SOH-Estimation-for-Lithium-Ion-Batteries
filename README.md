# Enhanced-SOH-Estimation-for-Lithium-Ion-Batteries
Enhanced SOH Estimation for Lithium-Ion Batteries Using RQ Element-Based Distribution of Relaxation Time and Feature-Optimized Multilayer Perceptron
Appendix: Description of Code Files

1. RC_DRT.m
A DRT (Distribution of Relaxation Times) solver based on RC elements. The input data file must be modified accordingly: the first row is frequency, the second row is the real part of impedance, and the third row is the imaginary part. The program calculates the relaxation time distribution function based on the RC model.

2. RQ_DRT.m
A DRT solver based on RQ elements, similar in usage to RC_DRT.m. Compared to the RC model, the RQ model offers better physical representation of non-ideal electrochemical behavior. The data format is the same, and the output is the relaxation time distribution based on RQ elements.

3. SOH_MLP.py
The main program for SOH (State of Health) estimation using a Multi-Layer Perceptron (MLP) model. It can be run in a Python environment configured with PyTorch and performs regression prediction of battery health status.

4. SOH_compare_model.py
Contains SVM, GPR, and LR models used for SOH estimation, allowing comparison of their performance with the MLP model to serve as baselines.

5. earlystopping.py
Implements the early stopping mechanism during model training. Training is automatically terminated when the validation loss does not improve for a specified number of epochs, thereby preventing overfitting.

6. model_MLP.py
Defines the architecture of the MLP model used for SOH estimation, including the construction of multi-layer neural networks and the forward pass logic.

7. mydataset_std.py
Responsible for dataset construction. It handles reading, preprocessing, and batching of EIS data and SOH labels based on a standardization strategy, for both training and testing phases.

8. train_val_test_model.py
The main script for training and testing the model. It integrates model definition, data loading, training loops, validation, and final evaluation, forming the core workflow of the model training process.
