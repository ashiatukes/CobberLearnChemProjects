# Chapter 16: California Housing Regression

## Objective

The purpose of this activity was to compare the performance of different machine learning regression models in predicting median housing values and develop a graphical user interface (GUI) that allows users to generate predictions based on selected input features.

## Methodology

The California Housing dataset was obtained using scikit-learn and contained 20,640 observations and eight input features. The dataset was divided into 80% training data and 20% testing data.

Four regression models were evaluated:

- Linear Regression
- Decision Tree Regression
- Random Forest Regression
- Support Vector Regression (SVR)

Model performance was evaluated using R², mean absolute error (MAE), mean squared error (MSE), and training time. Histograms, a correlation heatmap, predicted versus actual plots, and feature importance graphs were generated to further evaluate the data and model performance.

## Results

| Model | R² | MAE | MSE | Training Time (s) |
|---|---:|---:|---:|---:|
| Linear Regression | 0.5758 | 0.5332 | 0.5559 | 0.06 |
| Decision Tree | 0.6228 | 0.4542 | 0.4943 | 0.19 |
| Random Forest | 0.8046 | 0.3277 | 0.2560 | 5.14 |
| SVR | 0.7276 | 0.3986 | 0.3570 | 34.01 |

Random Forest demonstrated the best overall performance, with the highest R² and lowest MAE and MSE values. Although SVR performed better than Linear Regression and Decision Tree Regression, it required the longest training time.

## Graphical User Interface

A graphical user interface was developed using Tkinter and the trained Random Forest model. The interface allowed users to input eight housing-related features and generate an estimated median housing value.

Using the default input values, the model predicted a median housing value of approximately $226,807.

## Conclusion

Random Forest was the most effective regression model among the four models evaluated for this dataset. The GUI demonstrated how a trained machine learning model could be incorporated into an interactive application to generate predictions from user-defined input values.

## Running the Programs

Run `python CaliforniaHousing/housing_regression.py` to train the models, generate visualizations, and recreate the saved model.

Run `python CaliforniaHousing/housing_gui.py` to launch the prediction interface after training is complete.

The trained model file is excluded from GitHub due to its file size.
# Chapter 16: Harvest Time in Cobberland

## Objective

The objective of this project was to evaluate different regression models and determine which model could most accurately predict the STOCKiness of corn kernels based on their EARitability and aMAIZEingness.

## Dataset

The original KernelData.csv dataset contained 50,000 samples and four columns:

- Kernel identification number
- EARitability
- aMAIZEingness
- STOCKiness

EARitability and aMAIZEingness were used as independent variables, while STOCKiness was used as the dependent variable. The kernel identification number was excluded from model training.

The dataset was divided into 80% training data and 20% testing data, resulting in 40,000 training samples and 10,000 testing samples.

A separate dataset, NewKernelData.csv, contained 10 additional kernels used to evaluate the models on new data.

## Methodology

Five regression models were trained and evaluated:

- Linear Regression
- Decision Tree Regression
- Random Forest Regression
- Support Vector Regression
- K-Nearest Neighbors Regression

Standardization was applied to the input variables for Support Vector Regression and K-Nearest Neighbors. Model performance was evaluated using the coefficient of determination (R²), mean absolute error (MAE), mean squared error (MSE), and training time.

Predicted versus actual graphs and residual plots were generated for each model to further evaluate prediction accuracy.

## Results

| Model | R² | MAE | MSE | Training Time (s) |
|---|---:|---:|---:|---:|
| Linear Regression | 0.8873 | 8.9180 | 133.7344 | 0.0675 |
| Decision Tree | 0.9987 | 1.0111 | 1.5358 | 0.1694 |
| Random Forest | 0.9992 | 0.8096 | 0.9260 | 11.0115 |
| Support Vector Regression | 0.9867 | 2.2895 | 15.7776 | 81.0136 |
| K-Nearest Neighbors | 0.9983 | 0.8892 | 1.9677 | 0.0227 |

Random Forest demonstrated the best overall performance, with the highest R² and lowest MAE and MSE. Linear Regression demonstrated the lowest overall accuracy, while Support Vector Regression required the longest training time.

## New Kernel Predictions

Random Forest was selected based on its performance on the testing dataset. Predictions and relative percent errors were also calculated for all five models and saved in a separate CSV file.

| Kernel | Actual | Predicted | Relative Percent Error |
|---|---:|---:|---:|
| 1 | 4.68 | 4.3857 | 6.2882% |
| 2 | 100.34 | 100.9757 | 0.6336% |
| 3 | 62.82 | 63.7896 | 1.5435% |
| 4 | 39.87 | 40.0372 | 0.4195% |
| 5 | 2.52 | 1.9220 | 23.7313% |
| 6 | 3.46 | 1.8199 | 47.4023% |
| 7 | 1.73 | 2.2468 | 29.8738% |
| 8 | 82.26 | 81.5070 | 0.9153% |
| 9 | 42.65 | 42.4205 | 0.5380% |
| 10 | 53.83 | 55.2770 | 2.6880% |

The mean relative percent error was 11.4033%. Although the model accurately predicted most of the new kernels, larger relative percent errors were observed for kernels with smaller actual STOCKiness values. This demonstrates how small absolute differences can result in large relative percent errors when the actual values are low.

## Analysis Questions

### 1. Which model performed the best based on R² and MAE?

Random Forest performed the best, with an R² of 0.9992 and an MAE of 0.8096. This indicates that the model explained approximately 99.92% of the variation in STOCKiness within the testing dataset and produced the lowest average absolute prediction error.

### 2. How did training time compare with model accuracy?

K-Nearest Neighbors had the shortest training time of approximately 0.023 seconds while maintaining a high R² of 0.9983. Random Forest produced the most accurate results but required approximately 11 seconds to train. Support Vector Regression required approximately 81 seconds and did not outperform Random Forest. These results demonstrate that longer training times do not necessarily result in greater accuracy.

### 3. How did Linear Regression compare with Random Forest?

Based on the calculated errors, Random Forest predictions are expected to fall closer to the ideal prediction line than Linear Regression predictions. Linear Regression had a considerably higher MAE and MSE, indicating greater differences between the actual and predicted values. This suggests that the relationship between the independent variables and STOCKiness may be nonlinear, making Random Forest more appropriate for this dataset.

### 4. Which model would be recommended for predicting STOCKiness?

Random Forest would be recommended because it produced the highest R² and lowest prediction errors. However, K-Nearest Neighbors could be considered when minimizing training time is a priority because it demonstrated comparable accuracy with a significantly shorter training time. Prediction time and performance on additional independent datasets should also be considered before selecting a model for practical use.

## Ethics Reflection

### 1. What are the benefits of using fictional datasets?

Fictional datasets allow researchers and students to explore machine learning methods in a controlled environment without exposing confidential or sensitive information. They also allow different models to be compared while reducing some of the complications associated with collecting experimental data.

### 2. What are the risks of relying on overly perfect datasets?

Overly perfect datasets may not accurately represent real-world conditions. Experimental data often contain measurement errors, missing values, variability, and other factors that can influence model performance. A model that performs exceptionally well on synthetic data may not demonstrate the same accuracy when applied to real chemical or biological systems. Therefore, additional validation using representative experimental data is necessary before applying the model to real-world problems.

## Generated Outputs

- Model comparison results
- Predicted versus actual plots for all five models
- Residual plots for all five models
- Model comparison visualization
- New kernel predictions for all five models
- Random Forest prediction summary
- Relative percent error visualization

## Conclusion

This project demonstrated how different regression models can be used to predict a continuous dependent variable. Random Forest produced the most accurate predictions, while K-Nearest Neighbors demonstrated a favorable balance between accuracy and training efficiency. The results also highlighted the importance of evaluating multiple performance metrics rather than relying solely on R² when determining the effectiveness of a machine learning model.