
AlkaneBoilingPoints This simple code plots the number of car-
bon atoms in the alkane on the x-axis and the bollins points o that alkane on they-axis. It generates a properly labeled graph using Matplotlib.
This is part of the CobberLearChem Machine Learning course through Concordia College.

Alongside my public coding projects, I'm keeping a private ethics portfolio where I reflect on what I'm learning and how it's shaping the kind of scientist I want to become.

Molecule Explorer: This Python program uses RDKit to convert a SMILES string into a molecule and calculate molecular descriptors, including exact molecular weight, hydrogen bond donors, TPSA, LogP, and rotatable bonds. I tested the program using alanine and cysteine and added an invalid SMILES check and an option to analyze multiple molecules. This project helped me understand how molecular structures can be represented as data and how chemical properties can be calculated using Python.
# Chapter 7: Mind the Gaps: Learning to Impute with Insight and Integrity

For Chapter 7, I explored how machine learning can help predict missing values in a chemistry dataset. The goal was to compare different models, evaluate their accuracy, and understand how molecular structure affects predictions.

I completed this project in Python using PyCharm, working with a dataset of 250 alkane molecules.

## Dataset and Preparation

The dataset contained information about each molecule, including carbon count, molecular weight, boiling point, viscosity, thermal conductivity, heat capacity, and number of branches.

Some measurements were missing:

- **Viscosity had 50 missing values
- **Heat capacity had 25 missing values
- **Thermal conductivity had 55 missing values

Instead of removing every molecule with missing information, I explored how machine learning could estimate those values.

I used carbon count and branch number as the main input variables and trained the models using molecules with known measurements.

## Machine Learning Models

I tested four approaches:

1. Log-Linear Regression: Uses a mathematical relationship between molecular structure and the property being predicted.
2. K-Nearest Neighbors (KNN): Makes predictions based on molecules with similar carbon counts and branching patterns. I tested different numbers of neighbors.
3. Random Forest: Uses multiple decision trees to recognize patterns. I compared tree depths of 5 and 15.
4. Ensembleij : Combines predictions from multiple models to see whether their combined results improve accuracy.

I used five-fold cross-validation to test how well the models predicted known measurements.

Model accuracy was measured using Mean Absolute Error (MAE), where a lower value indicates more accurate predictions.

## Results

Viscosity: Log-linear regression performed best, with an MAE of **0.0109**. The Ensemble model was close behind at 0.0116.

Heat Capacity: Random Forest with a maximum depth of 15 performed best, with an MAE of **6.9788**. Log-linear regression had much larger errors for this property.

Thermal Conductivity: KNN with 10 neighbors was one of the best-performing models, with an MAE of **0.0024**.

These results showed that different chemical properties benefit from different prediction methods.

## Graphs and Bias Analysis

I created prediction-quality graphs to compare actual measurements with predicted values. The red dashed line represented a perfect prediction, making it easier to see how closely each model followed the real data.

I also created bias plots showing relative prediction error against carbon count and branch number.

For viscosity, log-linear regression showed relatively consistent performance across molecular structures.

For heat capacity, Random Forest was generally more accurate for larger molecules, while smaller molecules showed greater variation in errors.

For thermal conductivity, KNN produced relatively small errors across different carbon counts and branching patterns, although some overprediction and underprediction occurred.

None of the examined bias plots showed errors exceeding ±100%.

## What I Learned


This project helped me understand that machine learning models do not perform equally well for every chemical property. A more complicated model is not necessarily more accurate.

I also learned why it is important to evaluate both numerical accuracy and prediction bias. A model may have a low overall error but still struggle with certain types of molecules.

Another important part of the process was making sure predictions were converted back to their original measurement scale after using logarithmic transformations.

Overall, this chapter helped me better understand how to work with incomplete scientific data and evaluate which prediction methods are most appropriate.

## Tools Used

- Python and PyCharm
- pandas and NumPy
- scikit-learn
- Matplotlib

## Running the Project

To reproduce the analysis, open the project in PyCharm and make sure `alkane_dataset.csv` is available to the scripts.

Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib
```

Run the three Python files:

- `ImputeViscosity.py`
- `ImputeHeatCapacity.py`
- `ImputeThermalConductivity.py`

Each script evaluates models for its corresponding property. The results appear in the Run window, and the generated graphs help visualize prediction accuracy and bias.

## Conclusion

Chapter 7 demonstrated how machine learning can be used to evaluate methods for estimating missing chemical measurements. By comparing four approaches across three properties, I found that the best-performing model depended on the property being predicted.

The main takeaway was that choosing an imputation method requires more than finding the lowest error. It also involves understanding the data, checking for bias, and making sure the predictions are scientifically reasonable.
## Chapter 9: Decision Tree Classification — Water Solubility

### Objective
The goal of this project was to build and visualize a decision tree classifier that predicts whether a molecule is water-soluble based on its molecular properties.

### Methods
I created a dataset containing 10 molecules and three molecular features: molecular weight, hydrogen bond donors, and hydrogen bond acceptors. I used Python, pandas, and scikit-learn to train a decision tree classifier and Matplotlib to visualize its predictions.

### Results
- **Original model:** 100% training accuracy.
- **Modification 1:** Limited the maximum tree depth to 2, reducing training accuracy to 80%.
- **Modification 2:** Trained the depth-limited model using only hydrogen bond donors, achieving 90% training accuracy.

### Analysis
The original decision tree correctly classified all 10 training molecules. Limiting the tree depth simplified the model but reduced its training accuracy. When I trained the model using only hydrogen bond donors, accuracy increased to 90%. This showed me that changing the features and complexity of a decision tree can affect its predictions.

These results describe performance on the training data, not on new molecules.

### Conclusion
This activity helped me understand how decision trees classify molecules using different chemical properties. I also learned how changing model settings and input features affects the structure and accuracy of the tree.
## Chapter 12: Evolutionary Algorithms

In Chapter 12, I explored how evolutionary algorithms can solve problems through repeated improvements over time. I recreated the Weasel program in Python using PyCharm to demonstrate how random mutations and selection can gradually produce a target phrase.

The goal was to evolve a randomly generated string into the phrase "METHINKS IT IS LIKE A WEASEL" by selecting changes that improved its fitness score.


### How the Algorithm Works

I created a Python program called Weasel.py that uses random mutations and fitness scores to evolve a string of letters.

The program begins with a randomly generated string and compares it to the target phrase.

For each generation, the algorithm:

1. Creates 100 mutated versions of the current string.
2. Calculates a fitness score based on how many characters match the target phrase.
3. Selects the version with the highest fitness score.
4. Keeps the new version only if its fitness score improves.
5. Repeats until the target phrase is matched or 1,000 generations have been attempted.

A perfect match has a fitness score of 28 out of 28.



### Results and Fitness Graph

The evolutionary algorithm successfully reached the target phrase, "METHINKS IT IS LIKE A WEASEL," with a final fitness score of 28/28.

The program used:
- Population size: 100 offspring per generation
- Mutation probability: 5% per character
- Maximum generations: 1,000
- Final fitness: 28/28

The number of generations needed to reach the target varied between runs because mutations were random.

I created a fitness evolution graph using Matplotlib and saved it as fitness_evolution.png.

The graph showed that fitness increased as the algorithm selected better candidates. Some generations showed no improvement, but the overall fitness continued increasing until the target phrase was reached.

This demonstrates how mutation introduces variation while selection preserves improvements.



### Program Improvements

I made two improvements to the original evolutionary algorithm:

1. **Fitness Tracking:** I added a list called fitness_history to record improvements in the fitness score as the algorithm progressed.

2. **Data Visualization:** I used Matplotlib to create a graph showing how the fitness score increased over time. The graph was saved as fitness_evolution.png.

These additions made it easier to observe and understand how the algorithm gradually improved its results.

### Conclusion

This project helped me understand how evolutionary algorithms use mutation, selection, and fitness scores to solve problems.

By recreating the Weasel program in Python, I demonstrated how repeated selection of better candidates can eventually produce a specific target phrase.

I also gained more experience using Python functions, loops, lists, and Matplotlib to analyze and visualize results.

## Artificial Neural Networks: Boiling Point Prediction

### Objective
The objective of this activity was to explore artificial neural networks (ANNs) and compare their ability to predict molecular boiling points with traditional linear regression.

### Dataset
The dataset consisted of 11 chemical compounds with their corresponding molecular weights (g/mol) and boiling points (°C). Molecular weight was used as the input feature, while boiling point was used as the target variable.

### Methods
The activity was recreated in Python using PyCharm and the following libraries:

- NumPy
- Pandas
- Matplotlib
- Scikit-learn

A linear regression model was developed as a baseline for comparison with an artificial neural network using the MLPRegressor. The neural networks utilized the ReLU activation function and were trained for 5,000 iterations.

Four hidden layer architectures were evaluated:

- (5,) — One hidden layer with 5 neurons
- (10,) — One hidden layer with 10 neurons
- (10, 10) — Two hidden layers with 10 neurons each
- (20, 20) — Two hidden layers with 20 neurons each

Model performance was evaluated using mean absolute error (MAE), mean squared error (MSE), and the coefficient of determination (R²).

### Results

| Model | MAE | MSE | R² |
|---|---:|---:|---:|
| Linear Regression | 53.6712 | 4787.6376 | 0.3103 |
| ANN (5,) | 53.6712 | 4787.6376 | 0.3103 |
| ANN (10,) | 51.5515 | 5024.3135 | 0.2762 |
| ANN (10, 10) | 52.6500 | 4645.8563 | 0.3307 |
| ANN (20, 20) | 48.1549 | 3883.3368 | 0.4406 |

The ANN with two hidden layers containing 20 neurons each produced the lowest MAE and MSE and the highest R². This represented an approximately 10.3% reduction in MAE compared to linear regression.

### Butane Boiling Point Prediction

| Measurement | Boiling Point (°C) | Absolute Error (°C) |
|---|---:|---:|
| Actual | -1.00 | — |
| Linear Regression | 57.94 | 58.94 |
| ANN (10, 10) | 70.81 | 71.81 |

Although the neural network performed slightly better overall, linear regression produced a more accurate prediction for butane than the ANN (10, 10). This demonstrates that increasing model complexity does not necessarily improve every individual prediction.

### Graphs
These figures were generated and saved in the ArtificialNeuralNetwork folder:

### Visualizations

#### Linear Regression Fit
![Linear Regression Fit](ArtificialNeuralNetwork/Linear_Regression_Fit.png)

#### Linear Regression Residuals
![Linear Regression Residuals](ArtificialNeuralNetwork/Linear_Regression_Residuals.png)

#### Neural Network Training Progress
![Neural Network Training Progress](ArtificialNeuralNetwork/Neural_Network_Training_Loss.png)

#### Butane Boiling Point Prediction
![Butane Prediction](ArtificialNeuralNetwork/Butane_Prediction_Comparison.png)

#### Linear Regression vs. Neural Network
![Model Comparison](ArtificialNeuralNetwork/Model_Comparison.png)

#### ReLU Activation Function
![ReLU Activation](ArtificialNeuralNetwork/ReLU_Activation.png)

#### Neural Network Architecture Comparison
![Architecture Comparison](ArtificialNeuralNetwork/Architecture_Comparison.png)

#### Final Model Performance Comparison
![Final Model Comparison](ArtificialNeuralNetwork/Final_Model_Comparison.png)
   Compound   MW  BoilingPoint
0       Methane   16          -161
1         Water   18           100
2       Propane   44           -42
3       Ethanol   46            78
4   Formic Acid   46           101
5   Acetic Acid   60           118
6        Butane   58            -1
7       Acetone   58            56
8       Benzene   78            80
9       Toluene   92           111
10       Octane  114           125

Linear Regression Results
MAE: 53.671209540034084
MSE: 4787.6376180888965
R²: 0.31028815558021283
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(

Neural Network Results
MAE: 52.65000980643949
MSE: 4645.856301935456
R²: 0.3307133132193344
Training epochs: 5000
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(

Butane Prediction Results
Actual boiling point: -1
Linear regression prediction: 57.93665667166416
Neural network prediction: 70.81291128112265
Linear regression absolute error: 58.93665667166416
Neural network absolute error: 71.81291128112265
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(

Neural Network Architecture Comparison
Architecture       MAE         MSE       R2
        (5,) 53.671172 4787.637618 0.310288
       (10,) 51.551476 5024.313462 0.276192
    (10, 10) 52.650010 4645.856302 0.330713
    (20, 20) 48.154908 3883.336827 0.440563

Final Model Comparison
            Model       MAE         MSE       R2
Linear Regression 53.671210 4787.637618 0.310288
     ANN (10, 10) 52.650010 4645.856302 0.330713
     ANN (20, 20) 48.154908 3883.336827 0.440563

Process finished with exit code 0
   Compound   MW  BoilingPoint
0       Methane   16          -161
1         Water   18           100
2       Propane   44           -42
3       Ethanol   46            78
4   Formic Acid   46           101
5   Acetic Acid   60           118
6        Butane   58            -1
7       Acetone   58            56
8       Benzene   78            80
9       Toluene   92           111
10       Octane  114           125

Linear Regression Results
MAE: 53.671209540034084
MSE: 4787.6376180888965
R²: 0.31028815558021283
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(

Neural Network Results
MAE: 52.65000980643949
MSE: 4645.856301935456
R²: 0.3307133132193344
Training epochs: 5000
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(

Butane Prediction Results
Actual boiling point: -1
Linear regression prediction: 57.93665667166416
Neural network prediction: 70.81291128112265
Linear regression absolute error: 58.93665667166416
Neural network absolute error: 71.81291128112265
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(
/Users/kiaramoore/PycharmProjects/CobberLearnChemProjects/.venv/lib/python3.14/site-packages/sklearn/neural_network/_multilayer_perceptron.py:785: ConvergenceWarning: Stochastic Optimizer: Maximum iterations (5000) reached and the optimization hasn't converged yet.
  warnings.warn(

Neural Network Architecture Comparison
Architecture       MAE         MSE       R2
        (5,) 53.671172 4787.637618 0.310288
       (10,) 51.551476 5024.313462 0.276192
    (10, 10) 52.650010 4645.856302 0.330713
    (20, 20) 48.154908 3883.336827 0.440563

Final Model Comparison
            Model       MAE         MSE       R2
Linear Regression 53.671210 4787.637618 0.310288
     ANN (10, 10) 52.650010 4645.856302 0.330713
     ANN (20, 20) 48.154908 3883.336827 0.440563

Process finished with exit code 0

The final numerical results are available in the following CSV file:

[Final Model Results](ArtificialNeuralNetwork/Final_Model_Results.csv)

### Limitations

Molecular weight alone was insufficient to accurately predict boiling points across compounds with different chemical properties. Additional molecular descriptors, such as polarity, hydrogen bonding, and molecular structure, could potentially improve model performance.

The neural networks also reached the maximum number of training iterations without satisfying the convergence criterion. The small dataset and lack of demonstrated independent testing limit conclusions regarding performance on unseen compounds.

### Conclusion

This activity demonstrated how artificial neural networks can be applied to chemical property prediction and how changes in neural network architecture can influence model performance. Although the ANN (20, 20) performed best on the evaluated dataset, the results emphasized the importance of selecting chemically relevant molecular descriptors rather than relying solely on increasing model complexity.

## Chapter 14: From Numbers to Neighborhoods — How Convolutional Neural Networks See

### Objective
The purpose of this chapter was to demonstrate how convolutional neural networks (CNNs) use filters to find patterns and structural features within images.

### Methods
Python, NumPy, SciPy, and Matplotlib were used to recreate the convolution activities. Propane, isobutane, and neopentane were represented as pixel matrices. Horizontal, vertical, diagonal, and junction filters were applied to identify differences in their structural features.

### Results and Analysis

#### Propane
Propane produced a strong horizontal response due to its linear representation. Fewer branching features were observed compared to isobutane and neopentane.

![Propane](Convolution/Propane_All_Filters.png)

#### Isobutane
Isobutane produced both horizontal and vertical responses due to its branched structure. The junction filter produced a T-shaped pattern.

![Isobutane](Convolution/Isobutane_All_Filters.png)

#### Neopentane
Neopentane produced a more complex feature map due to its highly branched structure. The junction filter produced a cross-shaped pattern.

![Neopentane](Convolution/Neopentane_All_Filters.png)

### Corner Detection
Horizontal and vertical filters were applied in different orders. The resulting feature maps were not identical, demonstrating that the order of operations in this activity influenced the detected features.

![Corner Detection](Convolution/Corner_Detection.png)

### Smarter Feature Finder and ReLU
A 5 x 5 pixel matrix was used to demonstrate horizontal, vertical, and diagonal feature detection. ReLU was applied to the horizontal feature map, converting negative values to zero while retaining positive values.

![Smarter Feature Finder](Convolution/Smarter_Feature_Finder.png)

### Self-Study Quiz

1. ReLU sets negative values in a feature map to zero while retaining positive values.

2. A CNN uses filters to recognize spatial patterns between neighboring pixels, whereas a standard ANN typically processes flattened input values.

3. Stacking filters allows a CNN to combine simpler features, such as horizontal and vertical edges, to identify more complex features, such as corners and shapes.

4. A high number such as 4 in a feature map represents a strong response to a specific filter rather than the original color of a pixel.

### Conclusion
This activity demonstrated how convolution filters can distinguish structural differences between molecules. Applying multiple filters and activation functions allows CNNs to identify increasingly complex features within images.

# Chapter 15: Learning Through Reinforcement

## Objective
The purpose of this chapter was to understand how reinforcement learning uses rewards, penalties, and previous experiences to improve decision-making.

## Part A: Staying Out of the Tar Pit

Two manual episodes were completed to determine a path from S12 to S3 while avoiding the tar pit.

- Episode 1 reward: 93
- Episode 2 reward: 95

The second episode produced a higher reward because fewer steps were needed to reach the desired product.

## Part B: Finding a Policy

The agent was trained using Q-learning to determine an efficient path to the desired product.

The learned path after both 100 and 325 episodes was:

S12 → S13 → S14 → S15 → S11 → S7 → S3

Both training periods produced the same path, suggesting that 100 episodes were sufficient to identify an efficient policy in this particular run.

## Part C: The Importance of a Blank Slate

The Q-table was reset before completing two separate training runs of 30 episodes.

- Run 1 reward: 91
- Run 2 reward: -104

After the Q-table was cleared, the agent returned to exploration without previous knowledge. Although the same learning process was used, the rewards and Q-tables were different due to randomness during exploration. This demonstrates how individual training results may vary.

## FrozenLake Project

A Python program was created using Gymnasium, NumPy, and Matplotlib to implement Q-learning in the FrozenLake environment.

The Q-table consisted of 16 states and four possible actions. The agent was trained for 20,000 episodes and tested for 100 episodes using its learned policy without exploration.

### Results

- Successful test episodes: 100 out of 100
- Success rate: 100%

### Learning Curve

![Learning Curve](FrozenLake_Learning_Curve.png)

The average reward increased throughout training, demonstrating that the agent improved its ability to reach the goal through experience.

### Final Q-Table

![Final Q-Table](FrozenLake_QTable.png)

Higher Q-values represent actions associated with better expected outcomes. The Q-table demonstrates how the agent developed a policy for reaching the goal while avoiding holes.

## Conclusion

Reinforcement learning allows an agent to improve its decision-making through trial and error rather than being directly provided with the correct answers. In chemistry, this approach can be used to optimize experimental conditions, improve product yield, and reduce unsuccessful reactions.
## Chapter 16: Regression

Chapter 16 explored the application of regression models to predict continuous variables using synthetic and real-world datasets.

### Cobberland Regression

Five regression models were evaluated to predict kernel STOCKiness using EARitability and aMAIZEingness. Random Forest demonstrated the best overall performance, with an R² of 0.9992 and an MAE of 0.8096. Predictions were also generated for 10 new kernels, and relative percent errors were calculated.

[View Cobberland Regression Project](CobberRegression/)

### California Housing Regression

Four regression models were evaluated using the California Housing dataset to predict median housing values. Model performance, feature importance, and predicted versus actual values were analyzed. A graphical user interface was also developed using Tkinter to allow users to input housing characteristics and generate estimated housing values.

[View California Housing Project](CaliforniaHousing/)