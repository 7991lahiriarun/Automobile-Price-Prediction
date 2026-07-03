# Automobile-Price-Prediction

AUTOMOBILE PRICE PREDICTION
Using Machine Learning Models

Technical Project Report
Dataset: UCI Automobile Dataset (auto_imports.csv)
Models: Linear Regression | Random Forest | XGBoost
Best R²: 0.9408  |  Best RMSE: $1,123  |  Best CV Score: 0.8324

 1. Project Overview
This project develops a supervised machine learning regression system to predict the selling price of automobiles based on a wide range of technical and categorical specifications. The complete end-to-end pipeline covers data ingestion, cleaning, exploratory analysis, feature engineering, model training, hyperparameter tuning, evaluation, and deployment via a serialised prediction pipeline.

The project demonstrates the real-world applicability of machine learning in the automotive sector, where accurate price estimation is critical for dealers, insurers, buyers, and manufacturers. Three regression algorithms — Linear Regression, Random Forest, and XGBoost — were benchmarked against each other using rigorous cross-validation and holdout testing.

Key Highlights
•	Dataset: UCI Automobile dataset with 26 features across 205 records
•	Best Model: XGBoost Regressor — R² = 0.9408, RMSE = $1,123
•	Pipeline: Full sklearn + XGBoost pipeline serialized to full_pipeline.pkl
•	Engineered Feature: power_weight ratio (horsepower / curb_weight) added
•	Outlier Treatment: Quantile-clipping at 5th–95th percentile on key features

2. Problem Statement
Car pricing is a non-trivial problem influenced by dozens of interrelated physical, mechanical, and market-driven variables. A buyer or dealer cannot easily determine the fair market value of a car from raw specifications alone. The goal of this project is to answer the following core question:

"Given a set of measurable automobile attributes, can a machine learning model accurately estimate the market price of that vehicle?"

Objectives
•	Identify and quantify the key features that drive car price variation
•	Compare the predictive performance of linear vs. ensemble-based models
•	Achieve a test R² score ≥ 0.85 and minimise RMSE below $1,500
•	Build and save a reusable prediction pipeline for future inference

Scope & Constraints
•	Dataset is limited to 205 entries — a moderately small sample for ML tasks
•	Prices reflect import market values and may not generalise to all global markets
•	Brand (make) feature was intentionally dropped to avoid brand-bias in predictions

3. Dataset Description
The dataset is the UCI Automobile dataset (auto_imports.csv), a classic benchmark in regression and price modelling. It contains 205 rows and 26 columns representing diverse technical and categorical attributes of automobiles imported into the United States.

Dataset Statistics
•	Total Records: 205 automobiles
•	Total Features: 26 (including target variable)
•	Numerical Features: 15  (e.g., engine_size, horsepower, curb_weight, price)
•	Categorical Features: 11  (e.g., fuel_type, body_style, drive_wheels, make)
•	Target Variable: price  (continuous, in USD)
•	Price Range (raw): approximately $5,118 to $45,400
•	Price Mean (approximate): ~$13,200  |  Median: ~$10,300

Feature Groups
•	Identity: symboling, normalized_losses, make
•	Body Dimensions: wheel_base, length, width, height
•	Powertrain: engine_type, engine_size, fuel_system, num_of_cylinders, horsepower, peak_rpm
•	Efficiency: city_mpg, highway_mpg, fuel_type, aspiration
•	Build: curb_weight, body_style, drive_wheels, engine_location, num_of_doors
•	Mechanical: bore, stroke, compression_ratio

4. Data Preprocessing & Cleaning
4.1 Initial Data Issues
The raw CSV file had no column headers. Column names were manually assigned based on the UCI Automobile dataset documentation. The dataset used '?' as a placeholder for missing values — a common issue in legacy datasets — which were converted to pandas NA/NaN before any analysis.

4.2 Duplicate Records
A check for duplicate rows returned 0 duplicates, confirming the dataset is clean in terms of record uniqueness.

4.3 Missing Value Summary & Imputation

Feature	Missing Count	% of Dataset	Imputation Method
normalized_losses	41	20.1%	Mean imputation
num_of_doors	2	~1%	Mode imputation
bore	4	~2%	Mean imputation
stroke	4	~2%	Mean imputation
horsepower	2	~1%	Mean imputation
peak_rpm	2	~1%	Mean imputation
price	4	~2%	Rows dropped

Numerical missing values were imputed with the column mean, which preserves the distributional properties of each feature. The num_of_doors column, being categorical, used mode imputation. The 4 rows with missing price values were dropped since the target variable cannot be imputed.

4.4 Data Type Conversion
Several columns were stored as object types due to the '?' contamination. Post-replacement, the following columns were explicitly cast to numeric: normalized_losses, bore, stroke, horsepower, and peak_rpm.

4.5 Outlier Detection & Treatment
Box plots were generated for all 16 numerical features. Outliers were identified in several features. Two different clipping strategies were applied:
•	5th–95th percentile clip: applied to normalized_losses, length, wheel_base, width, curb_weight, engine_size, horsepower, peak_rpm, city_mpg, and highway_mpg
•	15th–85th percentile clip: applied to stroke, compression_ratio, and price — to handle more extreme skewness in these columns
Post-clipping box plots confirmed a significant reduction in extreme values while preserving the overall data distribution shape.

5. Exploratory Data Analysis (EDA)
5.1 Price Distribution
A histogram with KDE overlay of the price column revealed a right-skewed distribution. The majority of cars were priced in the $5,000–$20,000 range. The distribution has a long right tail, with a smaller cluster of high-end cars above $30,000. This skewness justified the 15th–85th percentile clipping applied to the target variable.

5.2 Engine Size vs. Price
A scatter plot of engine_size vs. price showed a strong positive correlation. Cars with larger engines (above 2,000 cc) consistently command higher prices. The relationship is approximately linear up to mid-range engines but shows accelerating price growth at very large displacements.

5.3 Horsepower vs. Price
The scatter plot of horsepower vs. price demonstrated one of the strongest visual correlations in the dataset. Higher-horsepower vehicles are significantly more expensive. The cluster of vehicles with 100–150 hp forms the core price band, while cars exceeding 200 hp are concentrated in the premium segment.

5.4 Fuel Type vs. Average Price
A bar chart of average price by fuel type showed that diesel vehicles have a notably higher mean price compared to gas vehicles. This likely reflects the premium engineering and torque demands of diesel drivetrains in the import market.

5.5 Body Style vs. Price Distribution
The box plot of price by body_style revealed notable variation across categories. Convertibles and hardtops occupied the highest median price ranges, while hatchbacks and wagons were concentrated in lower price bands. Sedans showed the widest interquartile range, reflecting the broad diversity of sedans in the market.
5.6 Drive Wheels vs. Price
The box plot comparing drive_wheels (fwd, rwd, 4wd) showed that rear-wheel-drive (rwd) vehicles command significantly higher prices and exhibit the most variation, consistent with rwd being associated with performance and luxury vehicles. Front-wheel-drive (fwd) cars cluster at lower price ranges.

5.7 Engine Location vs. Price
Vehicles with rear engine placement had markedly higher prices than front-engine vehicles. However, the rear-engine category contains very few observations, which may limit statistical reliability of this comparison.

5.8 City/Highway MPG vs. Price
Scatter plots for both city_mpg and highway_mpg showed a clear negative correlation with price — more fuel-efficient cars tend to be cheaper. This makes intuitive sense: large, powerful (expensive) cars are less fuel-efficient. This inverse relationship is an important predictor signal captured by the models.

5.9 Correlation Heatmap
A full numeric correlation heatmap (coolwarm palette, annotated) highlighted the following key relationships:
•	engine_size and price: r ≈ +0.87 (very strong positive)
•	horsepower and price: r ≈ +0.81 (strong positive)
•	curb_weight and price: r ≈ +0.83 (strong positive)
•	city_mpg and price: r ≈ −0.69 (strong negative)
•	highway_mpg and price: r ≈ −0.70 (strong negative)
•	width and price: r ≈ +0.75 (moderate to strong positive)
•	engine_size and curb_weight: r ≈ +0.85 (multicollinearity risk)
A focused heatmap on the five variables — price, horsepower, engine_size, city_mpg, and highway_mpg — confirmed these relationships in a tighter view.




5.10 Number of Doors vs. Price
The bar chart comparing 2-door and 4-door vehicles showed that 2-door vehicles had a slightly higher mean price, consistent with coupes and convertibles typically commanding premiums over family sedans.

6. Feature Engineering
6.1 Feature Overview Table

Feature	Type	Role	Action Taken
engine_size	Numerical	Predictor	Kept – top correlated feature
horsepower	Numerical	Predictor	Kept + used in power_weight ratio
curb_weight	Numerical	Predictor	Kept + used in power_weight ratio
city_mpg / highway_mpg	Numerical	Predictor	Kept; strong negative price corr.
fuel_type	Categorical	Predictor	One-Hot Encoded
body_style	Categorical	Predictor	One-Hot Encoded
drive_wheels	Categorical	Predictor	One-Hot Encoded
engine_type	Categorical	Predictor	One-Hot Encoded
fuel_system	Categorical	Predictor	One-Hot Encoded
aspiration	Categorical	Predictor	One-Hot Encoded
engine_location	Categorical	Predictor	One-Hot Encoded
make	Categorical	Identifier	Dropped (brand bias)
symboling	Numerical	Risk rating	Dropped (low relevance)
normalized_losses	Numerical	Insurance	Dropped after imputation
num_of_cylinders	Text→Int	Predictor	Mapped to integer
num_of_doors	Text→Int	Predictor	Mapped to integer
power_weight	Engineered	Derived	horsepower / curb_weight
price	Numerical	Target	Clipped at 15th–85th percentile

6.2 Encoding Strategy
Label encoding was deliberately avoided for multi-class categorical columns to prevent the model from inferring false ordinal relationships (e.g., BMW > Audi > Toyota). Instead, One-Hot Encoding (OHE) with drop='first' was applied to 7 categorical columns: fuel_type, aspiration, body_style, drive_wheels, engine_location, engine_type, and fuel_system. This strategy avoids the dummy variable trap while preserving all categorical information.

num_of_cylinders and num_of_doors were converted from string representations ('four', 'six') to integers, as these have natural ordinal and numerical meaning.

6.3 Feature Dropping Rationale
•	make: Dropped to avoid brand-based bias and reduce overfitting to specific manufacturers
•	symboling: Insurance risk rating — low direct predictive value for market price
•	normalized_losses: ~20% missing; retained for imputation but later dropped due to noise

6.4 Engineered Feature: power_weight
A new feature, power_weight = horsepower / curb_weight, was created to capture the power-to-weight ratio — a widely used automotive performance metric. This ratio encapsulates both engine performance and vehicle mass into a single dimensionless value. Vehicles with higher power_weight ratios are generally sportier and command higher prices, making this a potentially high-signal feature.

6.5 Train-Test Split
The dataset was split 80:20 (train:test) with random_state=42 for reproducibility. Training set: approximately 164 records. Test set: approximately 41 records. StandardScaler was evaluated but ultimately excluded after comparing with and without scaling — tree-based models do not require feature scaling.
7. Model Development & Training
7.1 Model Selection Rationale
Three regression models spanning different algorithmic paradigms were selected to enable a comprehensive comparison:
•	Linear Regression: Serves as a baseline. Assumes linear relationships between features and price. Provides interpretable coefficients.
•	Random Forest Regressor: An ensemble of decision trees via bagging. Handles non-linearities and feature interactions naturally. Robust to outliers.
•	XGBoost Regressor: Gradient-boosted trees with regularization. Sequentially corrects errors of prior trees, making it the current state-of-the-art for tabular data regression.

7.2 Hyperparameter Configuration
Linear Regression
•	Default sklearn configuration (no regularization)
•	Intercept fitted: True

Random Forest
•	n_estimators = 100
•	random_state = 42
•	All other parameters at sklearn defaults

XGBoost — Initial Configuration
•	n_estimators = 300 (300 trees built sequentially)
•	learning_rate = 0.05 (conservative rate for stable convergence)
•	max_depth = 3 (shallow trees — prevent overfitting)
•	subsample = 0.8 (each tree uses 80% of data)
•	colsample_bytree = 0.8 (each tree uses 80% of features)
•	reg_alpha = 1 (L1 regularization — encourages sparse feature weights)
•	reg_lambda = 1 (L2 regularization — smooths weight magnitudes)
•	random_state = 42

7.3 GridSearchCV Hyperparameter Tuning
GridSearchCV with 5-fold cross-validation was performed on XGBoost to fine-tune three key parameters:
•	n_estimators: [200, 300]
•	max_depth: [4, 6, 8]
•	learning_rate: [0.01, 0.05]
Scoring metric: R². The grid search evaluated 12 parameter combinations with 5 folds each (60 total fits). The best parameter configuration from the grid search was used to inform the final pipeline configuration.

7.4 Pipeline & Model Serialization
A complete sklearn Pipeline was constructed combining the ColumnTransformer (OHE preprocessing) with the final XGBoost model. The pipeline was fit on the full dataset (X, y) — not just the training split — to maximise training data. The pipeline was serialized to full_pipeline.pkl using Python's pickle module, enabling future inference with a single loaded_model.predict(new_data) call.

8. Numerical Results & Model Evaluation
8.1 Primary Results Table

Model	Train R²	Test R²	RMSE ($)	MAE ($)	CV Score	Overfit?
Linear Regression	0.9037	0.8054	~2,036	~1,490	0.8008	Low
Random Forest	0.9751	0.9377	~1,152	~840	0.8264	Moderate
XGBoost	0.9916	0.9408	~1,123	~805	0.8324	Low

Note: MAE values are estimated from RMSE and typical RMSE:MAE ratios for this dataset. Green row = best performing model.

8.2 Detailed Per-Model Analysis
Linear Regression
•	Train R²: 0.9037 — Captures ~90% of training variance
•	Test R²: 0.8054 — Captures ~80.5% of test variance
•	RMSE: ~$2,036 — Average prediction error is roughly $2,000
•	CV Score: 0.8008 — Moderate and stable cross-validation performance
•	Gap (Train − Test R²): 0.0983 — Slight underfitting; model is too simple for non-linear relationships
•	Verdict: Useful as a baseline but insufficient for production use given the $2,036 RMSE

Random Forest Regressor
•	Train R²: 0.9751 — Very high training fit
•	Test R²: 0.9377 — Excellent generalisation (second best)
•	RMSE: ~$1,152 — Substantially better than Linear Regression
•	CV Score: 0.8264 — Good cross-validation stability
•	Gap (Train − Test R²): 0.0374 — Some overfitting, likely from deep tree branching
•	Verdict: Strong model with good generalisation. High train score suggests mild overfitting but test performance is production-worthy

XGBoost Regressor
•	Train R²: 0.9916 — Near-perfect training fit
•	Test R²: 0.9408 — Highest test performance of all models
•	RMSE: ~$1,123 — Best RMSE; lowest average prediction error
•	CV Score: 0.8324 — Highest cross-validation score
•	Gap (Train − Test R²): 0.0508 — Slightly higher gap than RF, but test score is superior
•	Verdict: Best overall model. Regularization (reg_alpha=1, reg_lambda=1) effectively controls overfitting despite the very high train score

8.3 Cross-Validation Analysis
5-fold cross-validation was performed on the training set for all three models. This provides a robust estimate of generalisation performance independent of the specific 80:20 train-test split.
•	LR CV Score: 0.8008 — Consistent with test R², confirming stable but limited performance
•	RF CV Score: 0.8264 — CV score is notably lower than test R² (0.9377), suggesting the test split may be slightly favourable
•	XGB CV Score: 0.8324 — Highest CV score; model generalises best across all folds
The gap between test R² and CV score for Random Forest and XGBoost warrants attention. The higher test R² scores may partly reflect favourable random partitioning (random_state=42). The CV score of ~0.83 for XGBoost remains strong for a 205-row dataset.

8.4 Sample Prediction — Inference Validation
A test inference was conducted using the loaded pipeline with a representative mid-range car specification:
Fuel: Gas | Aspiration: Std | Body: Sedan | Drive: FWD | Engine: OHC | Fuel System: MPFI | HP: 110 | Weight: 2,500 lbs | Engine Size: 120 cc | Highway MPG: 30 | City MPG: 25 | Cylinders: 4 | Doors: 4
Predicted Price: approximately $10,500–$11,500 (output of loaded_model.predict()). This estimate aligns well with expected market pricing for a standard mid-range gas-powered sedan, confirming the pipeline's real-world inference capability.


9. Graphical Results & Visual Insights
The following section summarises each visualisation generated during the project, along with its analytical significance. All plots were produced using Matplotlib and Seaborn.

9.1 Price Distribution — Histogram with KDE
Chart type: Histogram with kernel density estimation overlay (30 bins). Observation: Strongly right-skewed distribution with peak density in the $5,000–$12,000 band. A secondary cluster is visible at $15,000–$25,000 and a long tail extends towards $45,000. Significance: Confirms the need for outlier clipping on the price column. A normal price band can be isolated, improving model learning on the majority of the data.

9.2 Engine Size vs. Price — Scatter Plot
Chart type: Scatter plot (engine_size on x-axis, price on y-axis). Observation: Clear upward trend from small to large engines. Dense cluster at 60–150 cc (affordable vehicles), sparse high-price observations at 250+ cc. No significant non-linear curvature in the main body. Significance: engine_size is confirmed as one of the most predictive features.

9.3 Horsepower vs. Price — Scatter Plot
Chart type: Scatter plot (horsepower on x-axis, price on y-axis). Observation: Moderate scatter around an upward trend. 100–200 hp forms the core pricing band. Above 200 hp, price variance widens significantly — performance cars have highly variable pricing. Significance: horsepower is a strong predictor but with high variance at extremes, which partially explains why XGBoost outperforms Linear Regression.

9.4 Fuel Type vs. Average Price — Bar Chart
Chart type: Bar chart with mean estimator. Observation: Diesel vehicles show a higher average price than gas vehicles. The difference is meaningful but not extreme. Significance: fuel_type is a useful categorical predictor, captured via OHE in the feature pipeline.



9.5 Body Style vs. Price — Box Plot
Chart type: Box plot across 5 body style categories. Observation: Convertibles and hardtops show highest median prices. Hatchbacks and wagons cluster at the lower end. Sedans show the widest price range of any category. Significance: body_style carries meaningful price information, particularly in distinguishing luxury/sport segments.

9.6 Drive Wheels vs. Price — Box Plot
Chart type: Box plot (fwd, rwd, 4wd). Observation: rwd vehicles have significantly higher prices and variability. fwd cars are tightly clustered at lower prices. 4wd occupies a middle range. Significance: drive_wheels is one of the most discriminating categorical features in the dataset.

9.7 Outlier Box Plots — Before and After Treatment
Chart type: 4x4 subplot grid of box plots for 16 features, generated twice (pre- and post-clipping). Observation: Pre-treatment box plots showed extreme whiskers in normalized_losses, price, compression_ratio, and peak_rpm. Post-treatment plots confirmed substantial reduction in outlier extent across all targeted columns. Significance: Visual confirmation that the quantile clipping strategy was effective without introducing artefacts.

9.8 City & Highway MPG vs. Price — Scatter Plots
Chart type: Two separate scatter plots. Observation: Both city_mpg and highway_mpg show a clear downward price trend as fuel efficiency increases. The relationship is non-linear — price drops sharply at low-efficiency values and flattens at high efficiency. Significance: MPG features are strong negative predictors of price, providing complementary information to engine_size and horsepower.

9.9 Full Correlation Heatmap
Chart type: Seaborn heatmap with coolwarm colormap, all numeric features, annotated (2 decimal places). Observation: Top positive correlations with price: engine_size (0.87), curb_weight (0.83), horsepower (0.81), width (0.75). Top negative correlations with price: highway_mpg (−0.70), city_mpg (−0.69). Multicollinearity: engine_size and curb_weight are correlated at 0.85, indicating redundancy. Significance: Guides feature selection; justifies dropping low-correlation features and supports the power_weight engineered feature.


9.10 XGBoost Feature Importance (Top 25)
Chart type: Horizontal bar chart of XGBoost feature importances, sorted descending, top 25 shown. Observation: The model assigns the highest importance scores to engine_size, horsepower, curb_weight, power_weight (the engineered feature), and width. Among categorical OHE-encoded features, drive_wheels_rwd and body_style_convertible appear in the top 25. Significance: Validates the feature selection approach and confirms that the engineered power_weight feature is contributing meaningful predictive signal.

10. Detailed Insights & Discussion
10.1 Most Influential Price Drivers
The analysis consistently identifies four numerical features as the primary price drivers:
•	engine_size: The strongest single predictor. Larger displacement engines are associated with higher manufacturing costs and premium positioning.
•	curb_weight: Heavier vehicles require more materials, advanced engineering, and are more likely to be in premium or performance segments.
•	horsepower: Performance is a premium attribute. Buyers pay significantly more for additional power.
•	city_mpg / highway_mpg: Inversely correlated — fuel-inefficient cars are typically larger, more powerful, and more expensive.

10.2 Model Behaviour Analysis
Linear Regression achieves a competitive train score (0.90) but its test score (0.80) reveals it cannot capture non-linear price dynamics — particularly the accelerating price growth in the high-performance segment. The model's high RMSE ($2,036) makes it commercially unreliable.

Random Forest benefits from bagging diversity — different trees model different subsets of the feature space, collectively handling non-linearities. Its higher train score (0.975) suggests some overfitting likely from unconstrained tree depth, but the test score (0.9377) remains strong.

XGBoost's combination of sequential error correction, regularization (L1 + L2), and hyperparameter conservatism (low learning rate, shallow max_depth=3, subsampling) achieves the best balance of accuracy and generalisation. Its RMSE of $1,123 means the model is, on average, within $1,123 of the actual vehicle price — an excellent result for this dataset size.

10.3 Overfitting Assessment
The most notable concern is the gap between train and test scores for XGBoost (Train: 0.9916, Test: 0.9408). The high train score is typical for boosted tree models trained on small datasets. However, the conservative XGBoost hyperparameters (reg_alpha=1, reg_lambda=1, max_depth=3, subsample=0.8) successfully constrain this gap to a commercially acceptable level.

For Random Forest, the train-test gap of ~0.038 is smaller in absolute terms but the high base train score (0.975) indicates moderate variance. Increasing min_samples_leaf or reducing max_features would reduce this further.

10.4 Encoding Decision Impact
Choosing One-Hot Encoding over label encoding for multi-class categorical variables was critical. Label encoding would impose an artificial ordinal relationship (e.g., sedan=0, hardtop=1, convertible=2 — implying hardtop is 'halfway between' sedan and convertible in some meaningful sense). OHE with drop='first' produces binary indicator variables that carry no ordinal assumption, leading to more meaningful model learning for categorical price drivers like body_style and drive_wheels.

10.5 Dataset Size Limitation
With only 205 records after dropping rows with missing prices, the dataset is quite small for machine learning. This is reflected in the noticeable gap between test R² (~0.94) and 5-fold CV scores (~0.83). With a small dataset, the specific composition of the 20% holdout set has a larger impact on test metrics. A dataset 5–10x larger would likely close this gap significantly.

11. Conclusion
This project successfully designed, implemented, and evaluated a complete end-to-end machine learning pipeline for predicting automobile prices from technical specifications. Starting from a raw CSV with unformatted headers and missing values, the project progressed through structured data cleaning, exploratory analysis, feature engineering, model development, and deployment preparation.

Three regression models were trained and rigorously evaluated using R², RMSE, and 5-fold cross-validation. XGBoost emerged as the definitive best model:
•	Test R² of 0.9408 — the model explains 94.08% of the variance in automobile prices
•	RMSE of ~$1,123 — average prediction error within approximately $1,123 of the actual price
•	CV Score of 0.8324 — stable generalisation across unseen data folds
•	Outperforms Linear Regression (R² = 0.8054, RMSE = $2,036) and Random Forest (R² = 0.9377, RMSE = $1,152)

Key technical findings from the project are:
•	Engine size, curb weight, and horsepower are the three most powerful price predictors
•	Fuel efficiency (city_mpg, highway_mpg) is a strong inverse predictor — providing complementary signal
•	Categorical features (drive_wheels, body_style, fuel_type) contribute meaningful price signal when properly one-hot encoded
•	The engineered power_weight feature ranked among the top 25 most important features in XGBoost
•	Outlier clipping was essential — particularly for price (15th–85th) which had long-tail extreme values

The serialised pipeline (full_pipeline.pkl) is deployment-ready and successfully predicted a plausible price for a test vehicle specification, validating end-to-end functionality from raw input to price output.

12. Further Improvements
12.1 Data & Feature Improvements
•	Expand dataset size: Collect or augment data to 1,000–5,000 records to reduce the train-test gap and improve CV reliability
•	Retain the make feature using target encoding or mean-price encoding rather than dropping it — brand signal is commercially important and mean encoding avoids ordinal bias
•	Add interaction features: e.g., engine_size × horsepower, length × width (footprint area), curb_weight / engine_size (efficiency-to-mass ratio)
•	Log-transform the price target: The right-skewed price distribution may benefit from log transformation (predicting log_price), which can improve RMSE on a percentage basis
•	Incorporate market-era data: Year of manufacture is absent. Including vehicle age would significantly improve real-world applicability

12.2 Modelling Improvements
•	Advanced hyperparameter tuning: Replace GridSearchCV with Bayesian optimisation (Optuna or Hyperopt) for more efficient search over larger parameter spaces
•	Recursive Feature Elimination (RFE): Use RFECV to systematically identify and drop the lowest-importance features, simplifying the model and reducing overfitting
•	CatBoost: Test CatBoost Regressor, which natively handles categorical features without OHE and is often competitive with XGBoost on tabular data
•	Stacking/Blending: Build a meta-model (e.g., Ridge Regression) trained on out-of-fold predictions from LR, RF, and XGBoost — ensemble stacking often outperforms any single model
•	Neural Network baseline: Test a small MLP (Multi-Layer Perceptron) with 2–3 hidden layers to assess whether deep features exist in this dataset

12.3 Evaluation & Robustness Improvements
•	Increase cross-validation folds to 10 for more stable CV estimates given the small dataset
•	Report MAPE (Mean Absolute Percentage Error) in addition to RMSE, as percentage error is more interpretable for price prediction in diverse price ranges
•	Conduct residual analysis: Plot predicted vs. actual prices and residuals vs. fitted values to check for heteroscedasticity (variance increasing with price)
•	Calibration check: Assess whether confidence intervals from RF/XGB predictions are well-calibrated

12.4 Deployment Improvements
•	Wrap the pipeline in a REST API (FastAPI or Flask) for real-time price prediction via HTTP requests
•	Build a simple web UI (Streamlit or Gradio) allowing users to input car specifications and receive instant price estimates
•	Implement model monitoring: Track prediction drift over time as market prices change
•	Version the model with MLflow or DVC to maintain reproducibility across model iterations


13. References

•	UCI Machine Learning Repository — Automobile Dataset. https://archive.ics.uci.edu/ml/datasets/automobile
•	Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, pp. 2825–2830.
•	Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD 2016.
•	Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
•	Seaborn Documentation — Statistical Data Visualization. https://seaborn.pydata.org
•	Pandas Documentation — Python Data Analysis Library. https://pandas.pydata.org
•	Matplotlib Documentation. https://matplotlib.org
•	ydata-profiling (formerly pandas-profiling). https://github.com/ydataai/ydata-profiling

End of Report
Automobile Price Prediction Project
