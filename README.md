# Thermal Foot Inspection

Classifies plantar thermograms as diabetic or control pattern with ResNet-18, with activation maps, ONNX export, a REST API and a web demo.

> Research demo only. It does not diagnose ulcers or any condition.

**Live demo:** add your Streamlit link here

## Results (subject level)

| Metric | CNN CV | CNN test | CNN test 95% CI | Baseline CV | Baseline test |
| --- | --- | --- | --- | --- | --- |
| ROC_AUC | 0.982 | 0.938 | 0.848 - 1.000 | 0.882 | 0.800 |
| PR_AUC | 0.993 | 0.980 | 0.941 - 1.000 | 0.956 | 0.934 |
| Sensitivity | 0.948 | 0.880 | 0.741 - 1.000 | 0.753 | 0.720 |
| Specificity | 0.944 | 0.778 | 0.444 - 1.000 | 0.889 | 0.667 |
| Balanced_accuracy | 0.946 | 0.829 | 0.662 - 0.963 | 0.821 | 0.693 |
| Accuracy | 0.947 | 0.853 | 0.735 - 0.971 | 0.789 | 0.706 |
| F1 | 0.963 | 0.898 | 0.800 - 0.978 | 0.839 | 0.783 |

CV sensitivity and specificity are optimistic because the threshold was chosen on the CV predictions.

![Test results](figures/test_results.png)
![Activation maps](figures/cam_examples.png)

## Method
- 167 subjects (122 diabetic, 45 control), 334 foot images.
- Subject-wise split: 34 test subjects, 5-fold cross-validation on the rest.
- Fixed 25 epochs, class-weighted loss, no colour augmentation.
- Subject score = mean of both feet. A colour-histogram logistic regression is the baseline.

## Run
    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py
    uvicorn api:app --app-dir app      # API docs at http://localhost:8000/docs

Docker:

    docker build -t thermal-foot .
    docker run -p 8000:8000 thermal-foot

To retrain, open the notebook in Colab.

## Limitations
- Small, single-source dataset with no external validation, so the confidence intervals are wide.
- The model may rely on differences in acquisition or colour scaling rather than physiology.
- The web demo scores one foot; the table above averages both feet.
- Input must be a segmented thermogram like those in the dataset.

## Data
[Plantar Thermogram Database](https://ieee-dataport.org/open-access/plantar-thermogram-database-study-diabetic-foot-complications), Hernandez-Contreras et al., CC BY 4.0. The full dataset is not included.
