# Traffic Volume Prediction using Data Science

## Quick Start
```
pip install -r requirements.txt
python traffic_prediction.py
```
All plots are saved inside the `plots/` folder.  
The dataset is auto-generated as `traffic_dataset.csv`.

## Dashboard
Open `traffic_dashboard.html` in any browser for an interactive visual dashboard featuring:
- **Live Predictor** — enter Hour, Day, Weather, Holiday and get instant traffic prediction
- **Analysis Plots** — all 7 EDA & evaluation charts with click-to-enlarge modal
- **Pipeline overview** — visual step-by-step ML pipeline
- **Key Stats** — accuracy, dataset size, features at a glance

## Project Structure
```
traffic_project/
├── traffic_prediction.py      ← Main script (run this)
├── traffic_dashboard.html     ← Interactive web dashboard (open in browser)
├── traffic_dataset.csv        ← Auto-generated dataset
├── requirements.txt           ← Python dependencies
├── README.md                  ← This file
└── plots/                     ← All EDA + evaluation plots
    ├── plot1_traffic_by_hour.png
    ├── plot2_traffic_distribution.png
    ├── plot3_weather_vs_traffic.png
    ├── plot4_correlation_heatmap.png
    ├── plot5_day_vs_traffic.png
    ├── plot6_confusion_matrix.png
    └── plot7_feature_importance.png
```

## Pipeline Summary
1. **Data Generation** – 1200 rows with Hour, Day, Weather, Holiday → Traffic (Low/Medium/High)
2. **Pre-processing** – Missing value check, Label Encoding
3. **EDA** – 5 visualisation plots
4. **Feature Selection** – Hour, Day, Weather, Holiday
5. **Model** – Decision Tree Classifier (max_depth=5)
6. **Evaluation** – Accuracy, Confusion Matrix, Classification Report
7. **Prediction** – Sample inputs predicted live

## Results
| Metric   | Value  |
|----------|--------|
| Accuracy | ~88%   |
| Model    | Decision Tree (depth=5) |
| Classes  | Low, Medium, High |

## Tools Used
- Python 3.x, pandas, numpy, matplotlib, seaborn, scikit-learn
