# 🛒 Data Cleaning & Visualization Project
**Intern Task — E-Commerce Sales Analysis 2024**

---

## 📁 Project Structure

```
data_cleaning_project/
├── data/
│   └── raw_sales_data.csv          ← Original messy dataset (100 records)
├── notebooks/
│   └── EDA_Notebook.ipynb          ← Step-by-step Jupyter notebook
├── scripts/
│   └── data_analysis.py            ← Full pipeline script (run this!)
├── outputs/
│   ├── cleaned_sales_data.csv      ← Cleaned & enriched dataset
│   ├── dashboard_main.png          ← 6-panel main dashboard
│   ├── statistical_analysis.png    ← Correlation heatmap + boxplots
│   ├── regional_analysis.png       ← Regional sales breakdown
│   ├── product_delivery.png        ← Top products + delivery analysis
│   └── summary_report.txt          ← Text summary of key findings
└── README.md
```

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn
```

### 2. Run the Script
```bash
cd scripts
python data_analysis.py
```

### 3. Open Notebook (Optional)
```bash
cd notebooks
jupyter notebook EDA_Notebook.ipynb
```

---

## 🔍 Data Cleaning Steps Covered

| Issue | Method |
|---|---|
| **Duplicate rows** | `drop_duplicates()` |
| **Missing Customer_Rating** | Filled with median |
| **Missing Customer_Name** | Filled with "Unknown Customer" |
| **Outliers in Total_Price** | IQR method — capped (not dropped) |
| **Wrong data types** | Order_Date → datetime |
| **Feature Engineering** | Month, Age_Group, Revenue_Per_Item |

---

## 📊 Visualizations Generated

1. **Main Dashboard** — Revenue by category, gender split, monthly trend, payment methods, age-group spend, rating distribution
2. **Statistical Analysis** — Correlation heatmap + boxplots by category
3. **Regional Analysis** — Revenue and orders by region
4. **Product & Delivery** — Top 10 products + delivery days violin plot

---

## 💡 Key Insights

- **Electronics** is the top revenue-generating category
- **North region** leads in total sales
- **Credit Card** is the most preferred payment method (40%+)
- Average customer rating: **4.3 / 5.0**
- Furniture orders have the longest delivery times (~7-8 days)
- One outlier found: a ₹8,50,000 entry (data entry error) — capped

---

## 🛠 Tech Stack

- **Python 3.10+**
- **Pandas** — Data cleaning & manipulation
- **NumPy** — Numerical operations
- **Matplotlib** — Custom visualizations
- **Seaborn** — Statistical plots

---

*Intern Task Submission — Data Analytics*
