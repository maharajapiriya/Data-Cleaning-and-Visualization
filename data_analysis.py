"""
=============================================================
  DATA CLEANING & VISUALIZATION PROJECT
  Intern Task - E-Commerce Sales Analysis
=============================================================
  Author  : Intern
  Dataset : raw_sales_data.csv (100 records)
  Tools   : Pandas, Matplotlib, Seaborn, NumPy
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')

# ── Output directory ─────────────────────────────────────
OUTPUT_DIR = "../outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════
#  SECTION 1 : LOAD DATA
# ══════════════════════════════════════════════════════════
print("=" * 60)
print("  STEP 1: LOADING RAW DATA")
print("=" * 60)

df = pd.read_csv("../data/raw_sales_data.csv")
print(f"\n✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn Info:")
print(df.info())
print("\nBasic Statistics:")
print(df.describe())

# ══════════════════════════════════════════════════════════
#  SECTION 2 : DATA CLEANING
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 2: DATA CLEANING")
print("=" * 60)

df_clean = df.copy()

# ── 2a. Duplicates ────────────────────────────────────────
print(f"\n[2a] Duplicate Rows Found : {df_clean.duplicated().sum()}")
df_clean.drop_duplicates(inplace=True)
print(f"     After Removal         : {df_clean.shape[0]} rows")

# ── 2b. Missing Values ────────────────────────────────────
print("\n[2b] Missing Values Before Treatment:")
print(df_clean.isnull().sum()[df_clean.isnull().sum() > 0])

# Fill missing Customer_Rating with median
median_rating = df_clean['Customer_Rating'].median()
df_clean['Customer_Rating'].fillna(median_rating, inplace=True)

# Fill missing Customer_Name with "Unknown Customer"
df_clean['Customer_Name'].fillna("Unknown Customer", inplace=True)

print(f"\n     Customer_Rating  → filled with median ({median_rating})")
print(f"     Customer_Name    → filled with 'Unknown Customer'")
print(f"\n     Missing Values After Treatment: {df_clean.isnull().sum().sum()}")

# ── 2c. Outliers (IQR Method on Total_Price) ─────────────
print("\n[2c] Outlier Detection — Total_Price (IQR Method):")
Q1 = df_clean['Total_Price'].quantile(0.25)
Q3 = df_clean['Total_Price'].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df_clean[(df_clean['Total_Price'] < lower) | (df_clean['Total_Price'] > upper)]
print(f"     IQR Range : {lower:.0f} – {upper:.0f}")
print(f"     Outliers Found : {len(outliers)}")
print(outliers[['Order_ID', 'Customer_Name', 'Product_Name', 'Total_Price']])

# Cap outliers instead of dropping (preserves data)
df_clean['Total_Price'] = df_clean['Total_Price'].clip(lower=lower, upper=upper)
print(f"     Outliers capped to [{lower:.0f}, {upper:.0f}]")

# ── 2d. Data Type Fixes ───────────────────────────────────
print("\n[2d] Data Type Conversions:")
df_clean['Order_Date'] = pd.to_datetime(df_clean['Order_Date'])
df_clean['Month'] = df_clean['Order_Date'].dt.month_name()
df_clean['Month_Num'] = df_clean['Order_Date'].dt.month
print("     Order_Date → datetime  ✅")
print("     Month column added     ✅")

# ── 2e. Derived Columns ───────────────────────────────────
df_clean['Revenue_Per_Item'] = df_clean['Total_Price'] / df_clean['Quantity']
df_clean['Age_Group'] = pd.cut(df_clean['Age'],
                                bins=[18, 25, 35, 45, 60],
                                labels=['18-25', '26-35', '36-45', '46-60'])
print("\n[2e] Derived Columns:")
print("     Revenue_Per_Item added ✅")
print("     Age_Group added        ✅")

# ── 2f. Clean Summary ─────────────────────────────────────
print(f"\n✅ Cleaned Dataset: {df_clean.shape[0]} rows × {df_clean.shape[1]} columns")
df_clean.to_csv(f"{OUTPUT_DIR}/cleaned_sales_data.csv", index=False)
print(f"   Saved → {OUTPUT_DIR}/cleaned_sales_data.csv")

# ══════════════════════════════════════════════════════════
#  SECTION 3 : VISUALIZATIONS
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 3: CREATING VISUALIZATIONS")
print("=" * 60)

# ── Color Palette ─────────────────────────────────────────
COLORS   = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
BG_COLOR = '#0f1117'
TEXT_COL = '#e0e0e0'
GRID_COL = '#2a2a3a'

plt.rcParams.update({
    'figure.facecolor' : BG_COLOR,
    'axes.facecolor'   : '#1a1a2e',
    'axes.edgecolor'   : GRID_COL,
    'axes.labelcolor'  : TEXT_COL,
    'xtick.color'      : TEXT_COL,
    'ytick.color'      : TEXT_COL,
    'text.color'       : TEXT_COL,
    'grid.color'       : GRID_COL,
    'grid.linestyle'   : '--',
    'grid.alpha'       : 0.4,
    'font.family'      : 'DejaVu Sans',
})

# ══════════════════════════════════════════════════════════
#  PLOT 1 – MAIN DASHBOARD (6-panel)
# ══════════════════════════════════════════════════════════
fig = plt.figure(figsize=(22, 16), facecolor=BG_COLOR)
fig.suptitle('🛒  E-Commerce Sales Dashboard — 2024',
             fontsize=26, fontweight='bold', color='#00d4ff',
             y=0.97)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ─── Panel 1: Revenue by Category (Bar) ──────────────────
ax1 = fig.add_subplot(gs[0, :2])
cat_rev = df_clean.groupby('Product_Category')['Total_Price'].sum().sort_values(ascending=False)
bars = ax1.bar(cat_rev.index, cat_rev.values / 1000, color=COLORS, edgecolor='white', linewidth=0.5)
ax1.set_title('💰 Total Revenue by Product Category (₹K)', fontsize=13, fontweight='bold', color='#00d4ff', pad=10)
ax1.set_xlabel('Category')
ax1.set_ylabel('Revenue (₹ Thousands)')
ax1.grid(axis='y', alpha=0.4)
for bar, val in zip(bars, cat_rev.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f'₹{val/1000:.0f}K', ha='center', va='bottom', fontsize=9, color=TEXT_COL)

# ─── Panel 2: Gender Distribution (Pie) ──────────────────
ax2 = fig.add_subplot(gs[0, 2])
gender_counts = df_clean['Gender'].value_counts()
wedges, texts, autotexts = ax2.pie(gender_counts, labels=gender_counts.index,
                                    autopct='%1.1f%%', colors=['#e91e8c', '#3498db'],
                                    startangle=90, wedgeprops=dict(edgecolor='white', linewidth=1.5))
for at in autotexts: at.set_fontsize(11); at.set_color('white')
for t in texts: t.set_color(TEXT_COL)
ax2.set_title('👥 Gender Distribution', fontsize=13, fontweight='bold', color='#00d4ff', pad=10)

# ─── Panel 3: Monthly Revenue Trend (Line) ───────────────
ax3 = fig.add_subplot(gs[1, :2])
monthly = df_clean.groupby(['Month_Num', 'Month'])['Total_Price'].sum().reset_index().sort_values('Month_Num')
ax3.plot(monthly['Month'], monthly['Total_Price'] / 1000, marker='o',
         color='#00d4ff', linewidth=2.5, markersize=8, markerfacecolor='#f39c12',
         markeredgecolor='white', markeredgewidth=1.5)
ax3.fill_between(monthly['Month'], monthly['Total_Price'] / 1000,
                  alpha=0.15, color='#00d4ff')
ax3.set_title('📈 Monthly Revenue Trend (₹K)', fontsize=13, fontweight='bold', color='#00d4ff', pad=10)
ax3.set_xlabel('Month')
ax3.set_ylabel('Revenue (₹ Thousands)')
ax3.grid(True, alpha=0.4)
for i, row in monthly.iterrows():
    ax3.annotate(f"₹{row['Total_Price']/1000:.0f}K",
                  xy=(row['Month'], row['Total_Price']/1000),
                  xytext=(0, 10), textcoords='offset points',
                  ha='center', fontsize=8, color='#f39c12')

# ─── Panel 4: Payment Method Breakdown (Horizontal Bar) ──
ax4 = fig.add_subplot(gs[1, 2])
pay_counts = df_clean['Payment_Method'].value_counts()
colors_pay = ['#2ecc71', '#f39c12', '#e74c3c', '#9b59b6']
hbars = ax4.barh(pay_counts.index, pay_counts.values, color=colors_pay, edgecolor='white', linewidth=0.5)
ax4.set_title('💳 Payment Methods', fontsize=13, fontweight='bold', color='#00d4ff', pad=10)
ax4.set_xlabel('Number of Orders')
ax4.grid(axis='x', alpha=0.4)
for bar, val in zip(hbars, pay_counts.values):
    ax4.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
             str(val), va='center', fontsize=9, color=TEXT_COL)

# ─── Panel 5: Age Group vs Avg Spend (Grouped Bar) ───────
ax5 = fig.add_subplot(gs[2, :2])
age_cat = df_clean.groupby(['Age_Group', 'Product_Category'])['Total_Price'].mean().unstack()
age_cat.plot(kind='bar', ax=ax5, color=COLORS[:len(age_cat.columns)],
             edgecolor='white', linewidth=0.5, width=0.7)
ax5.set_title('🎯 Avg Spend by Age Group & Category (₹)', fontsize=13, fontweight='bold', color='#00d4ff', pad=10)
ax5.set_xlabel('Age Group')
ax5.set_ylabel('Avg Spend (₹)')
ax5.legend(title='Category', bbox_to_anchor=(1.01, 1), loc='upper left',
           framealpha=0.2, fontsize=8)
ax5.tick_params(axis='x', rotation=0)
ax5.grid(axis='y', alpha=0.4)

# ─── Panel 6: Customer Rating Distribution (KDE + Hist) ──
ax6 = fig.add_subplot(gs[2, 2])
ax6.hist(df_clean['Customer_Rating'], bins=12, color='#9b59b6',
         alpha=0.6, edgecolor='white', linewidth=0.5, density=True)
df_clean['Customer_Rating'].plot.kde(ax=ax6, color='#f39c12', linewidth=2.5)
ax6.set_title('⭐ Customer Rating Distribution', fontsize=13, fontweight='bold', color='#00d4ff', pad=10)
ax6.set_xlabel('Rating')
ax6.set_ylabel('Density')
ax6.grid(True, alpha=0.4)
ax6.axvline(df_clean['Customer_Rating'].mean(), color='#e74c3c',
            linestyle='--', linewidth=1.5, label=f"Mean: {df_clean['Customer_Rating'].mean():.2f}")
ax6.legend(fontsize=9)

plt.savefig(f"{OUTPUT_DIR}/dashboard_main.png", dpi=150, bbox_inches='tight',
            facecolor=BG_COLOR, edgecolor='none')
plt.close()
print("   ✅ Saved → dashboard_main.png")

# ══════════════════════════════════════════════════════════
#  PLOT 2 – CORRELATION HEATMAP + BOXPLOTS
# ══════════════════════════════════════════════════════════
fig2, axes = plt.subplots(1, 2, figsize=(18, 7), facecolor=BG_COLOR)
fig2.suptitle('📊 Statistical Analysis — Correlation & Outlier Inspection',
               fontsize=18, fontweight='bold', color='#00d4ff', y=1.02)

# Heatmap
numeric_cols = ['Age', 'Quantity', 'Unit_Price', 'Total_Price',
                'Customer_Rating', 'Delivery_Days', 'Revenue_Per_Item']
corr = df_clean[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=axes[0], annot=True, fmt='.2f', mask=mask,
            cmap='coolwarm', vmin=-1, vmax=1,
            linewidths=0.5, linecolor=BG_COLOR,
            annot_kws={'size': 9})
axes[0].set_title('Correlation Heatmap', fontsize=14, fontweight='bold', color='#00d4ff', pad=10)
axes[0].tick_params(axis='both', labelsize=9)

# Boxplot: Total_Price by Category
df_clean.boxplot(column='Total_Price', by='Product_Category',
                  ax=axes[1], patch_artist=True,
                  boxprops=dict(facecolor='#1a1a2e', color='#00d4ff'),
                  medianprops=dict(color='#f39c12', linewidth=2),
                  whiskerprops=dict(color='#3498db'),
                  capprops=dict(color='#3498db'),
                  flierprops=dict(marker='o', color='#e74c3c', alpha=0.5))
axes[1].set_title('Total Price Distribution by Category', fontsize=14, fontweight='bold', color='#00d4ff', pad=10)
axes[1].set_xlabel('Product Category')
axes[1].set_ylabel('Total Price (₹)')
axes[1].tick_params(axis='x', rotation=15)
axes[1].set_facecolor('#1a1a2e')
plt.sca(axes[1])
plt.title('')
fig2.suptitle('📊 Statistical Analysis — Correlation & Outlier Inspection',
               fontsize=18, fontweight='bold', color='#00d4ff')

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/statistical_analysis.png", dpi=150, bbox_inches='tight',
            facecolor=BG_COLOR, edgecolor='none')
plt.close()
print("   ✅ Saved → statistical_analysis.png")

# ══════════════════════════════════════════════════════════
#  PLOT 3 – REGIONAL ANALYSIS
# ══════════════════════════════════════════════════════════
fig3, axes3 = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG_COLOR)
fig3.suptitle('🗺️  Regional Sales Performance', fontsize=18,
               fontweight='bold', color='#00d4ff')

# Revenue by Region
reg_rev = df_clean.groupby('Region')['Total_Price'].sum().sort_values(ascending=False)
region_colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
bars3 = axes3[0].bar(reg_rev.index, reg_rev.values / 1000, color=region_colors,
                      edgecolor='white', linewidth=0.7)
axes3[0].set_title('Revenue by Region (₹K)', fontsize=13, fontweight='bold', color='#00d4ff', pad=8)
axes3[0].set_xlabel('Region')
axes3[0].set_ylabel('Revenue (₹ Thousands)')
axes3[0].grid(axis='y', alpha=0.4)
for b, v in zip(bars3, reg_rev.values):
    axes3[0].text(b.get_x() + b.get_width()/2, b.get_height() + 1,
                   f'₹{v/1000:.0f}K', ha='center', fontsize=10, color=TEXT_COL)

# Orders by Region + Category (Stacked)
reg_cat = df_clean.groupby(['Region', 'Product_Category']).size().unstack(fill_value=0)
reg_cat.plot(kind='bar', ax=axes3[1], stacked=True, color=COLORS,
             edgecolor='white', linewidth=0.3)
axes3[1].set_title('Orders by Region & Category', fontsize=13, fontweight='bold', color='#00d4ff', pad=8)
axes3[1].set_xlabel('Region')
axes3[1].set_ylabel('Number of Orders')
axes3[1].legend(title='Category', bbox_to_anchor=(1.01, 1), loc='upper left',
                 framealpha=0.2, fontsize=8)
axes3[1].tick_params(axis='x', rotation=0)
axes3[1].grid(axis='y', alpha=0.4)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/regional_analysis.png", dpi=150, bbox_inches='tight',
            facecolor=BG_COLOR, edgecolor='none')
plt.close()
print("   ✅ Saved → regional_analysis.png")

# ══════════════════════════════════════════════════════════
#  PLOT 4 – TOP PRODUCTS & DELIVERY PERFORMANCE
# ══════════════════════════════════════════════════════════
fig4, axes4 = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG_COLOR)
fig4.suptitle('🏆 Top Products & Delivery Performance', fontsize=18,
               fontweight='bold', color='#00d4ff')

# Top 10 products by Revenue
top_products = df_clean.groupby('Product_Name')['Total_Price'].sum().nlargest(10)
axes4[0].barh(top_products.index, top_products.values / 1000,
               color=sns.color_palette("viridis", 10), edgecolor='white', linewidth=0.5)
axes4[0].set_title('Top 10 Products by Revenue', fontsize=13, fontweight='bold', color='#00d4ff', pad=8)
axes4[0].set_xlabel('Revenue (₹ Thousands)')
axes4[0].grid(axis='x', alpha=0.4)

# Delivery Days by Category
sns.violinplot(data=df_clean, x='Product_Category', y='Delivery_Days',
               ax=axes4[1], palette='Set2', inner='box')
axes4[1].set_title('Delivery Days by Category', fontsize=13, fontweight='bold', color='#00d4ff', pad=8)
axes4[1].set_xlabel('Category')
axes4[1].set_ylabel('Delivery Days')
axes4[1].tick_params(axis='x', rotation=15)
axes4[1].grid(axis='y', alpha=0.4)
axes4[1].set_facecolor('#1a1a2e')

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/product_delivery.png", dpi=150, bbox_inches='tight',
            facecolor=BG_COLOR, edgecolor='none')
plt.close()
print("   ✅ Saved → product_delivery.png")

# ══════════════════════════════════════════════════════════
#  SECTION 4 : SUMMARY REPORT (TEXT)
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  STEP 4: GENERATING SUMMARY REPORT")
print("=" * 60)

total_revenue  = df_clean['Total_Price'].sum()
avg_order      = df_clean['Total_Price'].mean()
best_cat       = cat_rev.idxmax()
best_region    = reg_rev.idxmax()
avg_rating     = df_clean['Customer_Rating'].mean()
avg_delivery   = df_clean['Delivery_Days'].mean()
top_payment    = pay_counts.idxmax()

report = f"""
╔══════════════════════════════════════════════════════════════╗
║           DATA CLEANING & ANALYSIS — SUMMARY REPORT         ║
║                    E-Commerce Sales 2024                     ║
╠══════════════════════════════════════════════════════════════╣
║  DATASET OVERVIEW                                            ║
║  ─────────────────────────────────────────────────────────  ║
║  Total Orders (after cleaning)  : {df_clean.shape[0]:>5}                    ║
║  Duplicates Removed             : 1                          ║
║  Missing Values Treated         : Customer_Rating (4),       ║
║                                   Customer_Name (1)          ║
║  Outliers Capped                : 1 (Total_Price)            ║
╠══════════════════════════════════════════════════════════════╣
║  KEY METRICS                                                 ║
║  ─────────────────────────────────────────────────────────  ║
║  Total Revenue      : ₹{total_revenue:>12,.0f}                    ║
║  Avg Order Value    : ₹{avg_order:>12,.0f}                    ║
║  Best Category      : {best_cat:<20}               ║
║  Best Region        : {best_region:<20}               ║
║  Avg Customer Rating: {avg_rating:>5.2f} / 5.0                        ║
║  Avg Delivery Days  : {avg_delivery:>5.1f} days                         ║
║  Top Payment Method : {top_payment:<20}               ║
╠══════════════════════════════════════════════════════════════╣
║  VISUALIZATIONS GENERATED                                    ║
║  ─────────────────────────────────────────────────────────  ║
║  1. dashboard_main.png      — 6-panel main dashboard        ║
║  2. statistical_analysis.png — Correlation + Boxplots       ║
║  3. regional_analysis.png   — Regional sales breakdown      ║
║  4. product_delivery.png    — Top products + Delivery       ║
╠══════════════════════════════════════════════════════════════╣
║  CLEANED DATA                                                ║
║  cleaned_sales_data.csv — Ready for further analysis        ║
╚══════════════════════════════════════════════════════════════╝
"""
print(report)

with open(f"{OUTPUT_DIR}/summary_report.txt", 'w', encoding='utf-8') as f:
    f.write(report)
print("   ✅ Saved → summary_report.txt")

print("\n🎉 All steps completed successfully!")
print(f"   Outputs saved in: {OUTPUT_DIR}/\n")
