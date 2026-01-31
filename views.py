import pandas as pd
import numpy as np
from django.shortcuts import render
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import os
from django.conf import settings


csv_path = os.path.join(settings.BASE_DIR, "Mobile Phone Specifications Dataset.csv")
df = pd.read_csv(csv_path)
# Keep only needed columns
df = df[[
    "Name",
    "Brand",
    "Model",
    "Price",
    "RAM (MB)",
    "Internal storage (GB)",
    "Battery capacity (mAh)",
    "Rear camera",
    "Screen size (inches)"
]].dropna()

# Rename columns for easier handling
df.rename(columns={
    "RAM (MB)": "RAM",
    "Internal storage (GB)": "Storage",
    "Battery capacity (mAh)": "Battery",
    "Rear camera": "Camera",
    "Screen size (inches)": "Screen"
}, inplace=True)

# Clean numeric columns
for col in ["Price","RAM","Storage","Battery","Camera","Screen"]:
    df[col] = df[col].astype(str).str.replace(r"[^\d.]", "", regex=True).astype(float)

# Normalize features
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(df[["Price","RAM","Storage","Battery","Camera","Screen"]])

# Django view for recommendation
def recommend(request):
    recommendations = None

    if request.method == "POST":
        # Get user preferences from the form
        user_pref = np.array([[
            float(request.POST["price"]),
            float(request.POST["ram"]),
            float(request.POST["storage"]),
            float(request.POST["battery"]),
            float(request.POST["camera"]),
            float(request.POST["screen"])
        ]])

        # Compute similarity
        similarity = cosine_similarity(scaled_features, user_pref)
        df["Similarity Score"] = similarity

        # Get top 5 phones
        recommendations = df.sort_values("Similarity Score", ascending=False).head(5)

    return render(request, "recommend.html", {"recommendations": recommendations})
from django.shortcuts import render

def recommend(request):
    recommendations = ["iPhone 14", "Samsung Galaxy S23", "Google Pixel 8"]
    return render(request, "recommender/recommend.html", {"recommendations": recommendations})

