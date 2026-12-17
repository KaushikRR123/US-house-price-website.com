
import requests

url = "http://127.0.0.1:5000/predict"

house_data = {
    "bedrooms": 3,
    "bathrooms": 2.0,
    "sqft_living": 1800,
    "sqft_lot": 5000,
    "floors": 1.0,
    "waterfront": 0,
    "view": 0,
    "condition": 3,
    "grade": 7,
    "sqft_above": 1400,
    "sqft_basement": 400,
    "yr_built": 2005,
    "yr_renovated": 0,
    "zipcode": 98003,
    "lat": 47.3,
    "long": -122.3,
    "sale_year": 2015,
    "sale_month": 5,
    "sqft_living15": 1700,
    "sqft_lot15": 5000
}

response = requests.post(url, json=house_data)

print("HTTP Status:", response.status_code)
print("API Response:")
print(response.json())
