
"""Transformaciones sin estado adaptadas para Airbnb."""
import pandas as pd

# Excluidas por fuga de datos (data leakage): 'price' y 'log_price' (el objetivo) y las variables
# derivadas del precio, 'price_quote_total_price' y 'estimated_revenue_l365d'.
NUMERICAS = ["hosts_time_as_user_years", "hosts_time_as_user_months", "hosts_time_as_host_years", "hosts_time_as_host_months",
             "host_listings_count", "latitude", "longitude", "accommodates", "bedrooms", "beds", "minimum_nights",
             "maximum_nights", "minimum_minimum_nights","maximum_minimum_nights", "maximum_maximum_nights", "minimum_nights_avg_ntm", "maximum_nights_avg_ntm", "availability_30",
             "availability_60", "availability_90", "availability_365", "number_of_reviews", "number_of_reviews_ltm", "number_of_reviews_l30d", "availability_eoy",
             "number_of_reviews_ly", "estimated_occupancy_l365d", "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
             "review_scores_checkin", "review_scores_communication", "review_scores_location", "review_scores_value", "calculated_host_listings_count",
             "calculated_host_listings_count_entire_homes", "calculated_host_listings_count_private_rooms", "calculated_host_listings_count_shared_rooms", "reviews_per_month"]

CATEGORICAS = ["property_type", "bathrooms_text", "neighbourhood_cleansed", "room_type", "last_scraped",
               "calendar_last_scraped", "host_has_profile_pic", "host_identity_verified", "host_is_superhost",
               "host_location", "license", "price_quote_checkout_date", "price_quote_checkin_date"]

PREDICTORES = NUMERICAS + CATEGORICAS

def agregar_predictores(X: pd.DataFrame) -> pd.DataFrame:
    """Sin transformaciones adicionales por ahora: devuelve una copia."""
    return X.copy()
