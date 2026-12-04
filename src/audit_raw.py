import pandas as pd

orders = pd.read_csv("data/olist_orders_dataset.csv")
print(orders.shape)
orders.info()
print(orders.isna().sum())
print(orders.duplicated("order_id").sum())
print(orders["order_status"].value_counts())