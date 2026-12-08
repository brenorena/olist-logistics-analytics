import pandas as pd

orders = pd.read_csv("data/olist_orders_dataset.csv")
print(f"Dimensões da Tabela  {orders.shape}")

orders.info()

print(f"Soma de NA  {orders.isna().sum()}")

print(f"Soma de DPCLT order id  {orders.duplicated("order_id").sum()}")

print(f"Cont. de Valores da Variável  {orders["order_status"].value_counts()}")

entregues_sem_data = (
    (orders["order_status"] == "delivered")
        & (orders["order_delivered_customer_date"].isna())).sum()
print(f"Pedidos delivered sem data de entrega: {entregues_sem_data}")

nao_entregues_com_data = (
    (orders["order_status"] != "delivered")
        & (orders["order_delivered_customer_date"].notna())).sum()
print(f"Pedidos not delivered com data de entrega: {nao_entregues_com_data}")

colunas_data = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]
for col in colunas_data:    
    nulos_antes = orders[col].isna().sum()
    orders[col] = pd.to_datetime(orders[col], errors="coerce")
    nulos_depois = orders[col].isna().sum()
    assert nulos_antes == nulos_depois, f"Datas Corrompidas na coluna {col}"

entregue_antes_da_compra = (
    orders["order_delivered_customer_date"] < orders["order_purchase_timestamp"]
    ).sum()
print(f"Registros com data de entrega anterior à compra: {entregue_antes_da_compra}")

entregue_antes_de_postado = (
    orders["order_delivered_customer_date"] < orders["order_delivered_carrier_date"]
    ).sum()
print(f"Registros com data de entrega anterior à postagem: {entregue_antes_de_postado}")

print("\n--- AUDITORIA: REVIEWS ---")
reviews = pd.read_csv("data/olist_order_reviews_dataset.csv")

print(f"Dimensões da tabela: {reviews.shape}")

reviews.info()

print(f"Soma de DPCLT de review_id: {reviews.duplicated("review_id").sum()}")

print(f"Soma de DPCLT de order_id: {reviews.duplicated("order_id").sum()}")

print("\n--- AUDITORIA: ITEMS ---")
items = pd.read_csv("data/olist_order_items_dataset.csv")

print(f"Dimensões da tabela: {items.shape}")

items.info()

print(f"Soma de DPCLT de order_id em items: {items.duplicated("order_id").sum()}")

print("\n--- AUDITORIA: PAYMENTS ---")
payments = pd.read_csv("data/olist_order_payments_dataset.csv")

print(f"Dimensões da tabela: {payments.shape}")

payments.info()

print(f"Soma de DPCLT de order_id em payments: {payments.duplicated("order_id").sum()}")