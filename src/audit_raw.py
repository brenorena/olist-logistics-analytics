from pathlib import Path

import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parent.parent
FOLDER_OLIST = ROOT_FOLDER / 'data'

DATASET_FILES = {
    'orders': 'olist_orders_dataset.csv',
    'reviews': 'olist_order_reviews_dataset.csv',
    'items': 'olist_order_items_dataset.csv',
    'payments': 'olist_order_payments_dataset.csv',
    'customers': 'olist_customers_dataset.csv',
    'sellers': 'olist_sellers_dataset.csv',
    'products': 'olist_products_dataset.csv',
    'translation': 'product_category_name_translation.csv',
}


def load_tables(data_folder, files_map):
    tables = {}
    for table_name, file_name in files_map.items():
        file_path = data_folder / file_name
        if not file_path.exists():
            raise FileNotFoundError(
                f'Arquivo não encontrado: {file_path}. '
                f'Coloque os CSVs na pasta de dados {data_folder} antes de executar.'
            )
        tables[table_name] = pd.read_csv(file_path)
    return tables


def audit_basic_table(df, table_name, keys_to_check):
    print(f'\n--- AUDITORIA: {table_name} ---')
    print(f'Dimensões da tabela: {df.shape}')
    nulls = df.isna().sum()
    table_nulls = nulls[nulls > 0]
    if table_nulls.empty:
        print('Valores nulos: Nenhum')
    else:
        print(f'Valores nulos: \n{table_nulls}')
    for col in keys_to_check:
        duplicates = df.duplicated(col).sum()
        print(f'Duplicatas da {col}: {duplicates}')


def audit_orders_chronology(order_table):
    orders = order_table.copy()
    print('\n--- AUDITORIA CRONOLÓGICA DE DATAS DOS PEDIDOS ---')
    print(f"Valores de: {orders['order_status'].value_counts()}")

    delivered_with_no_date = (
        (orders['order_status'] == 'delivered')
        & (orders['order_delivered_customer_date'].isna())
    ).sum()
    print(f'Pedidos delivered sem data de entrega: {delivered_with_no_date}')

    not_delivered_with_date = (
        (orders['order_status'] != 'delivered')
        & (orders['order_delivered_customer_date'].notna())
    ).sum()
    print(f'Pedidos not delivered com data de entrega: {not_delivered_with_date}')

    date_columns = [
        'order_purchase_timestamp',
        'order_approved_at',
        'order_delivered_carrier_date',
        'order_delivered_customer_date',
        'order_estimated_delivery_date',
    ]
    for col in date_columns:
        nas_before = orders[col].isna().sum()
        orders[col] = pd.to_datetime(orders[col], errors='coerce')
        nas_after = orders[col].isna().sum()
        if nas_before != nas_after:
            raise ValueError(f'Datas Corrompidas na coluna {col}')

    delivered_before_purchase = (
        orders['order_delivered_customer_date'] < orders['order_purchase_timestamp']
    ).sum()
    print(
        f'Registros com data de entrega anterior à compra: {delivered_before_purchase}'
    )

    delivered_before_posted = (
        orders['order_delivered_customer_date'] < orders['order_delivered_carrier_date']
    ).sum()
    print(
        f'Registros com data de entrega anterior à postagem: {delivered_before_posted}'
    )


def audit_recon_finance(df_orders, df_items, df_payments):
    print('\n--- AGREGAÇÃO, MERGE E RECONCILIAÇÃO FINANCEIRA ---')

    items_aggr = df_items.groupby('order_id', as_index=False)[
        ['price', 'freight_value']
    ].sum()
    payments_aggr = df_payments.groupby('order_id', as_index=False)[
        'payment_value'
    ].sum()

    recon_merge_items = pd.merge(
        df_orders, items_aggr, on='order_id', how='left', validate='1:1'
    )

    recon_merge_final = pd.merge(
        recon_merge_items, payments_aggr, on='order_id', how='left', validate='1:1'
    )

    unique_items = recon_merge_items['order_id'].nunique()
    unique_final = recon_merge_final['order_id'].nunique()

    print(f'Linhas da tabela recon_merge_items: {len(recon_merge_items)}')
    print(f'Pedidos únicos tabela recon_merge_items: {unique_items}')
    print(f'Linhas da tabela recon_merge_final: {len(recon_merge_final)}')
    print(f'Pedidos únicos tabela recon_merge_final: {unique_final}')

    if len(recon_merge_final) != len(df_orders):
        raise ValueError(
            'Erro: Divergência na contagem de pedidos em relação à base orders.'
        )

    price_nulls = recon_merge_final['price'].isna().sum()
    payment_nulls = recon_merge_final['payment_value'].isna().sum()
    print(f'Soma de nulos da coluna price: {price_nulls}')
    print(f'Soma de nulos da coluna payment_value: {payment_nulls}')

    recon_nas = recon_merge_final[
        [
            'price',
            'freight_value',
            'payment_value',
        ]
    ].fillna(0)

    total_items = recon_nas[['price', 'freight_value']].sum(axis=1)
    recon_merge_final['diff_abs'] = (
        total_items - recon_nas['payment_value']
    ).abs()

    recon_order_divergence = (recon_merge_final['diff_abs'] > 0.01).sum()
    print(f'Contagem de pedidos com divergência: {recon_order_divergence}')

    price_notna = recon_merge_final['price'].notna()
    payment_value_notna = recon_merge_final['payment_value'].notna()

    real_divergence = recon_merge_final[
        price_notna & payment_value_notna & (recon_merge_final['diff_abs'] > 0.01)
    ]
    print(f'Divergência real isolada: {len(real_divergence)}')

    price_isna = recon_merge_final['price'].isna()
    orphans_status = recon_merge_final[price_isna]['order_status'].value_counts()
    print(f'Órfãos filtrados: {orphans_status}')

    div_stats = real_divergence['diff_abs'].describe()
    div_status = real_divergence['order_status'].value_counts()
    print(f'Estatística das divergências: \n{div_stats}')
    print(f'Status dos pedidos com divergências: {div_status}')

    payment_value_isna = recon_merge_final['payment_value'].isna()
    order_with_no_payment = recon_merge_final[payment_value_isna]
    status_no_payment = order_with_no_payment['order_status']
    total_no_payment = order_with_no_payment[['price', 'freight_value']].sum(axis=1)
    print(f'Status do pedido sem pagamento: {status_no_payment}')
    print(f'Total do pedido sem pagamento: {total_no_payment}')

    orders_with_no_items = recon_merge_final[
        price_isna & (recon_merge_final['payment_value'] <= 0.01)
    ]

    no_items_status = orders_with_no_items['order_status']
    print(
        'Status dos pedidos sem itens onde o pagamento <= 0.01: \n'
        f'{no_items_status}'
    )


def audit_keys_and_numeric_domain(df_items, df_payments):
    print('\n--- AUDITORIA DE CHAVES COMPOSTAS E DOMÍNIO NUMÉRICO ---')

    duplicated_pks_items = (
        df_items
        .duplicated(['order_id', 'order_item_id'])
        .sum()
    )
    print(f'Duplicatas em order_id e order_item_id em items: {duplicated_pks_items}')

    duplicated_pks_payments = (
        df_payments
        .duplicated(['order_id', 'payment_sequential'])
        .sum()
    )
    print(f'Duplicatas em order_id e payment_sequential: {duplicated_pks_payments}')

    print(f"Registros de preço menor ou igual a zero: {(df_items['price'] <= 0).sum()}")
    print(f"Registros de frete menores que zero: {(df_items['freight_value'] < 0).sum()}")

    non_positive_payments = (
        (df_payments['payment_value'] <= 0)
        .sum()
    )
    print(f'Registros de valor pago menor ou igual a zero: {non_positive_payments}')

    zero_values_installments = (
        (df_payments['payment_installments'] == 0)
        .sum()
    )
    print(f'Registros de parcelamentos iguais a zero: {zero_values_installments}')


def audit_referential_integrity(
        df_orders, df_customers, df_items, df_sellers, df_products, df_translation):
    print('\n--- AUDITORIA DE INTEGRIDADE REFERENCIAL ---')

    orphans_customers = (~df_orders['customer_id'].isin(df_customers['customer_id'])).sum()
    print(f'Órfãos em customers: {orphans_customers}')

    orphans_sellers = (~df_items['seller_id'].isin(df_sellers['seller_id'])).sum()
    print(f'Órfãos em sellers: {orphans_sellers}')

    orphans_products = (~df_items['product_id'].isin(df_products['product_id'])).sum()
    print(f'Órfãos em products: {orphans_products}')

    valid_categories = df_products['product_category_name'].dropna()
    missing_mask = ~valid_categories.isin(df_translation['product_category_name'])
    print(
        f'Categorias não traduzidas: \n{valid_categories[missing_mask].value_counts()}'
    )
    untranslated_count = missing_mask.sum()
    print(f'Órfãos em translation com valores não nulos: {untranslated_count}')


def audit_repurchase_rate(df_customers):
    print('\n--- TAXA DE RECOMPRADORES ---')

    rebuyers = (df_customers['customer_unique_id'].value_counts() > 1).sum()
    percentage_rebuyers = rebuyers / df_customers['customer_unique_id'].nunique()
    print(f'Base absoluta de rebuyers: {rebuyers}')
    print(f'Taxa de compradores recorrentes: {percentage_rebuyers:.2%}')


def main():
    data = load_tables(FOLDER_OLIST, DATASET_FILES)
    orders = data['orders']
    reviews = data['reviews']
    items = data['items']
    payments = data['payments']
    customers = data['customers']
    sellers = data['sellers']
    products = data['products']
    translation = data['translation']

    audit_basic_table(orders, 'orders', ['order_id'])
    audit_basic_table(reviews, 'reviews', ['review_id', 'order_id'])
    audit_basic_table(items, 'items', ['order_id'])
    audit_basic_table(payments, 'payments', ['order_id'])
    audit_basic_table(customers, 'customers', ['customer_id', 'customer_unique_id'])
    audit_basic_table(sellers, 'sellers', ['seller_id'])
    audit_basic_table(products, 'products', ['product_id'])
    audit_basic_table(translation, 'translation', ['product_category_name'])
    audit_orders_chronology(orders)
    audit_recon_finance(orders, items, payments)
    audit_keys_and_numeric_domain(items, payments)
    audit_referential_integrity(
        orders, customers, items, sellers, products, translation
    )
    audit_repurchase_rate(customers)


if __name__ == '__main__':
    main()