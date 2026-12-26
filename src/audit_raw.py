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

VALID_BR_STATES = frozenset(
    {
        'AC',
        'AL',
        'AP',
        'AM',
        'BA',
        'CE',
        'DF',
        'ES',
        'GO',
        'MA',
        'MT',
        'MS',
        'MG',
        'PA',
        'PB',
        'PR',
        'PE',
        'PI',
        'RJ',
        'RN',
        'RS',
        'RO',
        'RR',
        'SC',
        'SP',
        'SE',
        'TO',
    }
)
assert len(VALID_BR_STATES) == 27, 'O conjunto de UFs deve conter 27 siglas.'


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

    print(f'Valores de: {orders["order_status"].value_counts()}')

    delivered_with_no_date = (
        (orders['order_status'] == 'delivered')
        & (orders['order_delivered_customer_date'].isna())
    ).sum()
    print(f'Pedidos entregues sem data de entrega: {delivered_with_no_date}')

    not_delivered_with_date = (
        (orders['order_status'] != 'delivered')
        & (orders['order_delivered_customer_date'].notna())
    ).sum()
    print(f'Pedidos não entregues com data de entrega: {not_delivered_with_date}')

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
            raise ValueError(f'Datas corrompidas na coluna {col}')

    min_datetime = orders['order_purchase_timestamp'].min()
    print(f'Data mínima de tempo de compra: {min_datetime}')

    max_datetime = orders['order_purchase_timestamp'].max()
    print(f'Data máxima de tempo de compra: {max_datetime}')

    approved_before_purchase = (
        orders['order_approved_at'] < orders['order_purchase_timestamp']
    ).sum()
    print(
        'Registros de pedidos aprovados antes da '
        f'compra feita pelo cliente: {approved_before_purchase}'
    )

    posted_before_approved = (
        orders['order_delivered_carrier_date'] < orders['order_approved_at']
    ).sum()
    print(
        'Registros de pedidos postados pelo vendedor à transportadora '
        f'antes da compra ser aprovada: {posted_before_approved}'
    )

    estimated_date_before_purchase = (
        orders['order_estimated_delivery_date'] < orders['order_purchase_timestamp']
    ).sum()
    print(
        'Registros de data estimada antes da '
        f'compra feita pelo cliente: {estimated_date_before_purchase}'
    )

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

    total_items = recon_merge_final['price'] + recon_merge_final['freight_value']
    recon_merge_final['diff_abs'] = (
        total_items - recon_merge_final['payment_value']
    ).abs()

    real_divergence = recon_merge_final[recon_merge_final['diff_abs'] > 0.01]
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


def audit_keys_and_numeric_domain(df_items, df_payments):
    print('\n--- AUDITORIA DE CHAVES COMPOSTAS E DOMÍNIO NUMÉRICO ---')

    duplicated_pks_items = df_items.duplicated(['order_id', 'order_item_id']).sum()
    print(f'Duplicatas em order_id e order_item_id em items: {duplicated_pks_items}')

    duplicated_pks_payments = df_payments.duplicated(
        ['order_id', 'payment_sequential']
    ).sum()
    print(f'Duplicatas em order_id e payment_sequential: {duplicated_pks_payments}')

    print(f'Registros de preço menor ou igual a zero: {(df_items["price"] <= 0).sum()}')
    print(
        f'Registros de frete menores que zero: {(df_items["freight_value"] < 0).sum()}'
    )

    non_positive_payments = (df_payments['payment_value'] <= 0).sum()
    print(f'Registros de valor pago menor ou igual a zero: {non_positive_payments}')

    zero_values_installments = (df_payments['payment_installments'] == 0).sum()
    print(f'Registros de parcelamentos iguais a zero: {zero_values_installments}')


def audit_referential_integrity(
    df_orders, df_customers, df_items, df_sellers, df_products, df_translation
):
    print('\n--- AUDITORIA DE INTEGRIDADE REFERENCIAL ---')

    orphans_customers = (
        ~df_orders['customer_id'].isin(df_customers['customer_id'])
    ).sum()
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


def audit_reviews(df_reviews, df_orders):
    reviews = df_reviews.copy()
    print('\n--- AUDITORIA DE DOMÍNIO E INTEGRIDADE EM REVIEWS ---')

    valid_scores = [1, 2, 3, 4, 5]
    invalid_scores = (~reviews['review_score'].isin(valid_scores)).sum()
    print(f'Domínio numérico de avaliações dos pedidos: {invalid_scores}')

    orphans_orders = (~reviews['order_id'].isin(df_orders['order_id'])).sum()
    print(f'Órfãos em reviews: {orphans_orders}')

    delivered_orders = df_orders[df_orders['order_status'] == 'delivered']
    no_reviews_mask = ~delivered_orders['order_id'].isin(reviews['order_id'])
    total_delivered = len(delivered_orders)
    orders_with_no_reviews = no_reviews_mask.sum()
    pct_with_no_reviews = (orders_with_no_reviews / total_delivered) * 100

    print(f'Total de pedidos entregues: {len(delivered_orders)}')
    print(
        f'Pedidos entregues sem avaliações: {orders_with_no_reviews} '
        f'({pct_with_no_reviews:.2f}%)'
    )

    reviews_summary = reviews.groupby('order_id').agg(
        qtd_lines=('review_score', 'size'),
        qtd_unique_scores=('review_score', 'nunique'),
    )
    duplicates = reviews_summary[reviews_summary['qtd_lines'] > 1]
    divergent = duplicates[duplicates['qtd_unique_scores'] > 1]

    print(f'Pedidos com order_id duplicados em reviews: {len(duplicates)}')
    print(f'Duplicados com review_score divergentes: {len(divergent)}')

    orders_by_scores = reviews.groupby('review_id')['order_id'].nunique()
    multiple_orders_reviews = orders_by_scores[orders_by_scores > 1]

    print(f'review_id ligados a múltiplos pedidos: {len(multiple_orders_reviews)}')

    date_cols = ['review_creation_date', 'review_answer_timestamp']
    for col in date_cols:
        nulls_before = reviews[col].isna().sum()
        reviews[col] = pd.to_datetime(reviews[col], errors='coerce')
        parse_errors = reviews[col].isna().sum() - nulls_before
        if parse_errors > 0:
            raise ValueError(f'Datas corrompidas na coluna {col}')
        print(
            f'{col} -> min: {reviews[col].min()} | max: {reviews[col].max()} '
            f'| falhas parse: {parse_errors}'
        )

    answer_before_creation = (
        reviews['review_answer_timestamp'] < reviews['review_creation_date']
    ).sum()
    print(f'Respostas registradas antes da criação da review: {answer_before_creation}')


def audit_items_granularity(df_items, df_products):
    print('\n--- AUDITORIA DE DATAS E GRANULARIDADE DE ITEMS ---')
    items = df_items.copy()
    orders_multi_sellers = items.groupby('order_id')['seller_id'].nunique(dropna=False)
    orders_with_multiple_sellers = orders_multi_sellers[orders_multi_sellers > 1]
    print(f'Pedidos com múltiplos vendedores: {len(orders_with_multiple_sellers)}')

    merge_items_products = pd.merge(
        items, df_products, on='product_id', how='left', validate='m:1'
    )
    orders_with_multiple_categories = merge_items_products.groupby('order_id')[
        'product_category_name'
    ].nunique(dropna=False)
    multiples_categories = orders_with_multiple_categories[
        orders_with_multiple_categories > 1
    ]
    print(f'Pedidos multi-categoria distintos: {len(multiples_categories)}')

    date_col = 'shipping_limit_date'

    nulls_before = items[date_col].isna().sum()
    items[date_col] = pd.to_datetime(items[date_col], errors='coerce')
    parse_errors = items[date_col].isna().sum() - nulls_before
    if parse_errors > 0:
        raise ValueError(f'Datas Corrompidas na coluna{date_col}')
    print(
        f'{date_col} -> min: {items[date_col].min()} | max: {items[date_col].max()} '
        f'| falhas parse: {parse_errors}'
    )


def audit_domain_states(df_customers, df_sellers):
    print('\n--- AUDITORIA DE DOMÍNIOS EM UFS ---')

    invalid_customers_states = (
        ~df_customers['customer_state'].isin(VALID_BR_STATES)
    ).sum()
    print(f'Domínio categórico de UFs em customer_state: {invalid_customers_states}')
    invalid_sellers_states = (~df_sellers['seller_state'].isin(VALID_BR_STATES)).sum()
    print(f'Domínio categórico de UFs em seller_state: {invalid_sellers_states}')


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

    audit_basic_table(orders, 'orders', ['order_id', 'customer_id'])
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
    audit_reviews(reviews, orders)
    audit_items_granularity(items, products)
    audit_domain_states(customers, sellers)


if __name__ == '__main__':
    main()
