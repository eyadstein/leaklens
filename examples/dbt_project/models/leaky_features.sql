select
    id,
    customer_id,
    label * 2 as label_score
from {{ ref('stg_orders') }}
