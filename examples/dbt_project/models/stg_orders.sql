select
    id,
    customer_id,
    amount,
    label,
    created_at
from {{ source('raw', 'orders') }}
