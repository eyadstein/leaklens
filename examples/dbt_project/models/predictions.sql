select
    id,
    customer_id,
    label_score
from {{ ref('leaky_features') }}
