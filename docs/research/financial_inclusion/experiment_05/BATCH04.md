# Batch 04 · Combined assessment

Version 05.1 adds GET /api/component02/experiment-05/form and POST
/api/component02/experiment-05/assess. Both are stateless research operations.
The browser uses the existing protected route. The API takes no case identifier,
officer header or demographic predictors. Use synthetic data only.

Example submission

```json
{
  "version":"05.1",
  "answers":{
    "con1":1,"internet_use":0,"con9":2,"con12":1,"account":0,"fin2":2,
    "merchantpay_dig":0,"pay_utilities":2,"receive_wages":4,
    "receive_transfers":4,"domestic_remittances":3,"con18":1,"con19":1,
    "saved":0,"fin24":1,"fin24a":1,"fin24b":1
  },
  "account_fin":0
}
```

The synthetic example returned C02-P02 and an estimated .6471 probability
of the survey help response. A reported fin11_2 of 1 or 2 supersedes this
estimate. Code 3 permits model assessment, 4 suppresses inference. Missing
or positive account_fin prevents prediction. The account_fin field is distinct
from the 17-question account item. Explicit contradictions and hidden answers
return 422. The original nonresponse metadata contract is accepted.

The profile object supplies fraction-based distances, margin, threshold, ordered
contributions, original response evidence, scores and gaps in points, and
actions prioritized by measured gaps. Close boundaries prompt review of the
alternative. The assistance object reports eligibility, sufficiency, direct
response, status, optional probability and signed SHAP or abstention reason.
Each section supplies voluntary actions. Profile evidence gives context for
support and never becomes an assistance predictor. Missing model files leave
the other path available. Missing predictors never create synthetic labels.

Without a personal phone, profile scoring is partial. The assistance pathway
still evaluates eligibility and can respond to a direct request for help.
Because of validation limitations it withholds statistical estimates for that
group. A missing phone-lock answer alone need not prevent a valid assistance
estimate. Eight Experiment 05 tests cover these cases, order and ties, response
precedence, artifact independence, routing, equivalence and split integrity.
