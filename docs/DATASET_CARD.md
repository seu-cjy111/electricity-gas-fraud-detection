# Dataset card

- **Origin:** existing Zindi Fraud Detection in Electricity and Gas Consumption Challenge data.
- **Release scope:** labeled training customers only; exact1,636-column source-tree input of the selected v275 leaf-head branch.
- **Rows:**135,493, in original source input order. Identifiers are used only for alignment.
- **Labels:**127,927 normal;7,566 fraud. Labels are copied from `client_train.csv`, not inferred from model predictions.
- **Original test customers:**58,069. They contribute to the retained historical unlabeled construction recipe where specified, but are not included in these labeled workbooks.
- **Predictors:**260 engineered statistics and1,376 supervised hidden coordinates. See the coordinate-by-coordinate dictionary.
- **Missingness:**blank Excel cells mean missing values. Missingness is not converted to zero.
- **Numeric precision:**original matrix dtype is float32; decimal export preserves round-trip equality in float32.
- **Date interpretation:**valid ISO dates with day<=12 and day!=month have month and day exchanged in the retained experimental date view. Original raw CSVs are preserved. This is an experiment's interpretation, not a data-provider-certified correction.
- **Monthly allocation:**the MON and JOINT features use a uniform allocation over stated billing months. Overlapping statements are averaged within a meter-month before meters are summed. These are approximate monthly profiles, not measured monthly readings.
- **Cross-customer construction:**3 of the retained260 statistics originate in peer-feature blocks. Pooled peer consumption statistics use the supplied unlabeled train and original platform test populations and exclude self from comparisons. This transductive scope must be disclosed in new experiments.
- **Historical feature selection:**the feature list was selected during full historical model development. New post-hoc splits are not untouched holdouts for that feature-selection process.
- **Supervision limitation:**the frozen attention and TabM encoders were fitted with original training labels. Reuse these coordinates for reproduction, not new claims of independent classifier validation.
- **Physical units:**original reading and consumption units were not independently verified in this package. Units are described as platform reading units, platform consumption units, ratios, days or learned coordinates without inventing kWh/m³ equivalence.
- **Public score:**0.910101268 refers to the full selected275 ensemble; no new leaderboard submission is performed by this package.
- **Models:**weights are supplied separately. No new encoder or classifier is fitted during reconstruction.
- **Data rights:**redistribution authorization is reported by the author. The exact public reuse license must be provided by the author/data rights holder.

This release contains processed observations and learned representations of an existing dataset. It should not be described as a newly collected utility dataset or as proof that data cleaning alone yields the ensemble's public score.
