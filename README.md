# Impact of smartphone use on wellbeing biomarkers: an N=1 study

Bachelor's Thesis in Telecommunications Engineering, ICAI (Universidad Pontificia Comillas), 2026.
Author: Vicente Sánchez Gil. Supervisor: Gregorio López López. Co-supervisors: Mario Castro Ponce and Lucía Halty Barrutieta.

## What it does

A reproducible pipeline to measure how smartphone use affects wellbeing, using an Empatica EmbracePlus wearable and iOS Screen Time data from a single, intensively monitored subject.

1. Integrates wearable signals and phone use at hourly and daily resolution.
2. Builds a composite wellbeing index from thresholds on the signals.
3. Augments the data with a Moving Block Bootstrap and a Bayesian network.
4. Models the effect of phone use while controlling for confounders (mainly physical activity).

## Findings

In this subject, phone use showed no clear sign of the harmful effect often assumed. The only consistent physiological trace was a slight increase in electrodermal activity, which did not appear to change overall wellbeing or impair sleep. With one subject and few days, these results do not generalise.

## Code

The scripts are in `algoritmos/` (comments in Spanish). The data is not included because it contains personal health and phone usage records, so the scripts will not run as they are.
