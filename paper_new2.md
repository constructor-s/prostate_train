---
title: "Automated Prostate MRI Volumetry for Quality Assurance of Ellipsoid Measurements: Implications for PSA Density and Biopsy Recommendations"
bibliography: paper_new.bib
csl: elsevier-vancouver.csl
link-citations: true
---

<!--
Reproduction from repository root with .venv/bin/python, in order
1. notebooks/paper_new2_public_cohorts.py rebuilds eligibility and inventories configs/paper_new2_public_folds.json and configs/paper_new2_missing_folds.json.
2. Original missing-only run (skip if complete)
.venv/bin/python bundles/Dataset274_raw_3d_fullres_5fold/scripts/infer.py --input configs/paper_new2_missing_folds.json --split testing --data_root data/raw --output_folder results/paper_new2/inference/Dataset274_raw_3d_fullres_5fold --tile_step_size 0.8 --no-use_mirroring --device cuda --no-overwrite
3. notebooks/paper_new2_public_measurements.py validates native masks and computes paired volume differences.
4. notebooks/paper_new_results.py --paper-new2 prepares Toronto volumes only. Never omit this option for this manuscript.
5. notebooks/paper_new2_overlap_flow.py links Toronto, estimates pooled relative limits in screening_limits.json, combines case_audit.csv, computes validation statistics, Tables 1, 2 and 5 and Figures 1–4.
6. notebooks/paper_new2_clinical_results.py produces Tables 3–4, A1–A3, B1–B2, paired tests, recommendations and coverage analyses.
7. notebooks/paper_new2_psad_agreement.py and notebooks/paper_new2_localization.py generate Figures A1 and B1.
8. notebooks/paper_new2_validation.py checks results against results/paper_new2_baseline/paper_new2 and verifies held-out metrics.
Model bundles/Dataset274_raw_3d_fullres_5fold, training configs/pooled2_folds.json.
Archived masks results/20261105_tile0.8_nomirroring/Dataset274_raw_3d_fullres_5fold/{prostatex_original_train_mapped,picai_test_clinical}, data_internal/hlab20260928/seg_out_Dataset274_raw_3d_fullres_5fold.
Active outputs results/paper_new2/ including public_prediction_inventory.csv, inference/, whole_gland_per_case.csv, coverage_summary.csv and recommendations.csv.
Historical configs/rumcnotprostatexnoclinical_folds.json and configs/picai_test_clinical_folds.json are for audit only. Do not use frozen results/paper_new_results/ for this cohort.
Pandoc uses paper_new.bib and elsevier-vancouver.csl from YAML.
9. notebooks/paper_new2_render.py renders HTML and Word and formats tables and captions. Base Word command
pandoc paper_new2.md --citeproc --reference-doc=results/paper_new2/letter_reference.docx -o results/paper_new2/paper_new2.docx
-->

# Abstract

**Purpose.** To assess whether automated prostate MRI volumetry can identify ellipsoid measurements that warrant review and how discrepancies affect simulated biopsy recommendations.

**Materials and methods.** We pooled 190 ProstateX and 383 Toronto JDMI examinations to estimate 95% limits of agreement for the relative difference between ellipsoid and automated volumes. We applied these limits across four cohorts and compared flagged measurements with manual planimetry where available. For PI-RADS 3 examinations, we simulated biopsy recommendations at a prostate-specific antigen density (PSAD) threshold of 0.15 ng/mL^2^.

**Results.** The pooled limits (−29.38% to +37.16%) flagged 307 of 4,796 examinations (6.4%). Automated volume was closer to manual planimetry in 34 of 37 flagged examinations with a reference. Among 36 with available PSA, automated substitution corrected 17 PSAD category assignments and introduced two errors. Among 864 patients with PI-RADS 3 and available PSA, selective substitution added four simulated biopsy recommendations and removed five.

**Conclusion.** Automated volumetry improved accuracy overall. Large discrepancies may warrant review, but whether review improves biopsy selection remains uncertain.

# Introduction

Reliable prostate volume estimation is important for interpreting prostate-specific antigen density (PSAD), calculated by dividing serum prostate-specific antigen (PSA) concentration by whole-gland volume. The Prostate Imaging Reporting and Data System (PI-RADS) version 2.1 recommends reporting prostate volume using segmentation or an ellipsoid approximation derived from three linear dimensions [@turkbey2019pirads]. PSAD complements MRI findings in risk assessment, particularly when findings are negative or equivocal, and has been incorporated into risk-adapted biopsy strategies [@schoots2021risk]. For a given PSA concentration, underestimating prostate volume raises PSAD, whereas overestimating volume lowers it. Even a small measurement error may alter a biopsy recommendation when PSAD is close to a decision threshold.

Although ellipsoid volumetry is reproducible overall, differences between readers can alter PSAD classification in individual patients. In a study of 40 patients assessed by seven radiologists, ellipsoid volume measurements showed excellent interreader reproducibility (intraclass correlation coefficient 0.988). Yet readers disagreed on classification at a PSAD threshold of 0.15 ng/mL^2^ in 7/40 patients (17.5%) using the traditional ellipsoid formula, compared with 2/40 (5%) using manual planimetry [@hamzaoui2022volume]. In a Swedish national quality assurance survey of ten cases involving 43 radiologists from 17 departments, agreement with expert consensus on PSAD threshold classification was generally high. For two small prostates measuring 24 and 25 mL, agreement fell to 78% and 89%, respectively. In another case, readers estimated volumes ranging from 40 to 107 mL for a gland with an expert consensus volume of 52 mL [@wallstrom2025quality].

Errors can also arise when readers transfer dimensions and calculated volumes between image viewers, calculators and reporting systems. In a review of 253 ultrasound and dual-energy X-ray absorptiometry reports, Bauer et al. found that 6–28% of reports, depending on report type, contained a transcribed value that differed by at least 10% from the source measurement [@bauer2018transcription]. In a separate study of dual-energy X-ray absorptiometry reporting, 15 of 100 finalized reports contained numerical transcription errors despite attending review [@wachsmann2018integration]. The frequency of such errors in prostate MRI reporting remains uncertain. An independent volume estimate derived directly from the images could help readers identify discrepancies introduced during either measurement or reporting.

Automated segmentation provides a reproducible, voxel-based estimate of prostate volume without assuming an ellipsoid gland shape. Publicly available MRI datasets with manual contours support the development and evaluation of segmentation methods across different acquisition conditions [@litjens2014promise12; @adams2022prostate158; @fedorov2018testretest]. The open-source nnU-Net framework further facilitates reproducible development by configuring preprocessing, network architecture, training and postprocessing for a given segmentation task [@isensee2021nnunet]. In a reassessment of biomedical segmentation methods, Isensee et al. showed that well-configured U-Net models, including residual-encoder variants, remained competitive with more complex architectures [@isensee2024revisited].

Previous studies have examined how gains in volumetric accuracy translate into changes in the diagnostic performance of PSAD. In 80 external validation patients, AutoProstate, which uses a two-dimensional nnU-Net ensemble for zonal segmentation, reduced mean absolute percentage volume error from 13% with radiologist ellipsoid estimates to 9% [@mehta2021autoprostate]. In 489 patients with PSA concentrations of 4–10 ng/mL, Han et al. reported smaller bias and narrower 95% limits of agreement with manual planimetry for automated volumetry (+1.4 mL, −9.9 to +12.6 mL) than for ellipsoid estimation (+4.4 mL, −15.2 to +24.0 mL). Automated PSAD also improved discrimination of clinically significant cancer, with an area under the receiver operating characteristic curve (AUC) of 0.754 versus 0.719 (*P* = 0.02). Among 113 patients with PI-RADS 3 findings, the authors used different PSAD thresholds for automated and ellipsoid volumes (0.168 and 0.159 ng/mL^2^, respectively). Automated PSAD identified 14 of 21 clinically significant cancers compared with 12 of 21 for ellipsoid PSAD, at the cost of six additional biopsy recommendations, four in patients without clinically significant cancer [@han2026volumetry].

Other studies found smaller differences in diagnostic performance. In 397 patients, Colvin et al. found that semiautomated segmentation with manual correction yielded smaller mean volumes and higher interreader reproducibility than ellipsoid measurements. PSAD discrimination was similar for Gleason ≥3+4 cancer (AUC 0.64 versus 0.63, *P* = 0.45), although it improved for Gleason ≥4+4 disease (AUC 0.63 versus 0.61, *P* = 0.02) [@colvin2021measurement]. In 171 patients, Bayraktaroğlu et al. reported comparable discrimination using commercial automated volumetry and three readers’ ellipsoid measurements (AUC 0.788 versus 0.755–0.781). At a PSAD threshold of 0.15 ng/mL^2^, automated and mean-reader ellipsoid measurements yielded similar sensitivity (70.9% versus 68.6%) and specificity (68.2% versus 69.4%). Both methods classified all 17 patients with PI-RADS 3 findings identically, placing five above the threshold, including one of three patients with clinically significant cancer [@bayraktaroglu2026validation].

These studies leave an important question for the reporting radiologist. When automated and ellipsoid volumes disagree substantially, which measurement is more likely to yield the same PSAD category as manual planimetry? A second measurement could help guide review of individual examinations even if replacing ellipsoid measurements across an entire cohort has little effect on cancer discrimination.

We trained a single nnU-Net using publicly available prostate MRI examinations with manual contours. We first compared automated and clinical ellipsoid volumes with manual planimetry in ProstateX and Toronto JDMI. Among examinations with substantial disagreement, we assessed which volume was closer to manual planimetry and whether the choice of measurement changed PSAD classification. We then applied the same screening rule in two larger cohorts to estimate how often discrepancies would prompt review. For patients with PI-RADS 3 findings, we held the PSAD threshold constant to isolate the effect of volume measurement on simulated biopsy recommendations and examined recorded cancer outcomes when available.

# Materials and methods

## Study design and populations

For the main analysis of this retrospective study, we divided patients from three centers (RUMC, ZGT and JDMI) into four mutually exclusive cohorts, with one examination per patient. Two cohorts had manual reference volumes. ProstateX comprised examinations from Radboud University Medical Center (RUMC) with manual whole-gland masks and linked PI-CAI clinical information. JDMI comprised patients from the Joint Department of Medical Imaging (JDMI) in Toronto with manual reader measurements. We used the whole-gland mask volume in ProstateX and the median of available reader planimetry volumes in JDMI. We refer to both as manual planimetry.

To assess how often volume discrepancies occurred and how they affected PSAD classification and simulated biopsy recommendations in a larger population, we included two extended cohorts comprising 4,223 additional patients without manual planimetry. The public multicenter PI-CAI dataset includes examinations from ProstateX [@saha2024picai]. Of 470 eligible RUMC patients in PI-CAI, we excluded 147 already included in our ProstateX cohort. Throughout the main analysis, PI-CAI denotes the remaining 323 RUMC patients and 172 ZGT patients (495 in total). We analyzed the 318 PCNN patients separately because this center contributed wide-field acquisitions absent from model training (Appendix B). JDMI Extended comprised the 3,728 eligible Toronto patients without manual planimetry.

PI-CAI included patients undergoing MRI for suspected prostate cancer and excluded those with prior prostate treatment or known grade group ≥2 disease, as well as examinations with incomplete reports or inadequate image quality. Saha et al. describe the full eligibility criteria [@saha2024picai]. Of 204 indexed ProstateX examinations, 11 lacked a mapping to PI-CAI, one had ambiguous linkage and two lacked a clinical volume. We included the remaining 190. For the extended PI-CAI and supplementary PCNN cohorts, we required positive clinical volume and PSA, a valid PI-RADS score, biopsy type, patient-level grade group and lesion-level grade group or Gleason score. Among 1,500 examinations in 1,476 patients, we selected each patient's earliest complete visit, breaking date ties by source record order, then removed patients already represented in ProstateX.

At JDMI, we systematically exported prostate MRI examinations performed from 2012 through 2023. After excluding examinations involving endorectal coils, prior treatment or failed acquisitions, the export contained 4,116 examinations. We excluded five more for incomplete contours or markedly altered gland anatomy, leaving 4,111 examinations. This retrospective study was approved by UHN REB and adheres to the Declaration of Helsinki.

## Prostate volume measurement and validation

We trained a three-dimensional full-resolution residual-encoder nnU-Net (ResEncM) to segment the whole prostate on axial T2-weighted MRI [@isensee2021nnunet; @isensee2024revisited]. The training set comprised 239 publicly available examinations with manual contours. Three single-center datasets contributed 119 examinations from Prostate158 (Charité – Universitätsmedizin Berlin) [@adams2022prostate158], 27 from Prostate Diagnosis (Boston Medical Center) [@bloch2015diagnosis] and 26 from QIN Prostate Repeatability (Brigham and Women’s Hospital) [@fedorov2018testretest]. The remaining 67 came from PROMISE12 (Haukeland University Hospital, Beth Israel Deaconess Medical Center, University College London and RUMC) [@litjens2014promise12]. To reduce the risk of overlap with the ProstateX evaluation cohort, we excluded 25 of the 100 PROMISE12 examinations before splitting the data because they likely originated at RUMC.^[We classified examinations as likely originating from RUMC if they had through-plane spacing ≥3.6 mm, dimensions other than 320 × 320 × 24 and an origin other than (0, 0, 0).] We held out 35 examinations across the four datasets for internal quality control (22 external-coil and 13 endorectal-coil examinations). We used no ProstateX, PI-CAI or JDMI examinations for training so all training data were independent of the study cohorts.

To facilitate replication, training followed the default five-fold ResEncM configuration in nnU-Net v2.7.0, except each fold was trained for 100 epochs instead of 1,000; validation scores stabilized before 100 epochs in all five folds. Default preprocessing included intensity standardization and resampling to a voxel spacing of approximately 3.00 × 0.402 × 0.402 mm. To preserve the anatomical coverage of each acquisition, no fixed center cropping or prostate localization was performed before inference.

At inference, nnU-Net’s default ensemble combined predictions from all five folds. Sliding-window inference used Gaussian weighting and a tile step of 0.8, with mirroring disabled. Only the largest connected component of each whole-gland mask was retained. Prostate volume (mL) was calculated by multiplying the number of voxels in the final mask by the voxel volume (mm^3^) and dividing by 1,000. Clinical ellipsoid volumes were obtained from the accompanying clinical data for the public datasets and from radiology reports for JDMI.

Before application of the disagreement screen in the next section, automated and clinical ellipsoid volumes were compared with manual planimetry in all patients with reference measurements (ProstateX and JDMI) to validate the model. For each method, error was defined as the measured volume minus the manual planimetry volume. Root mean squared error (RMSE), mean absolute error (MAE) and bias (mean signed error) were expressed in milliliters. Bland–Altman 95% limits of agreement were calculated as the mean signed error ± 1.96 times the sample standard deviation of the errors. Whole-gland overlap between automated and manual masks was assessed using the Dice similarity coefficient (DSC). DSC was calculated for each examination and averaged across examinations.

## Volume disagreement screening, PSAD and simulated biopsy recommendations

We calculated the difference between clinical ellipsoid and automated volumes (ellipsoid minus automated) as a percentage of their mean. Because PSAD equals PSA divided by volume, the same calculation for the two PSAD values at a fixed positive PSA gives an identical percentage with the opposite sign. We therefore used relative disagreement alone to select examinations for review.

We pooled all 190 ProstateX and 383 JDMI examinations before restricting the analysis to patients with available PSA. Each examination contributed equally. We calculated the 95% limits of agreement as the mean relative difference ± 1.96 sample standard deviations and rounded the limits to two decimal places. We flagged examinations below the lower limit or above the upper limit in every cohort. Manual planimetry did not enter the calculation.

PSAD comparisons and simulated biopsy recommendations were restricted to patients with available PSA measurements. For each patient, the same serum PSA concentration (ng/mL) was divided by each available prostate volume (mL). The four PSAD categories were <0.10, 0.10–<0.15, 0.15–<0.20 and ≥0.20 ng/mL^2^.

For patients with PI-RADS 3 findings, a PSAD ≥0.15 ng/mL^2^ triggered a simulated biopsy recommendation. When available, the recommendation based on manual planimetry served as the benchmark for assessing the effect of volume measurement error. We simulated selective substitution by using automated volume in flagged examinations and ellipsoid volume elsewhere. We defined clinically significant cancer as grade group ≥2 in the public cohorts and used the recorded cancer indicator in Toronto.

## Statistical analysis

Before screening, the two methods were compared separately in ProstateX and JDMI against manual planimetry. For each between-method difference, 95% confidence intervals (CIs) and two-sided P values were estimated using 10,000 paired bootstrap resamples within each cohort.

Exact binomial tests assessed whether either volume method was more frequently closer to manual planimetry, excluding ties. Proportions were reported with exact binomial 95% CIs. Exact McNemar tests compared paired PSAD category agreement with manual planimetry. Changes in simulated biopsy recommendations were summarized descriptively. Appendix A reports full-cohort comparisons and the proportion of changes captured by screening.

# Results

## Study population and agreement with manual planimetry

The main analysis included 4,796 patients, 573 with manual planimetry and 4,223 without it. Cohort characteristics are shown in Table 1.

**Table 1. Patient and MRI characteristics before screening.** Values are median (25th–75th percentiles) or n (%). Percentages use the full cohort except for clinically significant cancer, reported among patients with known outcomes. PI-RADS refers to the highest score recorded on each examination.

| Characteristic | ProstateX | JDMI | PI-CAI | JDMI Extended | Trilium |
| --- | ---: | ---: | ---: | ---: | ---: |
| Patients, n | 190 | 383 | 495 | 3,728 | — |
| Age, years | 64 (59–68) | — | 67 (62–72) | — | — |
| PSA, ng/mL | 11.0 (8.0–17.2) | 7.2 (5.2–10.2) | 8.4 (5.8–14.0) | 7.1 (5.1–10.1) | — |
| Clinical ellipsoid volume, mL | 61.5 (43.2–83.8) | 46.0 (33.3–68.0) | 50.7 (37.0–70.0) | 57.0 (39.0–83.0) | — |
| Automated volume, mL | 54.7 (39.2–76.2) | 44.0 (32.7–63.1) | 45.8 (35.2–65.2) | 53.7 (38.6–80.0) | — |
| Manual planimetry, mL | 57.3 (41.0–83.2) | 47.5 (34.7–66.6) | NA | NA | NA |
| Ellipsoid PSAD, ng/mL^2^ | 0.19 (0.12–0.28) | 0.15 (0.10–0.24) | 0.18 (0.11–0.28) | 0.12 (0.08–0.19) | — |
| PI-RADS 1–2 | 43 (22.6%) | 4 (1.0%) | 42 (8.5%) | 1,469 (39.4%) | — |
| PI-RADS 3 | 26 (13.7%) | 62 (16.2%) | 74 (14.9%) | 704 (18.9%) | — |
| PI-RADS 4–5 | 121 (63.7%) | 317 (82.8%) | 379 (76.6%) | 1,549 (41.6%) | — |
| PI-RADS unclassified | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 6 (0.2%) | — |
| Outcome known | 190 (100.0%) | 132 (34.5%) | 495 (100.0%) | 962 (25.8%) | — |
| Clinically significant cancer | 66/190 (34.7%) | 57/132 (43.2%) | 231/495 (46.7%) | 390/962 (40.5%) | — |

PSA and PSAD were unavailable for one ProstateX patient and four JDMI Extended patients. Age was unavailable in the Toronto exports. Six JDMI Extended records had PI-RADS coded as 0 and were classified as unscored. NA indicates that manual planimetry was unavailable for this analysis. Dashes indicate other unavailable data. Trilium is pending and contributes no patients to the analysis.

Across the 35 held-out internal test examinations, mean whole-gland DSC was 0.907, volume RMSE was 3.76 mL and MAE was 3.06 mL.


With manual planimetry as the reference, the 95% limits of agreement were significantly wider for ellipsoid measurements than for automated volumetry in both cohorts (Table 2, Figure 1). The difference in width was 25.07 mL (95% CI, 18.65–31.92) in ProstateX and 13.68 mL (95% CI, 8.75–18.39) in JDMI (both *P* < .001). Automated volumetry also reduced RMSE and MAE in both cohorts (all four *P* < .001). Automated volumetry underestimated volume relative to manual planimetry in both ProstateX (−3.65 mL) and JDMI (−3.46 mL). Ellipsoid measurements overestimated volume in ProstateX (+2.62 mL) and underestimated it in JDMI (−1.55 mL). Mean whole-gland DSC was 0.906 in ProstateX and 0.902 in JDMI.

**Table 2. Whole-gland segmentation accuracy and volume agreement with manual planimetry before screening.** Mean DSC is dimensionless and applies only to automated segmentation. Volume errors and limits of agreement are in mL. Bias is measured volume minus manual planimetry.

| Cohort | Method | Mean DSC | RMSE | MAE | Bias | 95% limits of agreement |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ProstateX | Ellipsoid | — | 14.00 | 10.40 | +2.62 | −24.40 to +29.64 |
| ProstateX | Automated | 0.906 | 8.23 | 5.97 | −3.65 | −18.14 to +10.83 |
| JDMI | Ellipsoid | — | 9.42 | 7.18 | −1.55 | −19.78 to +16.68 |
| JDMI | Automated | 0.902 | 6.76 | 4.87 | −3.46 | −14.85 to +7.93 |

![](results/paper_new2/figure_1.png)

**Figure 1. Agreement of manual ellipsoid and automated segmentation volumes with manual planimetry.** Each point represents one examination. The horizontal axis shows the reference volume from manual planimetry on a logarithmic scale. Positive differences indicate overestimation. Solid lines show mean bias and dashed lines show the 95% limits of agreement with manual planimetry. Open circles identify the same examinations in both panels of each row (eight in ProstateX and 29 in JDMI). Selection depended only on disagreement between the clinician and the model, independently of the manual reference and the limits shown here.

## Identification of substantial volume disagreement

The mean relative difference was +8.39% in ProstateX and +1.66% in JDMI. The pooled mean was +3.89%, with 95% limits of agreement of −29.38% to +37.16%.

Across all 4,796 examinations, differences in milliliters varied more widely in larger glands, whereas percentage differences tended to vary more in smaller glands (Figure 2). The pooled relative limits flagged 307 examinations (6.4%).

![](results/paper_new2/figure_2.png){width=5.8in}

**Figure 2. Ellipsoid minus automated prostate volume by cohort.** The horizontal axis shows the mean of the two volumes on a logarithmic scale. Differences are expressed in milliliters (left) and as a percentage of the mean volume (right). Dashed lines in the right panels show the pooled relative limits of agreement. Open circles in both panels identify examinations outside these limits.

The screen flagged 37/573 examinations with manual planimetry (6.5%), including 8/190 in ProstateX (4.2%) and 29/383 in JDMI (7.6%) (Figure 3). The median absolute difference was 14.0 mL (IQR, 10.4–19.6 mL). Automated volume was larger in 23 cases and smaller in 14.

![](results/paper_new2/figure_3.png)

**Figure 3. Selection of patients for the disagreement analysis.** Arrows trace each cohort through screening and the PSAD analysis. The final two rows show recorded clinically significant prostate cancer (csPCa) status. A positive outcome required grade group ≥2 in PI-CAI. Toronto outcomes reflect the recorded cancer indicator, pending confirmation of biopsy ascertainment.

## Volume accuracy, PSAD and biopsy recommendations in the manual-reference cohorts

Automated volume was closer to manual planimetry in 7/8 flagged ProstateX examinations and 27/29 flagged JDMI examinations (Table 3). Across both cohorts, automated volume was closer in 34/37 examinations (91.9%, 95% CI 78.1–98.3%, *P* < .001). Ellipsoid volume was closer in the remaining three (Figure 4).

![](results/paper_new2/figure_4.png)

**Figure 4. Volume errors and PSAD categories in 37 flagged examinations.** Each row represents one patient. Manual planimetry served as the reference. Signed error is estimated minus reference volume. Negative changes in absolute error favor automated segmentation. Bold values indicate increased absolute error or a PSAD category differing from the reference. In the PSAD ≥0.15 ng/mL^2^ column, a single response indicates agreement and an arrow shows a change from ellipsoid to automated PSAD. A dagger marks PI-RADS 3 findings. Recorded clinically significant prostate cancer (csPCa) was defined by grade group ≥2 in ProstateX and the recorded cancer indicator in JDMI. NA indicates unavailable data.

**Table 3. Paired measurements in flagged examinations with manual planimetry.** Error columns give ellipsoid followed by automated values in mL. Category agreement uses patients with PSA available.

| Cohort | Flagged | Automated volume closer | MAE | RMSE | PSAD agreement, ellipsoid | PSAD agreement, automated |
|---|---:|---:|---:|---:|---:|---:|
| ProstateX | 8/190 | 7/8 | 21.94 → 6.98 | 25.84 → 9.33 | 4/7 | 6/7 |
| JDMI | 29/383 | 27/29 | 15.08 → 4.93 | 17.13 → 10.26 | 11/29 | 24/29 |

Among 36 flagged patients with PSA, agreement with the manual PSAD category increased from 15/36 (41.7%) with ellipsoid volume to 30/36 (83.3%, 95% CI 67.2–93.6%) with automated volume. Seventeen classifications moved into agreement and two moved out of agreement (exact McNemar *P* < .001). Two others changed category but remained discordant. None of the seven flagged patients with PI-RADS 3 crossed the biopsy threshold.

## PSAD reclassification and simulated biopsy recommendations in the extended cohorts

We applied the same screening rule to two cohorts without manual planimetry, the multicenter PI-CAI cohort and JDMI Extended. Neither included patients from the preceding analysis.

The screen flagged 43/495 PI-CAI examinations (8.7%) and 227/3,728 JDMI Extended examinations (6.1%). Among flagged examinations, the median absolute difference was 21.4 mL (IQR, 12.8–28.3 mL) in PI-CAI and 18.1 mL (IQR, 11.7–27.4 mL) in JDMI Extended. Automated volume was larger in 15/43 and 158/227 examinations, respectively.

Substituting automated volume changed PSAD category in 20/43 flagged PI-CAI examinations (46.5%) and 128/227 flagged JDMI Extended examinations (56.4%) (Table 4).

Among flagged patients with PI-RADS 3, substitution added one simulated biopsy recommendation in PI-CAI. In JDMI Extended, it added three and removed five (Table 5). Two patients with added recommendations had positive recorded outcomes. Among those with removed recommendations, one had a positive outcome and one a negative outcome. The other five outcomes were unknown.

Across the four main cohorts, 864 of 866 patients with PI-RADS 3 had available PSA. Substituting automated volumes only in the 53 flagged patients reduced simulated recommendations from 294 to 293. Among the 273 patients with recorded outcomes, sensitivity increased from 23/38 (60.5%) to 24/38 (63.2%) and specificity from 142/235 (60.4%) to 143/235 (60.9%).

**Table 4. Disagreement and PSAD reclassification among flagged patients.** Arrows denote changes from ellipsoid to automated PSAD. Threshold crossings include all PI-RADS scores.

| Cohort | Flagged, n/N (%) | PSAD evaluable | Lower category | Same category | Higher category | ↓ across 0.15 | ↑ across 0.15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ProstateX | 8/190 (4.2) | 7 | 0 | 3 | 4 | 0 | 2 |
| JDMI | 29/383 (7.6) | 29 | 14 | 11 | 4 | 0 | 4 |
| PI-CAI | 43/495 (8.7) | 43 | 5 | 23 | 15 | 2 | 8 |
| JDMI Extended | 227/3,728 (6.1) | 227 | 86 | 99 | 42 | 33 | 19 |

**Table 5. Changes in simulated biopsy recommendations among flagged patients with PI-RADS 3.** Each row represents one patient. Arrows show the change from ellipsoid to automated volumetry. PSA is in ng/mL, volume in mL and PSAD in ng/mL^2^. A biopsy recommendation was added when PSAD rose to ≥0.15 ng/mL^2^ and removed when it fell below that threshold.

| Cohort | PSA | Volume | PSAD | Change | Recorded csPCa |
|-------------|-------:|-----------------:|-------------------:|-----------|---------------|
| PI-CAI | 7.70 | 73.0 → 44.1 | 0.105 → 0.175 | Added | Positive (GG2) |
| JDMI Extended | 5.50 | 47.0 → 29.8 | 0.117 → 0.184 | Added | Positive |
| JDMI Extended | 5.80 | 65.0 → 38.0 | 0.089 → 0.153 | Added | Unknown |
| JDMI Extended | 10.40 | 89.0 → 59.3 | 0.117 → 0.175 | Added | Unknown |
| JDMI Extended | 14.00 | 62.0 → 100.9 | 0.226 → 0.139 | Removed | Negative |
| JDMI Extended | 5.90 | 29.6 → 44.9 | 0.199 → 0.132 | Removed | Positive |
| JDMI Extended | 9.00 | 57.0 → 83.2 | 0.158 → 0.108 | Removed | Unknown |
| JDMI Extended | 10.50 | 54.0 → 81.0 | 0.194 → 0.130 | Removed | Unknown |
| JDMI Extended | 5.20 | 25.0 → 35.7 | 0.208 → 0.146 | Removed | Unknown |

# Discussion

Using the open-source nnU-Net framework and training data drawn exclusively from four public MRI datasets, we replicated previous findings that automated prostate volume estimates agree more closely with manual planimetry than radiologists’ ellipsoid estimates [@mehta2021autoprostate; @han2026volumetry]. Across all ProstateX examinations, automated volumetry yielded lower RMSE (8.23 vs 14.00 mL) and MAE (5.97 vs 10.40 mL). We observed similar reductions in JDMI (RMSE, 6.76 vs 9.42 mL; MAE, 4.87 vs 7.18 mL).

Automated volume was closer to manual planimetry in 34 of 37 flagged examinations. Substitution corrected 17 PSAD classifications but introduced two errors. A discrepancy should prompt review of the three dimensions, the ellipsoid calculation and the segmentation overlay before changing the report.

Selective substitution changed nine simulated biopsy recommendations among 864 patients with PI-RADS 3 and available PSA (1.0%). None of these nine had manual planimetry. One patient with a positive recorded cancer indicator fell below the threshold after substitution. Universal substitution changed 66 recommendations, most in unflagged patients (Appendix A). Even small volume differences can matter when PSAD is close to a decision threshold.

A given difference in milliliters has a larger proportional effect on PSAD in a small gland than in a large gland. Relative limits reflect this relationship. Narrower limits would send more examinations for manual review, whereas wider limits would reduce the workload.

Pooling ProstateX and JDMI gave a common benchmark across two settings. JDMI contributed two thirds of the calibration examinations, and mean relative disagreement differed between sites. Both cohorts also contributed to the assessment against manual planimetry. Review rates may vary with case mix and acquisition technique.

Whether replacing routine ellipsoid measurements with automated volumes improves biopsy selection remains uncertain. Previously, Han et al. found that automated PSAD improved discrimination of csPCa [@han2026volumetry], whereas Colvin et al. observed an improvement only for higher-grade disease [@colvin2021measurement]. Bayraktaroğlu et al. found similar discrimination with either volume method [@bayraktaroglu2026validation].

Evaluating automation solely by its effect on biopsy recommendations may overlook its value for individual reports. An error in reported volume or PSAD can be worth correcting even when it does not change the immediate biopsy decision.

To facilitate replication, we trained an open-source nnU-Net [@isensee2021nnunet; @isensee2024revisited] using only axial T2-weighted images and manual contours from four public datasets with manual segmentation. Without site-specific fine-tuning, the model achieved a mean whole-gland DSC above 0.90 in both reference cohorts, although we observed localization errors on wide-field MRI at PCNN (Appendix B). This failure mode underscores the need to verify the location of the contour visually.

We selected the screening rule retrospectively after examining review rates. Independent validation is needed. Details of the original case selection for ProstateX and PI-CAI were unavailable to assess potential selection bias. Only 273 of 864 patients with PI-RADS 3 and available PSA had recorded outcomes, including four of the nine whose simulated recommendations changed. These data cannot establish whether selective substitution improves biopsy selection.

# Conclusion

We trained a prostate segmentation model on public MRI datasets and evaluated it in two manual-reference cohorts without site-specific fine-tuning. At both sites, automated volume estimates agreed significantly more closely with manual planimetry than radiologists' ellipsoid estimates. Screening for large discrepancies between the two estimates flagged 6.4% of examinations for review. Although the effect on biopsy selection remains uncertain, this targeted second check could help radiologists identify and correct errors in prostate volume and PSAD before finalizing the MRI report.

# References

::: {#refs}
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Appendix A. PSAD and simulated biopsy recommendations across the full cohorts

This appendix presents the full cohort results for readers interested in how the two volume methods compare beyond the examinations flagged for review. We included all eligible patients in each analysis, regardless of flag status. Section A.4 shows how many of the observed changes occurred in flagged examinations.

## A.1. PSAD category agreement with manual planimetry

We compared both methods with manual planimetry in all 572 patients with reference volumes and available PSA (Table A1, Figure A1). With automated volume, exact PSAD category agreement increased by 7.9 percentage points in ProstateX (*P* = 0.017) and 6.0 percentage points in JDMI (*P* = 0.027) (exact McNemar tests).

**Table A1. PSAD category agreement with manual planimetry.** Lower and higher indicate categories below and above the reference category. The last two columns show how many patients moved into or out of agreement when automated volume replaced ellipsoid volume.

| Cohort | Method | Lower | Exact, n/N (%) | Higher | Moved into agreement | Moved out of agreement |
|---|---|---:|---:|---:|---:|---:|
| ProstateX | Ellipsoid | 23 | 150/189 (79.4) | 16 | — | — |
| ProstateX | Automated | 6 | 165/189 (87.3) | 18 | 25 | 10 |
| JDMI | Ellipsoid | 31 | 298/383 (77.8) | 54 | — | — |
| JDMI | Automated | 13 | 321/383 (83.8) | 49 | 61 | 38 |

![](results/paper_new2/figure_A1.png)

**Figure A1. PSAD category agreement with manual planimetry.** Rows show the reference category and columns show the estimated category. Each cell gives the patient count and row percentage. Darker shading indicates a higher row percentage. Diagonal cells indicate exact agreement.

## A.2. Simulated biopsy recommendations

Of 866 patients with PI-RADS 3 findings, 864 had PSA available. Using automated volume in all 864 patients changed 66 simulated biopsy recommendations, adding 38 and removing 28. The total rose from 294 to 304 (Table A2).

**Table A2. Simulated biopsy recommendations in patients with PI-RADS 3 findings and available PSA.** Method columns count patients with PSAD ≥0.15 ng/mL^2^. Added and removed recommendations reflect the change from ellipsoid to automated volume. A dash indicates that manual planimetry was unavailable.

| Cohort | Patients | Planimetry | Ellipsoid | Automated | Added | Removed |
|---|---:|---:|---:|---:|---:|---:|
| ProstateX | 26 | 17 | 17 | 17 | 0 | 0 |
| JDMI | 62 | 23 | 23 | 24 | 3 | 2 |
| PI-CAI | 74 | — | 33 | 38 | 5 | 0 |
| JDMI Extended | 702 | — | 221 | 225 | 30 | 26 |

## A.3. Sensitivity and specificity in patients with recorded outcomes

Of the 864 patients in Table A2, 273 (31.6%) had recorded outcomes. We compared sensitivity and specificity across volume methods in these patients (Table A3). Outcome availability was lowest in JDMI Extended (150/702), limiting generalizability. With universal substitution, pooled sensitivity increased from 23/38 (60.5%) to 24/38 (63.2%) and specificity decreased from 142/235 (60.4%) to 140/235 (59.6%).

**Table A3. Sensitivity and specificity of simulated biopsy recommendations by volume method.** Sensitivity is the proportion of patients with recorded csPCa for whom biopsy was recommended. Specificity is the proportion of patients with a negative outcome for whom biopsy was not recommended. A dash indicates that manual planimetry was unavailable.

+---------------+-------------+-------------+-------------+-------------+-------------+-------------+
|               |               Sensitivity               |               Specificity               |
|               +-------------+-------------+-------------+-------------+-------------+-------------+
| Cohort        | Planimetry  | Ellipsoid   | Automated   | Planimetry  | Ellipsoid   | Automated   |
+===============+=============+=============+=============+=============+=============+=============+
| ProstateX     | 5/5         | 5/5         | 5/5         | 9/21        | 9/21        | 9/21        |
+---------------+-------------+-------------+-------------+-------------+-------------+-------------+
| JDMI          | 2/4         | 2/4         | 2/4         | 16/19       | 14/19       | 16/19       |
+---------------+-------------+-------------+-------------+-------------+-------------+-------------+
| PI-CAI        | —           | 3/9         | 5/9         | —           | 35/65       | 32/65       |
+---------------+-------------+-------------+-------------+-------------+-------------+-------------+
| JDMI Extended | —           | 13/20       | 12/20       | —           | 84/130      | 83/130      |
+---------------+-------------+-------------+-------------+-------------+-------------+-------------+

## A.4. How many changes occurred in flagged examinations?

Among 4,791 patients with available PSA, 1,067 (22.3%) changed PSAD category. Of these changes, 170 (15.9%) occurred in flagged examinations, including 4/37 in ProstateX, 18/102 in JDMI, 20/115 in PI-CAI and 128/813 in JDMI Extended. A category change alone does not establish which estimate was more accurate.

Of the 66 changes in simulated biopsy recommendations in Table A2, nine occurred in flagged examinations and 57 in unflagged examinations. Recommendations changed in 9/53 flagged patients (17.0%) and 57/811 unflagged patients (7.0%).

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Appendix B. Supplementary analysis of wide-field MRI at PCNN

## B.1. Acquisition conditions

The PCNN cohort included wide-field acquisitions that extended beyond the prostate to cover both hips (Figure B1). We retained all 318 eligible PCNN examinations regardless of field of view and applied the same model, postprocessing and disagreement rule as in the main analysis.

![](results/paper_new2/figure_B1.png){width=6.5in}

**Figure B1. Prostate localization on axial T2-weighted MRI.** Each panel shows the slice with the largest predicted area at a common physical scale. Dimensions indicate the original field of view. Black padding was removed from B and C. The orange contour follows the prostate in examples from the main PI-CAI cohort (A) and PCNN (B). In a second PCNN examination with the same field dimensions (C), the model outlined a femoral head. Only C fell outside the pooled relative limits.

## B.2. Frequency and nature of disagreement

The screen flagged 77/318 PCNN examinations (24.2%), compared with 43/495 (8.7%) in the main PI-CAI cohort. In PCNN, 52 of the 77 flagged measurements changed PSAD category, predominantly downward (Table B1). Localization failures may contribute to the higher flag rate. In Figure B1(C), the largest connected component outlined a femoral head. Radiologists should visually verify that the contour follows the prostate before using the automated volume.

**Table B1. PSAD changes in PCNN.** Arrows indicate upward (↑) and downward (↓) crossings of each PSAD threshold in ng/mL^2^.

| Population | Patients | Lower category | Same category | Higher category | 0.10 ↑ / ↓ | 0.15 ↑ / ↓ | 0.20 ↑ / ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flagged | 77 | 40 | 25 | 12 | 5 / 8 | 6 / 22 | 2 / 21 |
| Entire cohort | 318 | 83 | 199 | 36 | 9 / 16 | 16 / 37 | 13 / 41 |

## B.3. Simulated clinical consequences

All 43 patients with PI-RADS 3 had recorded outcomes. Universal substitution removed five recommendations, four in flagged examinations and one in an unflagged examination (Table B2). All five patients had grade group 0 or 1 recorded. Both patients with grade group ≥2 were above threshold using either method. Two positive outcomes provide little information about sensitivity in other populations.

**Table B2. Simulated recommendations in PCNN patients with PI-RADS 3.** The flagged group is a subset of the entire group.

| Population | Method | Patients | Recommended | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| Flagged | Ellipsoid | 13 | 9 | 1/1 | 4/12 |
| Flagged | Automated | 13 | 5 | 1/1 | 8/12 |
| Entire cohort | Ellipsoid | 43 | 26 | 2/2 | 17/41 |
| Entire cohort | Automated | 43 | 21 | 2/2 | 22/41 |
