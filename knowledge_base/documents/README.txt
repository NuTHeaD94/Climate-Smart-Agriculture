# Crop Yield + Climate Risk RAG Knowledge Pack

This folder contains six original, structured educational reference PDFs prepared as a starter knowledge base for a student RAG prototype.

## Files
1. 01_crop_yield_fundamentals.pdf
2. 02_climate_risk_and_crop_stress.pdf
3. 03_soil_health_and_nutrient_management.pdf
4. 04_rainfall_irrigation_and_water_management.pdf
5. 05_indian_crop_profiles_rice_maize_ragi.pdf
6. 06_using_ml_predictions_with_rag.pdf

## How to use
Copy the six PDFs into your project's `knowledge_base/documents/` folder (or the exact folder your ingestion script scans), then run your existing ingestion command. Confirm that the ingestion process indexes every file and records source name and page number metadata.

## Important limitations
- These PDFs are original educational syntheses, not official ICAR, FAO, IMD, or university publications.
- They intentionally avoid exact fertilizer rates, pesticide doses, seed rates, and irrigation schedules because these must be crop-, location-, season-, and soil-specific.
- For operational advice, ingest current official state/district crop recommendations and IMD agrometeorological bulletins.
- The climate-risk labels Low/Moderate/High are project-specific and must match the project's actual classifier or documented rule thresholds.
- The PDFs are not ML training datasets and do not improve the numerical accuracy of the yield model.

## Official source material to add alongside this pack
- FAO Climate-Smart Agriculture Sourcebook: https://www.fao.org/4/i3325e/i3325e.pdf
- ICAR Kharif Agro-Advisories 2025: https://www.icar.org.in/sites/default/files/Circulars/ICAR%20Kharif%20Agro-Advisories%20for%20Farmers%202025__multi%20language%2B%2BNew.pdf
- ICAR-IIMR maize publications: https://www.iimr.res.in/publications/bulletins
- IMD Agromet advisories: https://mausam.imd.gov.in/responsive/agromet_adv_ser_state_current.php
- ICAR climate-resilient agriculture resources: https://www.icar-crida.res.in/
